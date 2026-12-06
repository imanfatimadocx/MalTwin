#!/usr/bin/env python3
"""
SRS FR7.4 — evaluate fusion on PAIRED evidence: the same binary analysed
statically (CNN on its image) and dynamically (its traffic in the Digital Twin).

For every labelled twin run in data/twin (scripts/twin.py collect):
  static score   1 − P(Benign) from the CNN on the exact ELF the sandbox ran
  dynamic score  capture score from a random forest that never saw ANY run of
                 that sample (leave-one-sample-out: trained on IoT-23 + the twin
                 runs of the other samples), so a sample is always "new" to it
  fused          config weights and thresholds (data-driven if thresholds.json exists)

Reports detection and false alarms for static only, dynamic only and fused,
plus the agreement category of every run, and writes the runs for
scripts/exp_thresholds.py (fusion grid search).

Usage:  python scripts/evaluate_paired.py
Output: data/processed/experiments/paired_runs.json, paired_runs.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from modules.experiments import dynamic_exp as dx  # noqa: E402
from modules.experiments.static_exp import save_json  # noqa: E402

OUT = config.PROCESSED_DIR / 'experiments'


def static_scores(samples: list[str]) -> dict:
    """CNN malware probability for each emulator binary (None if no model)."""
    if not config.BEST_MODEL_PATH.exists() or not config.CLASS_NAMES_PATH.exists():
        print("  no trained CNN — static scores skipped")
        return {}
    from modules.binary_to_image.converter import BinaryConverter
    from modules.detection.inference import load_model, predict_single
    from modules.dataset.preprocessor import load_class_names
    names = load_class_names(config.CLASS_NAMES_PATH)
    model = load_model(config.BEST_MODEL_PATH, len(names), config.DEVICE)
    conv = BinaryConverter(img_size=config.IMG_SIZE)
    out = {}
    for s in samples:
        p = config.TWIN_SAMPLES_DIR / s
        if not p.exists():
            continue
        r = predict_single(model, conv.convert(p.read_bytes()), names, config.DEVICE)
        probs = r['probabilities']
        pmal = 1.0 - probs.get(config.BENIGN_CLASS_NAME, 0.0) if config.BENIGN_CLASS_NAME in probs \
            else float(r['confidence'])
        out[s] = {'static_score': float(pmal), 'family': r['predicted_family'],
                  'confidence': float(r['confidence'])}
        print(f"  {s:<18} CNN: {r['predicted_family']} ({r['confidence']:.2f}), malware prob {pmal:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--twin-dir', default=str(config.TWIN_DATA_DIR))
    ap.add_argument('--no-iot23', action='store_true', help='train the dynamic side on twin runs only')
    ap.add_argument('--seed', type=int, default=config.RANDOM_SEED)
    a = ap.parse_args()
    from sklearn.ensemble import RandomForestClassifier
    from modules.dynamic.features import extract_flow_features
    from modules.fusion.fusion import fuse

    runs = []
    for rj in sorted(Path(a.twin_dir).glob('*/run.json')):
        meta = json.loads(rj.read_text(encoding='utf-8'))
        runs.append({'run_id': rj.parent.name, 'sample': meta['sample'], 'log': str(rj.parent / 'conn.log.labeled')})
    if not runs:
        sys.exit(f"No twin runs under {a.twin_dir}. Collect them first: python scripts/twin.py collect")
    samples = sorted({r['sample'] for r in runs})
    print(f"{len(runs)} paired runs of {len(samples)} samples")

    print("[1/3] Static side: CNN on each binary")
    stat = static_scores(samples)

    print("[2/3] Dynamic side: leave-one-sample-out capture scores")
    from modules.dynamic import load_conn_logs
    twin = load_conn_logs([r['log'] for r in runs], seed=a.seed)
    twin['run_id'] = twin['capture'].astype(str)
    sample_of = {r['run_id']: r['sample'] for r in runs}
    twin['sample'] = twin['run_id'].map(sample_of)
    base = None
    if not a.no_iot23:
        try:
            base = dx.load_flows(config.DYNAMIC_DATA_DIR, None, seed=a.seed)
        except FileNotFoundError:
            print("  no IoT-23 data — training on twin runs only")
    for s in samples:
        train = twin[twin['sample'] != s]
        if base is not None:
            train = pd.concat([base, train], ignore_index=True)
        rf = RandomForestClassifier(n_estimators=150, max_depth=25, min_samples_leaf=2,
                                    class_weight='balanced_subsample', n_jobs=-1, random_state=a.seed)
        rf.fit(extract_flow_features(train).values, train['behaviour'].astype(str).values)
        for r in [r for r in runs if r['sample'] == s]:
            g = twin[twin['run_id'] == r['run_id']]
            mp = np.sort(dx.malicious_score(rf, extract_flow_features(g).values))
            k = max(1, int(np.ceil(0.05 * len(mp))))
            r['dynamic_score'] = float(mp[-k:].mean()) if len(mp) else 0.0
            r['malicious'] = bool((g['behaviour'] != 'Benign').any())
        print(f"  {s:<18} capture scores {[round(r['dynamic_score'], 2) for r in runs if r['sample'] == s]}")

    print("[3/3] Fusion")
    rows = []
    for r in runs:
        st = stat.get(r['sample'], {})
        s_score = st.get('static_score')
        f = fuse(static_conf=s_score, dynamic_score=r['dynamic_score'])
        r.update({'static_score': s_score if s_score is not None else float('nan'),
                  'static_family': st.get('family'), 'fused_score': f.fused_score,
                  'verdict': f.verdict, 'category': f.category})
        rows.append(r)
    df = pd.DataFrame(rows)
    has_static = df['static_score'].notna()
    y = df['malicious'].values

    def summary(flag):
        flag = np.asarray(flag, dtype=bool)
        return {'detected': int((flag & y).sum()), 'malicious_runs': int(y.sum()),
                'false_alarms': int((flag & ~y).sum()), 'clean_runs': int((~y).sum()),
                'detection_rate': float((flag & y).sum() / max(1, y.sum())),
                'fpr': float((flag & ~y).sum() / max(1, (~y).sum()))}
    res = {'n_runs': len(df), 'samples': samples,
           'thresholds': {'static_malware': config.STATIC_MALWARE_THRESHOLD,
                          'capture_malicious': config.DYNAMIC_CAPTURE_MALICIOUS,
                          'flow': config.DYNAMIC_FLOW_THRESHOLD,
                          'fusion_suspicious': config.FUSION_SUSPICIOUS_THRESHOLD,
                          'fusion_malicious': config.FUSION_MALICIOUS_THRESHOLD,
                          'static_high': config.FUSION_STATIC_HIGH,
                          'dynamic_high': config.FUSION_DYNAMIC_HIGH,
                          'weights': [config.FUSION_STATIC_WEIGHT, config.FUSION_DYNAMIC_WEIGHT]},
           'static_only': summary(df['static_score'].fillna(0) >= config.STATIC_MALWARE_THRESHOLD)
           if has_static.any() else None,
           'dynamic_only': summary(df['dynamic_score'] >= config.DYNAMIC_FLOW_THRESHOLD),
           'fused': summary(df['verdict'] != 'BENIGN'),
           'categories': df.groupby(['sample', 'category']).size().reset_index(name='runs').to_dict('records'),
           'static_per_sample': stat,
           'runs': df.drop(columns=['log']).to_dict('records')}
    save_json(res, OUT / 'paired_runs.json')
    for k in ('static_only', 'dynamic_only', 'fused'):
        if res[k]:
            print(f"  {k:<13} detected {res[k]['detected']}/{res[k]['malicious_runs']} malicious runs, "
                  f"false alarms {res[k]['false_alarms']}/{res[k]['clean_runs']} clean runs")
    _plot(df, OUT / 'paired_runs.png')
    print(f"Saved → {OUT / 'paired_runs.json'}")


def _plot(df, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    for s, g in df.groupby('sample'):
        ax.scatter(g['static_score'].fillna(0), g['dynamic_score'], label=s, s=40, alpha=.8)
    ax.axvline(config.FUSION_STATIC_HIGH, ls=':', c='grey'); ax.axhline(config.FUSION_DYNAMIC_HIGH, ls=':', c='grey')
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel('static score (CNN malware probability)'); ax.set_ylabel('dynamic capture score')
    ax.text(0.02, 0.97, 'NOVEL VARIANT', va='top', fontsize=8); ax.text(0.83, 0.97, 'CONFIRMED', va='top', fontsize=8)
    ax.text(0.02, 0.03, 'NO EVIDENCE', fontsize=8); ax.text(0.83, 0.03, 'STATIC ONLY', fontsize=8)
    ax.legend(fontsize=7, loc='center left'); ax.set_title('Paired Digital Twin runs')
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
