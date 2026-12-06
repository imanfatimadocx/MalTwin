#!/usr/bin/env python3
"""
Committee item: "justify the thresholds using validation data, ROC/PR analysis and
false-positive / false-negative trade-offs rather than arbitrary cut-offs."

Every threshold the system uses is chosen here on data the model was not trained
on, and the choice is checked on the untouched test set:

  Static (CNN, validation split)
    static_malware_threshold   malware probability (1 − P(Benign)) above which a file is
                               called malware — ROC (Youden), PR (max F1), FPR ≤ 1 % / 5 %
    confidence_green / _amber  confidence bands: the lowest confidence at which top-1
                               accuracy on validation reaches 99 % / 90 % (risk–coverage)
  Dynamic (random forest)
    dynamic_flow_threshold     per-connection P(malicious), chosen on a validation split
                               (the forest is retrained on the training part only)
    dynamic_capture_malicious  capture score above which a capture is MALICIOUS, chosen on
                               out-of-fold capture scores (each capture scored by a forest
                               that never saw it)
  Fusion (Digital Twin runs: the same binary analysed statically and dynamically)
    fusion_suspicious / _malicious  grid search over the paired runs (if collected)

Usage:
  python scripts/exp_thresholds.py                     # everything that has data
  python scripts/exp_thresholds.py --apply             # also write data/processed/thresholds.json,
                                                       # which config.py loads at start-up
Outputs: data/processed/experiments/thresholds.json, thresholds_static.png, thresholds_dynamic.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from modules.experiments import dynamic_exp as dx  # noqa: E402
from modules.experiments.static_exp import save_json  # noqa: E402

OUT = config.PROCESSED_DIR / 'experiments'


def static_part(policy: str) -> dict:
    import torch
    from modules.detection.inference import load_model
    from modules.experiments import static_exp as sx
    if not config.BEST_MODEL_PATH.exists():
        print("  (no trained CNN — skipped)")
        return {}
    d = sx.load_split_arrays(config.DATA_DIR, cache=OUT / 'split_cache.npz')
    names = d['class_names']
    if config.BENIGN_CLASS_NAME not in names:
        print("  (no Benign class in the dataset — skipped)")
        return {}
    model = load_model(config.BEST_MODEL_PATH, len(names), config.DEVICE)
    b = names.index(config.BENIGN_CLASS_NAME)
    out = {}
    probs = {s: sx.predict_probs(model, sx.to_tensor(d[s][0]), config.DEVICE) for s in ('val', 'test')}

    # malware vs benign
    pv, yv = 1 - probs['val'][:, b], (d['val'][1] != b).astype(int)
    pt, yt = 1 - probs['test'][:, b], (d['test'][1] != b).astype(int)
    tab = dx.threshold_table(yv, pv)
    chosen = tab['candidates'][policy]['threshold']
    out['malware_vs_benign'] = {
        'validation': {k: v for k, v in tab.items() if k != 'curves'},
        'policy': policy, 'chosen_threshold': chosen,
        'test_at_chosen': dx.confusion_at(yt, pt, chosen),
        'test_at_default_0.5': dx.confusion_at(yt, pt, 0.5)}
    out['_curves'] = tab['curves']

    # confidence bands from the risk–coverage curve on validation
    conf_v, correct_v = probs['val'].max(1), probs['val'].argmax(1) == d['val'][1]
    conf_t, correct_t = probs['test'].max(1), probs['test'].argmax(1) == d['test'][1]
    def lowest_t(target):
        for t in np.round(np.arange(0.30, 1.0, 0.01), 2):
            m = conf_v >= t
            if m.any() and correct_v[m].mean() >= target:
                return float(t)
        return 0.99
    green_data, amber_data = lowest_t(0.99), lowest_t(0.90)
    # The data only says how low the bands *may* go: on validation every prediction at or
    # above `green_data` is already ≥ 99 % correct. Never go below the previous, stricter
    # cut-offs, so a green bar keeps meaning "very confident" to the analyst.
    green, amber = max(green_data, 0.80), max(amber_data, 0.50)
    amber = min(amber, round(green - 0.05, 2))           # keep three distinct bands
    def band(lo, hi, conf, correct):
        m = (conf >= lo) & (conf < hi)
        return {'share': float(m.mean()), 'accuracy': float(correct[m].mean()) if m.any() else None}
    out['confidence_bands'] = {
        'rule': 'data-driven: lowest confidence with ≥ 99 % (green) / ≥ 90 % (amber) validation '
                'accuracy; applied: the stricter of that and the previous 0.80 / 0.50',
        'green': green, 'amber': amber, 'green_data': green_data, 'amber_data': amber_data,
        'validation': {'green': band(green, 1.01, conf_v, correct_v),
                       'amber': band(amber, green, conf_v, correct_v),
                       'red': band(0, amber, conf_v, correct_v)},
        'test': {'green': band(green, 1.01, conf_t, correct_t),
                 'amber': band(amber, green, conf_t, correct_t),
                 'red': band(0, amber, conf_t, correct_t)},
        'previous': {'green': 0.80, 'amber': 0.50}}
    out['_risk'] = {'conf': conf_v.tolist(), 'correct': correct_v.astype(int).tolist()}
    print(f"  static malware threshold ({policy}) = {chosen:.3f}; "
          f"test TPR {out['malware_vs_benign']['test_at_chosen']['tpr']:.4f} "
          f"FPR {out['malware_vs_benign']['test_at_chosen']['fpr']:.4f}")
    print(f"  confidence bands: data allow green ≥ {green_data:.2f}, amber ≥ {amber_data:.2f}; "
          f"applied (stricter) green ≥ {green:.2f}, amber ≥ {amber:.2f}")
    return out


def dynamic_part(policy: str, twin: bool, seed: int) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from modules.dynamic.features import extract_flow_features
    try:
        df = dx.load_flows(config.DYNAMIC_DATA_DIR, config.TWIN_DATA_DIR if twin else None, seed=seed)
    except FileNotFoundError as e:
        print(f"  ({e} — skipped)")
        return {}
    X, y = extract_flow_features(df).values, df['behaviour'].astype(str).values
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
    rf = RandomForestClassifier(n_estimators=200, max_depth=25, min_samples_leaf=2,
                                class_weight='balanced_subsample', n_jobs=-1, random_state=seed)
    rf.fit(X[tr], y[tr])
    sv, st = dx.malicious_score(rf, X[va]), dx.malicious_score(rf, X[te])
    yv, yt = (y[va] != 'Benign').astype(int), (y[te] != 'Benign').astype(int)
    tab = dx.threshold_table(yv, sv, fpr_caps=(0.001, 0.01))
    chosen = tab['candidates'][policy]['threshold']
    out = {'flow': {'validation': {k: v for k, v in tab.items() if k != 'curves'}, 'policy': policy,
                    'chosen_threshold': chosen, 'test_at_chosen': dx.confusion_at(yt, st, chosen),
                    'test_at_default_0.5': dx.confusion_at(yt, st, 0.5)},
           '_curves': tab['curves']}
    print(f"  flow threshold ({policy}) = {chosen:.3f}; test TPR "
          f"{out['flow']['test_at_chosen']['tpr']:.4f} FPR {out['flow']['test_at_chosen']['fpr']:.4f}")

    caps = dx.capture_scores_oof(df, seed=seed)
    if len(caps) >= 4 and caps['malicious_fraction'].gt(0).nunique() == 2:
        ycap = caps['malicious_fraction'].gt(0).astype(int).values
        ctab = dx.threshold_table(ycap, caps['score'].values, fpr_caps=(0.0,))
        # A capture verdict should not raise false alarms on clean captures: take the
        # threshold that keeps every clean capture below it, if it still catches most.
        c = ctab['candidates']
        pick = 'fpr<=0' if (c['fpr<=0']['tpr'] or 0) >= 0.8 else policy
        out['capture'] = {'out_of_fold_scores': caps.to_dict('records'),
                          'candidates': c, 'roc_auc': ctab['roc_auc'], 'policy': pick,
                          'chosen_threshold': c[pick]['threshold']}
        print(f"  capture threshold ({pick}) = {c[pick]['threshold']:.3f} over {len(caps)} captures, "
              f"AUC {ctab['roc_auc']}")
    else:
        print("  (too few captures of each kind for a capture-level threshold)")
    return out


def fusion_part(static_thr: dict, dynamic_thr: dict, policy: str) -> dict:
    """
    Grid search over the paired Digital Twin runs (scripts/evaluate_paired.py writes them),
    applying the same rule as modules.fusion.fuse(): a run is flagged when the fused score
    reaches the suspicious threshold, or when it is a NOVEL VARIANT (static not confident,
    dynamic confident), which is never reported as BENIGN. "Confident" uses the thresholds
    chosen above: static malware threshold and capture-malicious threshold.
    """
    path = config.PROCESSED_DIR / 'experiments' / 'paired_runs.json'
    if not path.exists():
        print("  (no paired runs yet — run scripts/evaluate_paired.py first) — skipped")
        return {}
    runs = json.loads(path.read_text(encoding='utf-8'))['runs']
    if len({r['malicious'] for r in runs}) < 2:
        print("  (paired runs are all one class) — skipped")
        return {}
    s = np.nan_to_num(np.array([r['static_score'] for r in runs], dtype=float))
    d = np.array([r['dynamic_score'] for r in runs], dtype=float)
    y = np.array([int(r['malicious']) for r in runs])
    s_hi_t = (static_thr or {}).get('malware_vs_benign', {}).get('chosen_threshold', config.FUSION_STATIC_HIGH)
    d_hi_t = (dynamic_thr or {}).get('capture', {}).get('chosen_threshold', config.FUSION_DYNAMIC_HIGH)
    novel = (s < s_hi_t) & (d >= d_hi_t)
    best = None
    grid = []
    for w in np.round(np.arange(0.1, 0.91, 0.1), 2):
        fused = w * s + (1 - w) * d
        for t in np.round(np.arange(0.2, 0.91, 0.05), 2):
            flag = (fused >= t) | novel
            c = {'tp': int((flag & (y == 1)).sum()), 'fp': int((flag & (y == 0)).sum()),
                 'fn': int((~flag & (y == 1)).sum()), 'tn': int((~flag & (y == 0)).sum())}
            grid.append({'w_static': float(w), 'threshold': float(t), **c})
            key = (c['fn'], c['fp'], abs(w - 0.5))      # fewest misses, then fewest false alarms
            if best is None or key < best[0]:
                best = (key, w, t, c)
    _, w, t, c = best
    print(f"  fusion: w_static {w:.1f}, suspicious threshold {t:.2f} → FN {c['fn']}, FP {c['fp']} "
          f"over {len(runs)} paired runs (confident: static ≥ {s_hi_t:.2f}, dynamic ≥ {d_hi_t:.2f})")
    return {'n_runs': len(runs), 'chosen': {'w_static': float(w), 'suspicious': float(t),
                                            'malicious': float(min(0.95, t + 0.30)),
                                            'static_high': float(s_hi_t), 'dynamic_high': float(d_hi_t), **c},
            'grid': grid, 'rule': 'fewest missed malicious runs, then fewest false alarms, with the '
                                  'NOVEL VARIANT escalation of fuse(); MALICIOUS band = suspicious + 0.30'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--policy', default='max_f1', choices=['max_f1', 'youden'])
    ap.add_argument('--no-twin', action='store_true')
    ap.add_argument('--apply', action='store_true', help='write data/processed/thresholds.json')
    ap.add_argument('--seed', type=int, default=config.RANDOM_SEED)
    a = ap.parse_args()
    res = {}
    print("[1/3] Static thresholds (validation split)")
    res['static'] = static_part(a.policy)
    print("[2/3] Dynamic thresholds")
    res['dynamic'] = dynamic_part(a.policy, not a.no_twin, a.seed)
    print("[3/3] Fusion thresholds (paired Digital Twin runs)")
    res['fusion'] = fusion_part(res['static'], res['dynamic'], a.policy)
    _plots(res)
    for part in ('static', 'dynamic'):
        for k in [k for k in res.get(part, {}) if k.startswith('_')]:
            res[part].pop(k)
    save_json(res, OUT / 'thresholds.json')

    chosen = {}
    if res['static']:
        chosen['static_malware_threshold'] = res['static']['malware_vs_benign']['chosen_threshold']
        chosen['confidence_green'] = res['static']['confidence_bands']['green']
        chosen['confidence_amber'] = res['static']['confidence_bands']['amber']
    if res['dynamic']:
        chosen['dynamic_flow_threshold'] = res['dynamic']['flow']['chosen_threshold']
        if 'capture' in res['dynamic']:
            chosen['dynamic_capture_malicious'] = res['dynamic']['capture']['chosen_threshold']
    if res['fusion']:
        f = res['fusion']['chosen']
        chosen.update({'fusion_static_weight': f['w_static'], 'fusion_dynamic_weight': 1 - f['w_static'],
                       'fusion_suspicious': f['suspicious'], 'fusion_malicious': f['malicious'],
                       'fusion_static_high': f['static_high'], 'fusion_dynamic_high': f['dynamic_high']})
    print("\nChosen thresholds:\n" + json.dumps(chosen, indent=2))
    if a.apply:
        save_json({**chosen, 'source': 'scripts/exp_thresholds.py', 'policy': a.policy},
                  config.THRESHOLDS_PATH)
        print(f"Applied → {config.THRESHOLDS_PATH} (restart the dashboard to use them)")
    print(f"Saved → {OUT / 'thresholds.json'}")


def _plots(res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    st = res.get('static') or {}
    if st:
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        c = st['_curves']
        ax[0].plot(c['fpr'], c['tpr']); ax[0].set_xlabel('FPR'); ax[0].set_ylabel('TPR')
        ax[0].set_title(f"ROC malware vs benign (val), AUC {st['malware_vs_benign']['validation']['roc_auc']:.3f}")
        ax[1].plot(c['recall'], c['precision']); ax[1].set_xlabel('recall'); ax[1].set_ylabel('precision')
        ax[1].set_title('Precision–recall (val)')
        conf = np.array(st['_risk']['conf']); cor = np.array(st['_risk']['correct'])
        ts = np.arange(0.3, 1.0, 0.01)
        acc = [cor[conf >= t].mean() if (conf >= t).any() else np.nan for t in ts]
        cov = [(conf >= t).mean() for t in ts]
        ax[2].plot(ts, acc, label='accuracy above t'); ax[2].plot(ts, cov, label='coverage')
        for v, n in ((st['confidence_bands']['green'], 'green'), (st['confidence_bands']['amber'], 'amber')):
            ax[2].axvline(v, ls=':', color=n if n == 'green' else 'orange')
        ax[2].set_xlabel('confidence threshold t'); ax[2].legend(fontsize=8)
        ax[2].set_title('Risk–coverage (val)')
        for p in [p for k, p in st['malware_vs_benign']['validation']['candidates'].items() if k != 'default_0.5']:
            ax[0].plot(p['fpr'], p['tpr'], 'o', ms=4)
        plt.tight_layout(); plt.savefig(OUT / 'thresholds_static.png', dpi=150); plt.close(fig)
    dy = res.get('dynamic') or {}
    if dy:
        n = 2 if 'capture' in dy else 1
        fig, ax = plt.subplots(1, n + 1, figsize=(4.4 * (n + 1), 3.6))
        c = dy['_curves']
        ax[0].plot(c['fpr'], c['tpr']); ax[0].set_xscale('symlog', linthresh=1e-3)
        ax[0].set_title(f"Flow ROC (val), AUC {dy['flow']['validation']['roc_auc']:.4f}")
        ax[0].set_xlabel('FPR'); ax[0].set_ylabel('TPR')
        ax[1].plot(c['recall'], c['precision']); ax[1].set_title('Flow precision–recall (val)')
        ax[1].set_xlabel('recall'); ax[1].set_ylabel('precision')
        if 'capture' in dy:
            sc = dy['capture']['out_of_fold_scores']
            mal = [r['score'] for r in sc if r['malicious_fraction'] > 0]
            ben = [r['score'] for r in sc if r['malicious_fraction'] == 0]
            ax[2].hist([ben, mal], bins=20, range=(0, 1), label=['clean captures', 'malicious captures'])
            ax[2].axvline(dy['capture']['chosen_threshold'], color='k', ls=':')
            ax[2].set_title('Out-of-fold capture scores'); ax[2].legend(fontsize=8)
        plt.tight_layout(); plt.savefig(OUT / 'thresholds_dynamic.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
