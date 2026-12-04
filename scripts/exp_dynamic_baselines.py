#!/usr/bin/env python3
"""
Committee item: justify the Random Forest for network flows by comparing it
with other algorithms on the same features and splits.

Models: Random Forest (ours), Decision Tree, Gradient Boosting (HistGB),
Logistic Regression, Linear SVM, k-NN, MLP, Naive Bayes.
Splits: random 80/20 (stratified) and held-out captures (whole captures never
seen in training: one mostly-benign and one mostly-malicious per data source).
Data: IoT-23 (data/iot23) plus Digital Twin captures (data/twin) when present.

Usage:  python scripts/exp_dynamic_baselines.py
        python scripts/exp_dynamic_baselines.py --max-train 60000    # faster k-NN / MLP
Output: data/processed/experiments/dynamic_baselines.json and dynamic_baselines.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from modules.experiments import dynamic_exp as dx  # noqa: E402
from modules.experiments.static_exp import save_json  # noqa: E402
from modules.dynamic.features import extract_flow_features  # noqa: E402

OUT = config.PROCESSED_DIR / 'experiments'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default=str(config.DYNAMIC_DATA_DIR))
    ap.add_argument('--twin-dir', default=str(config.TWIN_DATA_DIR))
    ap.add_argument('--no-twin', action='store_true')
    ap.add_argument('--max-train', type=int, default=80000,
                    help='Subsample training rows for the slow models (k-NN, MLP, SVM)')
    ap.add_argument('--seed', type=int, default=config.RANDOM_SEED)
    a = ap.parse_args()

    from sklearn.model_selection import train_test_split
    df = dx.load_flows(Path(a.data_dir), None if a.no_twin else Path(a.twin_dir), seed=a.seed)
    print(f"{len(df):,} flows, {df['capture'].nunique()} captures; behaviours: "
          f"{df['behaviour'].value_counts().to_dict()}; sources: {df['source'].value_counts().to_dict()}")
    X = extract_flow_features(df).values
    y = df['behaviour'].astype(str).values

    splits = {}
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=a.seed)
    splits['random'] = (tr, te, None)
    test_caps = dx.choose_test_captures(df, a.seed)
    if test_caps:
        m = df['capture'].isin(test_caps).values
        splits['held_out_captures'] = (np.where(~m)[0], np.where(m)[0], sorted(map(str, test_caps)))

    res = {'n_flows': int(len(df)), 'behaviours': df['behaviour'].value_counts().to_dict(),
           'sources': df['source'].value_counts().to_dict(), 'splits': {}}
    slow = {'k-NN (k=5)', 'MLP (64-32)', 'Linear SVM', 'Logistic Regression'}
    for sname, (tr, te, caps) in splits.items():
        print(f"\n=== {sname} split: train {len(tr):,}, test {len(te):,}" + (f", test captures {caps}" if caps else ''))
        res['splits'][sname] = {'test_captures': caps, 'models': {}}
        for name, clf in dx.baseline_models(a.seed).items():
            r = dx.evaluate_model(clf, X[tr], y[tr], X[te], y[te],
                                  max_train=a.max_train if name in slow else None, seed=a.seed)
            res['splits'][sname]['models'][name] = r
            fmt = lambda v: 'n/a' if v is None else f'{v:.4f}'  # noqa: E731
            print(f"  {name:<28} macroF1 {r['macro_f1']:.4f}  det {fmt(r['detection_rate'])}  "
                  f"FPR {fmt(r['fpr'])}  AUC {fmt(r['roc_auc'])}  fit {r['train_seconds']}s", flush=True)
            save_json(res, OUT / 'dynamic_baselines.json')
    _plot(res, OUT / 'dynamic_baselines.png')
    print(f"\nSaved → {OUT / 'dynamic_baselines.json'}")


def _plot(res, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sp = list(res['splits'])
    fig, axes = plt.subplots(1, len(sp), figsize=(6 * len(sp), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, sp):
        ms = res['splits'][s]['models']
        names = sorted(ms, key=lambda k: ms[k]['macro_f1'])
        ax.barh(names, [ms[k]['macro_f1'] for k in names],
                color=['#E8A020' if 'ours' in k else '#388BFD' for k in names])
        ax.set_xlim(0, 1.05); ax.set_title(f'{s.replace("_", " ")} — macro F1')
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
