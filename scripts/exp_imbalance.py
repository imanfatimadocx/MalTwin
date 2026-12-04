#!/usr/bin/env python3
"""
Committee items: "simple oversampling may overfit — use SMOTE or a suitable
augmentation" and "check for overfitting".

Trains the MalTwin CNN once per strategy (and per seed) on the same split:
  none           no balancing
  weighted_loss  inverse-frequency class weights in the loss, no resampling
  oversample     class-aware oversampling (production)
  smote          SMOTE images up to --smote-target per class
  struct_aug     oversampling + byte-layout-preserving augmentation
  smote_struct   SMOTE + byte-layout-preserving augmentation
  rotflip        oversampling + flips/rotations (the augmentation we removed)

For each: test accuracy, macro F1, balanced accuracy, minority-class recall/F1,
and the overfitting evidence — train−validation accuracy gap and validation-minus-
train loss at the selected epoch, plus the share of repeated images per epoch.

Usage (Colab GPU: about 2–3 min per strategy per seed):
  python scripts/exp_imbalance.py --epochs 20 --seeds 42 7
Outputs: data/processed/experiments/imbalance.json, imbalance_curves.png, imbalance_bars.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from modules.experiments import static_exp as sx  # noqa: E402

OUT = config.PROCESSED_DIR / 'experiments'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default=str(config.DATA_DIR))
    ap.add_argument('--strategies', default='none,weighted_loss,oversample,smote,struct_aug,smote_struct,rotflip')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42])
    ap.add_argument('--smote-target', type=int, default=600)
    a = ap.parse_args()

    d = sx.load_split_arrays(Path(a.data_dir), cache=OUT / 'split_cache.npz')
    names = d['class_names']; n_cls = len(names)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = d['train'], d['val'], d['test']
    counts = np.bincount(ytr, minlength=n_cls)
    Xte_t = sx.to_tensor(Xte)
    path = OUT / 'imbalance.json'
    res = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'runs': {}}
    res.update({'class_counts_train': dict(zip(names, counts.tolist())),
                'strategies': sx.STRATEGIES, 'smote_target': a.smote_target, 'epochs': a.epochs})

    for strat in [s.strip() for s in a.strategies.split(',') if s.strip()]:
        for seed in a.seeds:
            print(f"\n=== {strat} (seed {seed}) — {sx.STRATEGIES[strat]}", flush=True)
            model, hist = sx.train_cnn(Xtr, ytr, Xva, yva, n_cls, strat, epochs=a.epochs, seed=seed,
                                       smote_target=a.smote_target)
            prob = sx.predict_probs(model, Xte_t, config.DEVICE)
            m = sx.metrics(yte, prob, names, counts)
            m.update({k: hist[k] for k in ('best_epoch', 'best_val_f1', 'gap_acc_at_best',
                                           'gap_loss_at_best', 'train_size')})
            m['repeat_fraction'] = float(np.mean(hist['repeat_fraction']))
            m['history'] = {k: hist[k] for k in ('train_acc', 'val_acc', 'train_loss', 'val_loss',
                                                 'train_f1', 'val_f1')}
            res['runs'][f'{strat}|{seed}'] = m
            print(f"  test acc {m['accuracy']:.4f}  macro F1 {m['macro_f1']:.4f}  minority recall "
                  f"{m['minority_recall']:.4f}  gap(acc) {m['gap_acc_at_best']:+.3f}")
            sx.save_json(res, path)

    res['summary'] = _summary(res['runs'])
    sx.save_json(res, path)
    _plots(res, OUT)
    print('\n' + _table(res['summary']))
    print(f"\nSaved → {path}")


def _summary(runs):
    by = {}
    for key, m in runs.items():
        by.setdefault(key.split('|')[0], []).append(m)
    out = {}
    for s, ms in by.items():
        f = lambda k: [x[k] for x in ms if x.get(k) is not None]  # noqa: E731
        out[s] = {k: {'mean': float(np.mean(f(k))), 'std': float(np.std(f(k))), 'n': len(f(k))}
                  for k in ('accuracy', 'macro_f1', 'balanced_accuracy', 'minority_recall',
                            'minority_f1', 'gap_acc_at_best', 'gap_loss_at_best', 'repeat_fraction')
                  if f(k)}
    return out


def _table(summary):
    lines = [f"{'Strategy':<14} {'Acc':>13} {'MacroF1':>13} {'MinRecall':>13} {'Gap acc':>9} {'Gap loss':>9}"]
    for s, m in sorted(summary.items(), key=lambda kv: -kv[1]['macro_f1']['mean']):
        g = lambda k: f"{m[k]['mean']:.4f}±{m[k]['std']:.3f}"  # noqa: E731
        lines.append(f"{s:<14} {g('accuracy'):>13} {g('macro_f1'):>13} {g('minority_recall'):>13} "
                     f"{m['gap_acc_at_best']['mean']:>+9.3f} {m['gap_loss_at_best']['mean']:>+9.3f}")
    return '\n'.join(lines)


def _plots(res, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    runs = res['runs']
    first = {}
    for key, m in runs.items():
        first.setdefault(key.split('|')[0], m)
    n = len(first)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (s, m) in zip(axes, first.items()):
        h = m['history']
        ax.plot(h['train_acc'], label='train'); ax.plot(h['val_acc'], label='validation')
        ax.axvline(m['best_epoch'] - 1, color='grey', ls=':', lw=1)
        ax.set_title(s, fontsize=9); ax.set_xlabel('epoch')
    axes[0].set_ylabel('accuracy'); axes[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(out / 'imbalance_curves.png', dpi=150); plt.close(fig)

    sm = res['summary']
    order = sorted(sm, key=lambda s: sm[s]['macro_f1']['mean'])
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(order) + 1.5))
    y = np.arange(len(order))
    ax.barh(y - 0.2, [sm[s]['macro_f1']['mean'] for s in order], 0.4,
            xerr=[sm[s]['macro_f1']['std'] for s in order], label='macro F1')
    ax.barh(y + 0.2, [sm[s]['minority_recall']['mean'] for s in order], 0.4,
            xerr=[sm[s]['minority_recall']['std'] for s in order], label='minority-class recall')
    ax.set_yticks(y); ax.set_yticklabels(order); ax.set_xlim(0, 1.05)
    ax.legend(fontsize=8, loc='lower right'); ax.set_title('Imbalance strategies (test set)')
    plt.tight_layout(); plt.savefig(out / 'imbalance_bars.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
