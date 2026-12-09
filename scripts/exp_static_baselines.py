#!/usr/bin/env python3
"""
Committee item: justify the CNN by comparing it with other algorithms.

Trains, on the SAME stratified 70/15/15 split as the production model:
  classical ML on 32×32 thumbnails  Logistic Regression, Linear SVM, SVM (RBF),
                                    Random Forest, k-NN
  deep networks on 128×128 images   MalTwin CNN (ours), ResNet-18 and MobileNetV2
                                    (ImageNet-pretrained, fine-tuned)
and reports test accuracy, macro F1, balanced accuracy, minority-class recall,
model size and CPU inference time per sample.

Usage (Colab GPU recommended for the deep models):
  python scripts/exp_static_baselines.py --epochs 20
  python scripts/exp_static_baselines.py --skip-deep          # classical only (CPU, ~10 min)
  python scripts/exp_static_baselines.py --deep resnet18      # one deep baseline

Outputs: data/processed/experiments/static_baselines.json and static_baselines.png
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from modules.experiments import static_exp as sx  # noqa: E402

OUT = config.PROCESSED_DIR / 'experiments'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default=str(config.DATA_DIR))
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--deep', default='maltwin,resnet18,mobilenet_v2')
    ap.add_argument('--skip-deep', action='store_true')
    ap.add_argument('--skip-classical', action='store_true')
    ap.add_argument('--seed', type=int, default=config.RANDOM_SEED)
    a = ap.parse_args()

    import torch
    d = sx.load_split_arrays(Path(a.data_dir), cache=OUT / 'split_cache.npz', seed=a.seed)
    names = d['class_names']; n_cls = len(names)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = d['train'], d['val'], d['test']
    counts = np.bincount(ytr, minlength=n_cls)
    print(f"Split: train {len(ytr)}, val {len(yva)}, test {len(yte)}, {n_cls} classes")
    results = {}
    path = OUT / 'static_baselines.json'
    if path.exists():
        import json
        results = json.loads(path.read_text(encoding='utf-8')).get('models', {})

    if not a.skip_classical:
        Ftr, Fte = sx.classical_features(Xtr), sx.classical_features(Xte)
        for name, clf in sx.classical_models(a.seed).items():
            print(f"\n{name}…", flush=True)
            t = time.perf_counter(); clf.fit(Ftr, ytr); fit_s = time.perf_counter() - t
            prob = sx.proba_or_onehot(clf, Fte, n_cls)
            m = sx.metrics(yte, prob, names, counts)
            if hasattr(clf, 'n_jobs'):
                clf.set_params(n_jobs=1)          # time one prediction without thread start-up
            m.update({'family': 'classical', 'input': '32×32 thumbnail', 'train_seconds': round(fit_s, 1),
                      'cpu_ms_per_sample': round(sx.time_inference(
                          lambda x: clf.predict(sx.classical_features(x)), Xte), 2)})
            results[name] = m
            print(f"  acc {m['accuracy']:.4f}  macro F1 {m['macro_f1']:.4f}  bal acc {m['balanced_accuracy']:.4f}")
            sx.save_json({'models': results, 'class_names': names}, path)

    if not a.skip_deep:
        dev = config.DEVICE
        Xte_t = sx.to_tensor(Xte)
        for key in [k.strip() for k in a.deep.split(',') if k.strip()]:
            label = {'maltwin': 'MalTwin CNN (ours)', 'resnet18': 'ResNet-18 (ImageNet, fine-tuned)',
                     'mobilenet_v2': 'MobileNetV2 (ImageNet, fine-tuned)'}[key]
            print(f"\n{label}…", flush=True)
            pre = None
            if key == 'maltwin':
                fn = None
            else:
                def fn(key=key):
                    nonlocal pre
                    m_, pre = sx.pretrained_model(key, n_cls)
                    return m_
            t = time.perf_counter()
            model, hist = sx.train_cnn(Xtr, ytr, Xva, yva, n_cls, 'oversample', epochs=a.epochs,
                                       lr=config.LR if key == 'maltwin' else 3e-4,
                                       seed=a.seed, device=dev, model_fn=fn)
            fit_s = time.perf_counter() - t
            prob = sx.predict_probs(model, Xte_t, dev)
            m = sx.metrics(yte, prob, names, counts)
            cpu = model.to('cpu')
            ms = sx.time_inference(lambda x: sx.predict_probs(cpu, sx.to_tensor(x), torch.device('cpu')), Xte, 100)
            m.update({'family': 'deep', 'input': '128×128 image', 'train_seconds': round(fit_s, 1),
                      'cpu_ms_per_sample': round(ms, 2), 'parameters': sx.count_params(model),
                      'pretrained_weights': bool(pre) if key != 'maltwin' else False,
                      'best_epoch': hist['best_epoch'], 'gap_acc_at_best': hist['gap_acc_at_best'],
                      'history': {k: hist[k] for k in ('train_acc', 'val_acc', 'train_loss', 'val_loss')}})
            results[label] = m
            print(f"  acc {m['accuracy']:.4f}  macro F1 {m['macro_f1']:.4f}  params {m['parameters']:,}  "
                  f"CPU {ms:.1f} ms/sample")
            sx.save_json({'models': results, 'class_names': names}, path)

    _plot(results, OUT / 'static_baselines.png')
    print("\n" + _table(results))
    print(f"\nSaved → {path}")


def _table(results):
    rows = sorted(results.items(), key=lambda kv: -kv[1]['macro_f1'])
    lines = [f"{'Model':<36} {'Acc':>7} {'MacroF1':>8} {'BalAcc':>7} {'MinRec':>7} {'ms/smp':>7}"]
    for k, m in rows:
        lines.append(f"{k:<36} {m['accuracy']:>7.4f} {m['macro_f1']:>8.4f} {m['balanced_accuracy']:>7.4f} "
                     f"{(m.get('minority_recall') or 0):>7.4f} {m.get('cpu_ms_per_sample', 0):>7.1f}")
    return '\n'.join(lines)


def _plot(results, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = sorted(results.items(), key=lambda kv: kv[1]['macro_f1'])
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.5))
    names = [k for k, _ in rows]
    ax.barh(names, [m['macro_f1'] for _, m in rows],
            color=['#E8A020' if 'ours' in k else '#388BFD' for k in names])
    for i, (_, m) in enumerate(rows):
        ax.text(m['macro_f1'] + 0.005, i, f"{m['macro_f1']:.3f}", va='center', fontsize=8)
    ax.set_xlim(0, 1.05); ax.set_xlabel('Test macro F1')
    ax.set_title('Static model vs baselines (same split)')
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
