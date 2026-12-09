# modules/experiments/static_exp.py
"""
Experiments on the static (image) model, answering the Evaluation 3 committee:

  1. Baselines    — is a CNN justified? Compare it with classical ML on the same
                    split (logistic regression, linear and RBF SVM, random forest,
                    k-NN) and with pretrained deep networks (ResNet-18, MobileNetV2).
  2. Imbalance    — does oversampling overfit? Compare no balancing, a weighted
                    loss, oversampling, SMOTE, and augmentations that keep the
                    byte layout intact, with train-vs-validation gaps.

Everything runs on in-memory copies of the same stratified 70/15/15 split the
production model uses (MalimgDataset, seed 42), so every number is comparable.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_recall_fscore_support)

import config

# ── data ──────────────────────────────────────────────────────────────────────

def load_split_arrays(data_dir: Path, img_size: int = config.IMG_SIZE,
                      cache: Optional[Path] = None, seed: int = config.RANDOM_SEED) -> dict:
    """
    The train/val/test split as uint8 arrays: {'train': (X, y), 'val': ..., 'test': ...,
    'class_names': [...]}. Cached to an .npz so later experiments start in seconds.
    """
    if cache and Path(cache).exists():
        z = np.load(cache, allow_pickle=False)
        out = {s: (z[f'X_{s}'], z[f'y_{s}']) for s in ('train', 'val', 'test')}
        out['class_names'] = [str(c) for c in z['class_names']]
        return out
    import cv2
    from modules.dataset.loader import MalimgDataset
    out = {}
    for split in ('train', 'val', 'test'):
        ds = MalimgDataset(Path(data_dir), split, img_size, random_seed=seed)
        X = np.empty((len(ds.samples), img_size, img_size), np.uint8)
        y = np.empty(len(ds.samples), np.int64)
        for i, (p, lab) in enumerate(ds.samples):
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            X[i] = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
            y[i] = lab
        out[split] = (X, y)
        out['class_names'] = ds.class_names
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, X_train=out['train'][0], y_train=out['train'][1],
                            X_val=out['val'][0], y_val=out['val'][1],
                            X_test=out['test'][0], y_test=out['test'][1],
                            class_names=np.array(out['class_names']))
    return out


def to_tensor(X: np.ndarray) -> torch.Tensor:
    """uint8 (N,H,W) → float (N,1,H,W) in [-1, 1], the production normalisation."""
    return (torch.from_numpy(X).float().unsqueeze(1) / 255.0 - 0.5) / 0.5


# ── metrics ───────────────────────────────────────────────────────────────────

def metrics(y: np.ndarray, prob: np.ndarray, class_names: list[str],
            train_counts: Optional[np.ndarray] = None, minority_max: int = 100) -> dict:
    pred = prob.argmax(1)
    labels = list(range(len(class_names)))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    out = {
        'accuracy': float(accuracy_score(y, pred)),
        'macro_f1': float(f1_score(y, pred, average='macro', labels=labels, zero_division=0)),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
        'per_class_f1': {class_names[i]: float(f[i]) for i in labels},
        'per_class_recall': {class_names[i]: float(r[i]) for i in labels},
    }
    if train_counts is not None:
        minority = [i for i in labels if train_counts[i] <= minority_max]
        out['minority_classes'] = [class_names[i] for i in minority]
        out['minority_recall'] = float(np.mean([r[i] for i in minority])) if minority else None
        out['minority_f1'] = float(np.mean([f[i] for i in minority])) if minority else None
    if config.BENIGN_CLASS_NAME in class_names:
        b = class_names.index(config.BENIGN_CLASS_NAME)
        is_mal = y != b
        flagged = pred != b
        out['detection_rate'] = float(flagged[is_mal].mean()) if is_mal.any() else None
        out['benign_fpr'] = float(flagged[~is_mal].mean()) if (~is_mal).any() else None
    return out


# ── augmentation that respects the byte layout ───────────────────────────────

def structure_preserving_augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """
    Augment a batch (N,1,H,W in [-1,1]) without breaking byte order.

    Each image row is a run of consecutive file bytes, so only changes a real
    file could have are applied:
      • vertical shift by up to 8 rows (padding inserted before the content, as
        when a section moves or a header grows) — p = 0.5
      • 1–4 rows of zero bytes inserted at a random position (alignment padding),
        the rest pushed down — p = 0.5
      • small brightness noise on 2 % of pixels (changed constants or data bytes) — p = 0.5
    No flips, rotations or interpolation.
    """
    n, _, h, w = x.shape
    out = x.clone()
    pad_val = -1.0                                   # byte 0x00 after normalisation
    for i in range(n):
        if torch.rand(1, generator=gen).item() < 0.5:
            k = int(torch.randint(1, 9, (1,), generator=gen))
            out[i, :, k:, :] = x[i, :, :h - k, :]
            out[i, :, :k, :] = pad_val
        if torch.rand(1, generator=gen).item() < 0.5:
            pos = int(torch.randint(0, h - 4, (1,), generator=gen))
            k = int(torch.randint(1, 5, (1,), generator=gen))
            img = out[i].clone()
            out[i, :, pos + k:, :] = img[:, pos:h - k, :]
            out[i, :, pos:pos + k, :] = pad_val
        if torch.rand(1, generator=gen).item() < 0.5:
            mask = torch.rand((1, h, w), generator=gen) < 0.02
            noise = (torch.rand((1, h, w), generator=gen) * 2 - 1)
            out[i] = torch.where(mask, noise, out[i])
    return out


def rotflip_augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """The original photo-style augmentation (flips + 90° rotations), kept for comparison."""
    out = x.clone()
    for i in range(x.shape[0]):
        if torch.rand(1, generator=gen).item() < 0.5:
            out[i] = torch.flip(out[i], dims=[2])
        if torch.rand(1, generator=gen).item() < 0.5:
            out[i] = torch.flip(out[i], dims=[1])
        k = int(torch.randint(0, 4, (1,), generator=gen))
        out[i] = torch.rot90(out[i], k, dims=[1, 2])
    return out


# ── SMOTE on images ──────────────────────────────────────────────────────────

def smote_images(X: np.ndarray, y: np.ndarray, target: int, k: int = 5,
                 seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """
    SMOTE (Chawla et al., 2002) for images: each class with fewer than `target`
    samples gets new images x_i + λ·(x_nn − x_i), λ ~ U(0,1), where x_nn is one
    of the k nearest same-class neighbours of x_i. Neighbours are found in a
    50-dimensional PCA space (fast); the interpolation is done on the full pixels.
    Classes already at or above `target` are left unchanged.
    """
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(seed)
    flat = X.reshape(len(X), -1).astype(np.float32)
    n_comp = int(min(50, flat.shape[0] - 1, flat.shape[1]))
    emb = PCA(n_components=n_comp, random_state=seed).fit_transform(flat)
    new_X, new_y = [X], [y]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        need = target - len(idx)
        if need <= 0 or len(idx) < 2:
            continue
        kk = min(k, len(idx) - 1)
        nn_ = NearestNeighbors(n_neighbors=kk + 1).fit(emb[idx])
        _, nbr = nn_.kneighbors(emb[idx])
        base = rng.integers(0, len(idx), need)
        pick = nbr[base, rng.integers(1, kk + 1, need)]
        lam = rng.random(need).astype(np.float32)[:, None]
        a, b = flat[idx[base]], flat[idx[pick]]
        synth = np.clip(a + lam * (b - a), 0, 255).round().astype(np.uint8)
        new_X.append(synth.reshape(-1, *X.shape[1:]))
        new_y.append(np.full(need, c, dtype=y.dtype))
    return np.concatenate(new_X), np.concatenate(new_y)


# ── training ──────────────────────────────────────────────────────────────────

STRATEGIES = {
    'none':          'No balancing: plain shuffling, plain cross-entropy',
    'weighted_loss': 'Cross-entropy weighted by inverse class frequency, no resampling',
    'oversample':    'Class-aware oversampling (production setting)',
    'smote':         'SMOTE-generated images up to the target per class, plain shuffling',
    'struct_aug':    'Oversampling + byte-layout-preserving augmentation',
    'smote_struct':  'SMOTE + byte-layout-preserving augmentation',
    'rotflip':       'Oversampling + flips/rotations (photo-style augmentation)',
}


def train_cnn(Xtr, ytr, Xva, yva, n_classes: int, strategy: str = 'oversample',
              epochs: int = 20, batch_size: int = 64, lr: float = config.LR,
              weight_decay: float = config.WEIGHT_DECAY, seed: int = 42,
              device: Optional[torch.device] = None, smote_target: int = 600,
              model_fn: Optional[Callable[[], nn.Module]] = None, log=print) -> tuple[nn.Module, dict]:
    """
    Train a CNN with one imbalance strategy. Keeps the epoch with the best
    validation macro-F1 and records per-epoch train/val loss, accuracy and macro-F1
    (the overfitting evidence: a widening train–val gap).
    """
    from modules.detection.model import MalTwinCNN
    device = device or config.DEVICE
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    if strategy in ('smote', 'smote_struct'):
        Xtr, ytr = smote_images(Xtr, ytr, smote_target, seed=seed)
    counts = np.bincount(ytr, minlength=n_classes).astype(np.float64)
    Xt, yt = to_tensor(Xtr), torch.from_numpy(np.asarray(ytr, dtype=np.int64))
    Xv, yv = to_tensor(Xva), torch.from_numpy(np.asarray(yva, dtype=np.int64))

    model = (model_fn() if model_fn else MalTwinCNN(n_classes)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=4)
    cw = None
    if strategy == 'weighted_loss':
        w = counts.sum() / (n_classes * np.maximum(counts, 1))
        cw = torch.tensor(w, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=cw)

    if strategy in ('oversample', 'struct_aug', 'rotflip'):
        sample_w = (1.0 / np.maximum(counts, 1))[ytr]
        sampler_p = torch.tensor(sample_w / sample_w.sum(), dtype=torch.float64)
    else:
        sampler_p = None

    hist = {k: [] for k in ('train_loss', 'train_acc', 'train_f1', 'val_loss', 'val_acc', 'val_f1')}
    hist['repeat_fraction'] = []
    best_f1, best_state, best_epoch = -1.0, None, 0
    n = len(yt)
    for ep in range(1, epochs + 1):
        model.train()
        if sampler_p is not None:
            order = torch.multinomial(sampler_p, n, replacement=True, generator=gen)
        else:
            order = torch.randperm(n, generator=gen)
        hist['repeat_fraction'].append(float(1 - len(torch.unique(order)) / n))
        tl, preds, trues = 0.0, [], []
        for s in range(0, n - batch_size + 1, batch_size):
            ix = order[s:s + batch_size]
            xb = Xt[ix]
            if strategy in ('struct_aug', 'smote_struct'):
                xb = structure_preserving_augment(xb, gen)
            elif strategy == 'rotflip':
                xb = rotflip_augment(xb, gen)
            xb, yb = xb.to(device), yt[ix].to(device)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tl += loss.item() * len(ix)
            preds.append(out.argmax(1).cpu()); trues.append(yb.cpu())
        pt, tt = torch.cat(preds).numpy(), torch.cat(trues).numpy()
        hist['train_loss'].append(tl / max(1, len(tt)))
        hist['train_acc'].append(float((pt == tt).mean()))
        hist['train_f1'].append(float(f1_score(tt, pt, average='macro', zero_division=0)))
        vprob, vloss = predict_probs(model, Xv, device, yv, loss_fn)
        vpred = vprob.argmax(1)
        hist['val_loss'].append(vloss)
        hist['val_acc'].append(float((vpred == yva).mean()))
        vf1 = float(f1_score(yva, vpred, average='macro', zero_division=0))
        hist['val_f1'].append(vf1)
        sched.step(vf1)
        if vf1 > best_f1:
            best_f1, best_epoch = vf1, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log(f"  [{strategy}] epoch {ep:>2}/{epochs}  train acc {hist['train_acc'][-1]:.3f} "
            f"loss {hist['train_loss'][-1]:.3f} | val acc {hist['val_acc'][-1]:.3f} "
            f"loss {vloss:.3f} F1 {vf1:.3f}")
    model.load_state_dict(best_state)
    hist['best_epoch'] = best_epoch
    hist['best_val_f1'] = best_f1
    hist['train_size'] = int(n)
    hist['gap_acc_at_best'] = hist['train_acc'][best_epoch - 1] - hist['val_acc'][best_epoch - 1]
    hist['gap_loss_at_best'] = hist['val_loss'][best_epoch - 1] - hist['train_loss'][best_epoch - 1]
    return model, hist


@torch.no_grad()
def predict_probs(model: nn.Module, X: torch.Tensor, device, y: Optional[torch.Tensor] = None,
                  loss_fn=None, batch_size: int = 256):
    model.eval()
    probs, loss = [], 0.0
    for s in range(0, len(X), batch_size):
        xb = X[s:s + batch_size].to(device)
        out = model(xb)
        if loss_fn is not None:
            loss += F.cross_entropy(out, y[s:s + batch_size].to(device), reduction='sum').item()
        probs.append(F.softmax(out, 1).cpu())
    p = torch.cat(probs).numpy()
    return (p, loss / len(X)) if loss_fn is not None else p


# ── baselines ─────────────────────────────────────────────────────────────────

def classical_features(X: np.ndarray, size: int = 32) -> np.ndarray:
    """Downsampled pixels (size×size), scaled to [0,1] — the usual input for classical
    baselines on Malimg (Nataraj et al. used GIST; raw thumbnails are the simpler variant)."""
    import cv2
    return np.stack([cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)
                     for x in X]).reshape(len(X), -1).astype(np.float32) / 255.0


def classical_models(seed: int = 42) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import SGDClassifier
    from sklearn.svm import SVC
    return {
        'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=2000, class_weight='balanced', random_state=seed)),
        # Linear SVM trained by SGD on the hinge loss: same model as LinearSVC, but it
        # finishes in seconds instead of stalling on 26 non-separable one-vs-rest problems
        'Linear SVM': make_pipeline(StandardScaler(), SGDClassifier(
            loss='hinge', alpha=1e-4, max_iter=200, tol=1e-3, class_weight='balanced',
            n_jobs=-1, random_state=seed)),
        'SVM (RBF)': make_pipeline(StandardScaler(), SVC(
            kernel='rbf', C=10, gamma='scale', class_weight='balanced',
            random_state=seed)),
        'Random Forest': RandomForestClassifier(
            n_estimators=300, class_weight='balanced_subsample', n_jobs=-1, random_state=seed),
        'k-NN (k=3)': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)),
    }


def proba_or_onehot(clf, X: np.ndarray, n_classes: int) -> np.ndarray:
    if hasattr(clf, 'predict_proba'):
        try:
            p = clf.predict_proba(X)
            out = np.zeros((len(X), n_classes))
            out[:, clf.classes_] = p
            return out
        except AttributeError:
            pass
    pred = clf.predict(X)
    out = np.zeros((len(X), n_classes))
    out[np.arange(len(X)), pred] = 1.0
    return out


class _GrayToRGB(nn.Module):
    """Wraps an ImageNet network so it takes our 1-channel images."""
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x.repeat(1, 3, 1, 1))


def pretrained_model(name: str, n_classes: int, pretrained: bool = True) -> tuple[nn.Module, bool]:
    """ResNet-18 or MobileNetV2 with a new final layer. Returns (model, used_pretrained_weights)."""
    import torchvision.models as tvm
    used = False
    if name == 'resnet18':
        net = None
        if pretrained:
            try:
                net = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1); used = True
            except Exception:
                net = None
        net = net or tvm.resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, n_classes)
    elif name == 'mobilenet_v2':
        net = None
        if pretrained:
            try:
                net = tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.IMAGENET1K_V1); used = True
            except Exception:
                net = None
        net = net or tvm.mobilenet_v2(weights=None)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, n_classes)
    else:
        raise ValueError(f'unknown model {name}')
    return _GrayToRGB(net), used


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def time_inference(predict: Callable[[np.ndarray], np.ndarray], X: np.ndarray, n: int = 200) -> float:
    """Mean milliseconds per sample over n samples (batch of 1, CPU or the given device)."""
    sub = X[:n]
    t = time.perf_counter()
    for i in range(len(sub)):
        predict(sub[i:i + 1])
    return (time.perf_counter() - t) * 1000 / max(1, len(sub))


def save_json(obj, path: Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)
