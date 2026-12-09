"""
Unit tests — committee experiments (baselines, imbalance strategies, thresholds).
"""
import numpy as np
import pandas as pd
import pytest
import torch

from modules.experiments import dynamic_exp as dx
from modules.experiments import static_exp as sx


@pytest.mark.rtm("UT-EX-01", "FR4.15")
def test_smote_fills_small_classes_with_new_in_class_images():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.integers(0, 50, (30, 16, 16)), rng.integers(200, 255, (5, 16, 16))]).astype(np.uint8)
    y = np.array([0] * 30 + [1] * 5)
    X2, y2 = sx.smote_images(X, y, target=20, seed=1)
    assert np.bincount(y2).tolist() == [30, 20]
    new = X2[35:]
    assert new.dtype == np.uint8 and new.min() >= 200        # interpolated between class-1 images
    copies = sum(any((n == X[30 + j]).all() for j in range(5)) for n in new)
    assert copies < len(new)                                   # new images, not duplicates


@pytest.mark.rtm("UT-EX-02", "FR4.15")
def test_structure_preserving_augmentation_never_flips_or_rotates():
    g = torch.Generator().manual_seed(0)
    x = torch.linspace(-1, 1, 16 * 16).reshape(1, 1, 16, 16).repeat(8, 1, 1, 1)
    out = sx.structure_preserving_augment(x, g)
    assert out.shape == x.shape
    for i in range(len(out)):
        rows_in = {tuple(r.tolist()) for r in x[i, 0]}
        # every row that is not padding or noise is an original row, unflipped
        kept = [tuple(r.tolist()) for r in out[i, 0] if tuple(r.tolist()) in rows_in]
        assert all(list(r) == sorted(r) for r in kept)       # left→right byte order intact


@pytest.mark.rtm("UT-EX-03", "FR4.15")
def test_train_cnn_records_overfitting_evidence():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.integers(0, 80, (24, 32, 32)), rng.integers(170, 255, (8, 32, 32))]).astype(np.uint8)
    y = np.array([0] * 24 + [1] * 8)
    small = lambda: torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(32 * 32, 2))  # noqa: E731
    model, h = sx.train_cnn(X, y, X, y, 2, 'oversample', epochs=2, batch_size=8, seed=0,
                            device=torch.device('cpu'), model_fn=small, log=lambda *_: None)
    for k in ('train_acc', 'val_acc', 'train_loss', 'val_loss', 'repeat_fraction'):
        assert len(h[k]) == 2
    assert 0 < h['repeat_fraction'][0] < 1                    # oversampling repeats images
    assert 'gap_acc_at_best' in h and 1 <= h['best_epoch'] <= 2


@pytest.mark.rtm("UT-EX-04", "FR4.15", "FR4.16")
def test_metrics_report_minority_recall_and_benign_fpr():
    names = ['A', 'Benign', 'B']
    y = np.array([0, 0, 1, 1, 2])
    prob = np.eye(3)[[0, 1, 1, 1, 0]]
    m = sx.metrics(y, prob, names, train_counts=np.array([500, 400, 20]))
    assert m['minority_classes'] == ['B'] and m['minority_recall'] == 0.0
    assert m['detection_rate'] == pytest.approx(2 / 3)        # A, A, B → one A missed as Benign
    assert m['benign_fpr'] == 0.0


@pytest.mark.rtm("UT-EX-05", "FR7.5")
def test_threshold_table_offers_roc_and_pr_operating_points():
    y = np.array([0] * 50 + [1] * 50)
    s = np.concatenate([np.linspace(0, 0.6, 50), np.linspace(0.4, 1.0, 50)])
    t = dx.threshold_table(y, s, fpr_caps=(0.0, 0.05))
    c = t['candidates']
    assert {'youden', 'max_f1', 'fpr<=0', 'fpr<=0.05', 'default_0.5'} <= set(c)
    assert c['fpr<=0']['fp'] == 0
    assert c['youden']['tpr'] - c['youden']['fpr'] >= c['default_0.5']['tpr'] - c['default_0.5']['fpr'] - 1e-9
    assert 0.9 < t['roc_auc'] <= 1.0


@pytest.mark.rtm("UT-EX-06", "FR7.5", "FR6.8")
def test_out_of_fold_capture_scores_never_score_a_seen_capture():
    from modules.dynamic.synthetic import generate_flows
    from modules.dynamic.zeek_parser import map_behaviour
    parts = []
    for i, spec in enumerate([{'Benign': 200}, {'Benign': 150}, {'Benign': 20, 'PortScan': 200},
                              {'Benign': 20, 'PortScan': 150, 'C&C': 20}]):
        f = generate_flows(spec, seed=i)
        f['capture'] = f'cap{i}'
        parts.append(f)
    df = pd.concat(parts, ignore_index=True)
    df['behaviour'] = [map_behaviour(a, b) for a, b in zip(df['label'], df['detailed-label'])]
    df['source'] = 'iot23'
    caps = dx.capture_scores_oof(df, n_folds=4, n_estimators=20)
    assert sorted(caps['capture']) == ['cap0', 'cap1', 'cap2', 'cap3']
    assert caps['fold'].nunique() == 4                         # each capture in its own fold
    mal = caps.set_index('capture')['score']
    assert mal[['cap2', 'cap3']].min() > mal[['cap0', 'cap1']].max()
