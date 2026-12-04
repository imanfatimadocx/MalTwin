# modules/experiments/dynamic_exp.py
"""
Experiments on the dynamic (network-flow) model for the committee:
baselines against the random forest, and data-driven thresholds.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

import config
from modules.dynamic.features import extract_flow_features

BENIGN = 'Benign'


def load_flows(iot23_dir: Path, twin_dir: Optional[Path], max_rows: int = 200_000,
               min_class: int = 10, seed: int = 42) -> pd.DataFrame:
    from modules.dynamic import load_conn_logs
    paths = sorted(str(p) for p in Path(iot23_dir).rglob('conn.log*') if p.is_file())
    if twin_dir and Path(twin_dir).exists():
        paths += sorted(str(p) for p in Path(twin_dir).rglob('conn.log.labeled'))
    if not paths:
        raise FileNotFoundError(f'no conn.log files under {iot23_dir} or {twin_dir}')
    df = load_conn_logs(paths, max_rows_per_file=max_rows, seed=seed)
    df = df[df['label'].astype(str).str.lower() != 'unknown']
    df['source'] = np.where(df['capture'].astype(str).str.match(r'^\d{8}-\d{6}-'), 'twin', 'iot23')
    counts = df['behaviour'].value_counts()
    return df[df['behaviour'].isin(counts[counts >= min_class].index)].reset_index(drop=True)


def choose_test_captures(df: pd.DataFrame, seed: int = 42) -> set:
    """One mostly-benign and one mostly-malicious capture per source (as train_dynamic does)."""
    rng = np.random.default_rng(seed)
    test = set()
    for _, part in df.groupby('source'):
        mal = (part['behaviour'] != BENIGN).groupby(part['capture']).mean()
        for caps in (sorted(mal[mal < 0.5].index), sorted(mal[mal >= 0.5].index)):
            if len(caps) >= 2:
                test.add(rng.choice(caps))
    return test


def baseline_models(seed: int = 42) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    from sklearn.tree import DecisionTreeClassifier
    return {
        'Random Forest (ours)': RandomForestClassifier(
            n_estimators=200, max_depth=25, min_samples_leaf=2,
            class_weight='balanced_subsample', n_jobs=-1, random_state=seed),
        'Decision Tree': DecisionTreeClassifier(class_weight='balanced', random_state=seed),
        'Gradient Boosting (HistGB)': HistGradientBoostingClassifier(
            class_weight='balanced', random_state=seed),
        'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=2000, class_weight='balanced', random_state=seed)),
        'Linear SVM': make_pipeline(StandardScaler(), LinearSVC(
            class_weight='balanced', max_iter=5000, random_state=seed)),
        'k-NN (k=5)': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
        'MLP (64-32)': make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=200, random_state=seed)),
        'Naive Bayes': GaussianNB(),
    }


def malicious_score(clf, X: np.ndarray) -> np.ndarray:
    classes = list(getattr(clf, 'classes_', []))
    if hasattr(clf, 'predict_proba') and BENIGN in classes:
        return 1.0 - clf.predict_proba(X)[:, classes.index(BENIGN)]
    if hasattr(clf, 'decision_function') and BENIGN in classes:
        d = clf.decision_function(X)
        return -d[:, classes.index(BENIGN)] if d.ndim == 2 else d
    return (clf.predict(X) != BENIGN).astype(float)


def evaluate_model(clf, Xtr, ytr, Xte, yte, max_train: Optional[int] = None, seed: int = 42) -> dict:
    if max_train and len(ytr) > max_train:
        idx = np.random.default_rng(seed).choice(len(ytr), max_train, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    t = time.perf_counter(); clf.fit(Xtr, ytr); fit_s = time.perf_counter() - t
    t = time.perf_counter(); pred = clf.predict(Xte); pred_s = time.perf_counter() - t
    score = malicious_score(clf, Xte)
    mal_true = yte != BENIGN
    mal_pred = pred != BENIGN
    out = {
        'accuracy': float(accuracy_score(yte, pred)),
        'macro_f1': float(f1_score(yte, pred, average='macro', zero_division=0)),
        'detection_rate': float(mal_pred[mal_true].mean()) if mal_true.any() else None,
        'fpr': float(mal_pred[~mal_true].mean()) if (~mal_true).any() else None,
        'train_seconds': round(fit_s, 2),
        'us_per_flow': round(pred_s * 1e6 / max(1, len(yte)), 2),
        'train_rows': int(len(ytr)),
    }
    try:
        out['roc_auc'] = float(roc_auc_score(mal_true, score))
    except ValueError:
        out['roc_auc'] = None
    return out


# ── thresholds ────────────────────────────────────────────────────────────────

def threshold_table(y_true_pos: np.ndarray, score: np.ndarray, fpr_caps=(0.01, 0.05)) -> dict:
    """
    Candidate operating points from ROC and PR analysis on one (validation) set:
      youden      maximises TPR − FPR (ROC)
      max_f1      maximises F1 (precision–recall curve)
      fpr≤x       highest TPR whose FPR does not exceed x
    plus the confusion counts at each, and the curves for plotting.
    """
    y = np.asarray(y_true_pos).astype(int)
    s = np.asarray(score, dtype=float)
    fpr, tpr, thr = roc_curve(y, s)
    prec, rec, pthr = precision_recall_curve(y, s)
    cand = {}
    j = int(np.argmax(tpr - fpr))
    cand['youden'] = float(thr[j]) if np.isfinite(thr[j]) else 1.0
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    cand['max_f1'] = float(pthr[int(np.argmax(f1))]) if len(f1) else 0.5
    for cap in fpr_caps:
        ok = np.where(fpr <= cap)[0]
        k = ok[np.argmax(tpr[ok])]
        cand[f'fpr<={cap:g}'] = float(thr[k]) if np.isfinite(thr[k]) else 1.0
    cand['default_0.5'] = 0.5
    rows = {name: confusion_at(y, s, t) for name, t in cand.items()}
    return {'candidates': rows, 'roc_auc': float(roc_auc_score(y, s)) if len(set(y)) > 1 else None,
            'curves': {'fpr': fpr.tolist(), 'tpr': tpr.tolist(), 'precision': prec.tolist(),
                       'recall': rec.tolist()}}


def confusion_at(y: np.ndarray, s: np.ndarray, t: float) -> dict:
    p = s >= t
    tp, fp = int((p & (y == 1)).sum()), int((p & (y == 0)).sum())
    fn, tn = int((~p & (y == 1)).sum()), int((~p & (y == 0)).sum())
    return {'threshold': float(t), 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'tpr': tp / (tp + fn) if tp + fn else None, 'fpr': fp / (fp + tn) if fp + tn else None,
            'precision': tp / (tp + fp) if tp + fp else None,
            'f1': 2 * tp / (2 * tp + fp + fn) if tp else 0.0}


def capture_scores_oof(df: pd.DataFrame, n_folds: int = 5, n_estimators: int = 100,
                       top_frac: float = 0.05, seed: int = 42) -> pd.DataFrame:
    """
    Out-of-fold capture scores: captures are split into folds; each fold is scored by a
    forest trained on the other folds only. Every capture's score therefore comes from
    a model that never saw it — the right data for choosing a capture-level threshold.
    """
    from sklearn.ensemble import RandomForestClassifier
    caps = np.array(sorted(df['capture'].astype(str).unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(caps)
    folds = np.array_split(caps, min(n_folds, len(caps)))
    X = extract_flow_features(df).values
    y = df['behaviour'].astype(str).values
    rows = []
    for k, test_caps in enumerate(folds):
        te = df['capture'].astype(str).isin(test_caps).values
        if len(set(y[~te])) < 2:
            continue
        rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=25, min_samples_leaf=2,
                                    class_weight='balanced_subsample', n_jobs=-1, random_state=seed)
        rf.fit(X[~te], y[~te])
        mp = malicious_score(rf, X[te])
        sub = df.loc[te, ['capture', 'behaviour', 'source']].assign(mp=mp)
        for cap, g in sub.groupby('capture'):
            v = np.sort(g['mp'].values)
            kk = max(1, int(np.ceil(top_frac * len(v))))
            rows.append({'capture': cap, 'source': g['source'].iloc[0], 'fold': k,
                         'flows': len(g), 'malicious_fraction': float((g['behaviour'] != BENIGN).mean()),
                         'score': float(v[-kk:].mean())})
    return pd.DataFrame(rows)
