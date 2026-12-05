"""Cleaning, label encoding, stratified train/val/test split and scaling (fit on train only)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

# --- local imports ---
import config as C
# --- end local imports ---


def clean(X, y):
    """Drop duplicate rows (prevents train/test leakage) and constant features."""
    n0 = len(X)
    dup = X.assign(__y=y.values).duplicated()
    X, y = X[~dup.values], y[~dup.values]
    const = [c for c in X.columns if X[c].nunique() <= 1]
    X = X.drop(columns=const)
    print(f"  removed {n0 - len(X):,} duplicate rows and {len(const)} constant features -> "
          f"{len(X):,} rows x {X.shape[1]} features")
    return X.reset_index(drop=True), y.reset_index(drop=True), const


def make_targets(y_multi, benign, task, seed=C.SEED):
    """Return (y, class_names, row mask).

    binary:     0 = benign, 1 = attack, balanced 50/50 by randomly downsampling the larger side
                (attack rows are sampled uniformly, so every attack type keeps its share).
    multiclass: one id per label; benign capped at MAX_PER_CLASS like the attack classes,
                classes with < MIN_PER_CLASS rows dropped.
    """
    rng = np.random.default_rng(seed)
    is_benign = (y_multi.astype(str) == str(benign)).values
    if task == "binary":
        y = (~is_benign).astype(int)
        idx_b, idx_a = np.flatnonzero(is_benign), np.flatnonzero(~is_benign)
        n = min(len(idx_b), len(idx_a))
        mask = np.zeros(len(y), dtype=bool)
        mask[rng.choice(idx_b, n, replace=False)] = True
        mask[rng.choice(idx_a, n, replace=False)] = True
        print(f"  binary: balanced to {n:,} benign + {n:,} attack rows")
        return y, ["Benign", "Attack"], mask
    mask = np.ones(len(y_multi), dtype=bool)
    idx_b = np.flatnonzero(is_benign)
    if len(idx_b) > C.MAX_PER_CLASS:
        mask[rng.choice(idx_b, len(idx_b) - C.MAX_PER_CLASS, replace=False)] = False
    counts = y_multi[mask].value_counts()
    rare = counts[counts < C.MIN_PER_CLASS].index.tolist()
    if rare:
        print(f"  multiclass: dropping {len(rare)} rare classes (<{C.MIN_PER_CLASS} rows): {rare}")
    mask &= ~y_multi.isin(rare).values
    enc = LabelEncoder().fit(y_multi[mask])
    y = np.full(len(y_multi), -1)
    y[mask] = enc.transform(y_multi[mask])
    return y, list(enc.classes_), mask


def split_scale(X, y, seed=C.SEED):
    X = X.values if isinstance(X, pd.DataFrame) else X
    idx = np.arange(len(X))  # carried through the split so callers can find the raw test rows
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(X, y, idx, test_size=C.TEST_SIZE, stratify=y,
                                                              random_state=seed)
    val_frac = C.VAL_SIZE / (1 - C.TEST_SIZE)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=val_frac, stratify=y_tr, random_state=seed)
    scaler = StandardScaler().fit(X_tr)
    tf = lambda a: np.clip(scaler.transform(a), -10, 10).astype(np.float32)  # clip heavy-tailed flow stats
    return dict(X_train=tf(X_tr), X_val=tf(X_va), X_test=tf(X_te), y_train=y_tr, y_val=y_va, y_test=y_te,
                scaler=scaler, test_index=idx_te)


def class_weights(y):
    classes = np.unique(y)
    w = compute_class_weight("balanced", classes=classes, y=y)
    w = np.clip(w, None, 50.0)  # avoid exploding weights for very rare classes
    return dict(zip(classes.tolist(), w.tolist()))


def to_sequence(X, timesteps=C.TIMESTEPS):
    """Reshape (N, F) -> (N, T, ceil(F/T)) with zero padding, for RNN / LSTM / Light-GRU."""
    n, f = X.shape
    width = int(np.ceil(f / timesteps))
    pad = timesteps * width - f
    if pad:
        X = np.pad(X, ((0, 0), (0, pad)))
    return X.reshape(n, timesteps, width)
