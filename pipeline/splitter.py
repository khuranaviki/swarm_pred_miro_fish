"""
pipeline/splitter.py
Detects whether a dataset is temporal and splits accordingly.
Temporal → ordered cut (no future leakage).
Non-temporal → stratified random split.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from .profiler import ProfileResult


TEMPORAL_KEYWORDS = [
    "lag", "time", "date", "hour", "day", "week", "month", "year",
    "ts", "timestamp", "seq", "index", "period", "step", "t_", "_t",
]


@dataclass
class TemporalDetection:
    is_temporal: bool
    confidence: float           # 0..1
    name_signal: bool
    autocorr_signal: bool
    monotonic_signal: bool
    max_autocorr: float
    reason: str


@dataclass
class SplitResult:
    X_train: pd.DataFrame
    X_test:  pd.DataFrame
    y_train: np.ndarray
    y_test:  np.ndarray
    train_idx: np.ndarray       # original row indices
    test_idx:  np.ndarray
    split_point: int            # row index where split occurs
    mode: str                   # 'TEMPORAL' | 'RANDOM'
    n_train: int
    n_test: int


def detect_temporal(
    df: pd.DataFrame,
    profile: ProfileResult,
) -> TemporalDetection:
    cols = list(df.columns)

    # Signal 1: feature names contain temporal keywords
    name_signal = any(
        any(kw in col.lower() for kw in TEMPORAL_KEYWORDS)
        for col in cols
    )

    # Signal 2: any column has strong autocorrelation
    max_ac = max(abs(profile.profiles[c].autocorr_lag1) for c in cols)
    autocorr_signal = max_ac > 0.30

    # Signal 3: any column is monotonically increasing/decreasing (index-like)
    monotonic_signal = False
    for col in cols:
        v = df[col].values
        diffs = np.diff(v)
        if np.all(diffs >= 0) or np.all(diffs <= 0):
            monotonic_signal = True
            break

    n_signals = sum([name_signal, autocorr_signal, monotonic_signal])
    confidence = n_signals / 3.0
    is_temporal = n_signals >= 1

    parts = []
    if name_signal:     parts.append("temporal feature names")
    if autocorr_signal: parts.append(f"autocorrelation={max_ac:.3f}")
    if monotonic_signal: parts.append("monotonic column detected")
    reason = "Temporal signals: " + ", ".join(parts) if parts else "No temporal signals found"

    return TemporalDetection(
        is_temporal=is_temporal,
        confidence=confidence,
        name_signal=name_signal,
        autocorr_signal=autocorr_signal,
        monotonic_signal=monotonic_signal,
        max_autocorr=float(max_ac),
        reason=reason,
    )


def split_dataset(
    X: pd.DataFrame,
    y: np.ndarray,
    is_temporal: bool,
    train_ratio: float = 0.80,
    random_seed: int = 42,
) -> SplitResult:
    n = len(X)
    split_point = int(n * train_ratio)

    if is_temporal:
        # Strict ordered split — no shuffling
        train_idx = np.arange(0, split_point)
        test_idx  = np.arange(split_point, n)
        mode = "TEMPORAL"
    else:
        # Shuffle then split
        rng = np.random.RandomState(random_seed)
        shuffled = rng.permutation(n)
        train_idx = np.sort(shuffled[:split_point])
        test_idx  = np.sort(shuffled[split_point:])
        mode = "RANDOM"

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test  = X.iloc[test_idx].reset_index(drop=True)
    y_train = y[train_idx]
    y_test  = y[test_idx]

    return SplitResult(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        train_idx=train_idx,
        test_idx=test_idx,
        split_point=split_point,
        mode=mode,
        n_train=len(train_idx),
        n_test=len(test_idx),
    )
