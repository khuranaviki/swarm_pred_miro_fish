"""
pipeline/profiler.py
Computes statistical profile for every column:
autocorrelation, variance, pairwise correlation matrix,
mutual information estimates — used by target inference
and feature clustering.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from scipy import stats
from sklearn.feature_selection import mutual_info_regression


@dataclass
class ColumnProfile:
    name: str
    mean: float
    std: float
    variance: float
    autocorr_lag1: float        # lag-1 autocorrelation
    skewness: float
    kurtosis: float
    is_constant: bool           # std ≈ 0


@dataclass
class ProfileResult:
    profiles: dict[str, ColumnProfile]   # col -> profile
    corr_matrix: pd.DataFrame            # Pearson pairwise
    mi_matrix: pd.DataFrame              # Mutual information (vs all others)
    avg_corr: dict[str, float]           # col -> mean |corr| with others
    avg_mi: dict[str, float]             # col -> mean MI with others


def profile_dataset(df: pd.DataFrame, mi_sample: int = 200) -> ProfileResult:
    """
    Full statistical profile of every column.
    mi_sample: rows to use for MI computation (capped for speed).
    """
    profiles = {}
    for col in df.columns:
        v = df[col].values
        ac = _autocorr_lag1(v)
        profiles[col] = ColumnProfile(
            name=col,
            mean=float(np.mean(v)),
            std=float(np.std(v)),
            variance=float(np.var(v)),
            autocorr_lag1=float(ac),
            skewness=float(stats.skew(v)),
            kurtosis=float(stats.kurtosis(v)),
            is_constant=bool(np.std(v) < 1e-9),
        )

    # Pearson correlation matrix
    corr_matrix = df.corr(method="pearson")

    # Average absolute correlation per column (excluding self)
    avg_corr = {}
    for col in df.columns:
        others = [c for c in df.columns if c != col]
        avg_corr[col] = float(corr_matrix.loc[col, others].abs().mean())

    # Mutual information (sampled for speed)
    sample_df = df.sample(min(mi_sample, len(df)), random_state=42)
    mi_rows = {}
    for col in df.columns:
        y = sample_df[col].values
        X = sample_df.drop(columns=[col]).values
        try:
            mi_vals = mutual_info_regression(X, y, random_state=42)
        except Exception:
            mi_vals = np.zeros(len(df.columns) - 1)
        other_cols = [c for c in df.columns if c != col]
        mi_rows[col] = dict(zip(other_cols, mi_vals))

    mi_matrix = pd.DataFrame(mi_rows).T.fillna(0)

    avg_mi = {}
    for col in df.columns:
        if col in mi_matrix.index:
            row = mi_matrix.loc[col]
            avg_mi[col] = float(row.mean())
        else:
            avg_mi[col] = 0.0

    return ProfileResult(
        profiles=profiles,
        corr_matrix=corr_matrix,
        mi_matrix=mi_matrix,
        avg_corr=avg_corr,
        avg_mi=avg_mi,
    )


def _autocorr_lag1(v: np.ndarray) -> float:
    n = len(v)
    if n < 2:
        return 0.0
    m = np.mean(v)
    var = np.var(v)
    if var < 1e-12:
        return 0.0
    return float(np.sum((v[:-1] - m) * (v[1:] - m)) / ((n - 1) * var))
