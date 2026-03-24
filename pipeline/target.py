"""
pipeline/target.py
Scores every column as a candidate target variable using
6 statistical signals. Returns ranked candidates with
per-signal reasoning text for display in the UI.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from .profiler import ProfileResult

# Keywords that suggest a column IS a target
TARGET_KW = [
    "target", "label", "output", "result", "y", "eta", "delay",
    "duration", "price", "demand", "cost", "revenue", "sales",
    "value", "score", "forecast", "outcome", "response", "kpi",
    "metric", "rate", "amount", "total", "sum", "avg", "mean",
    "wait", "time", "lead", "churn", "conversion", "loss", "profit",
]

# Keywords that suggest a column is a FEATURE (not a target)
FEATURE_KW = [
    "lag", "feature", "input", "_f", "f_", "id", "index", "ts",
    "timestamp", "date", "hour", "day", "week", "month", "flag",
    "code", "category", "noise", "seq", "step", "period",
]


@dataclass
class CandidateScore:
    name: str
    score: float
    signals: dict[str, float]       # signal_name -> 0..1 score
    reasoning: list[str]            # human-readable explanation per signal
    confidence: float               # how certain we are this is the target


@dataclass
class TargetInferenceResult:
    ranked: list[CandidateScore]    # all columns, ranked by score desc
    top: CandidateScore             # best candidate
    detection_confidence: float     # gap-based: how far ahead is #1 vs #2
    auto_select: bool               # True if confidence is high enough


def infer_target(df: pd.DataFrame, profile: ProfileResult) -> TargetInferenceResult:
    """
    Score every column as a potential target variable.
    """
    cols = list(df.columns)
    scored = []

    max_var = max(profile.profiles[c].variance for c in cols) + 1e-9
    max_ac  = max(abs(profile.profiles[c].autocorr_lag1) for c in cols) + 1e-9
    max_mi  = max(profile.avg_mi.get(c, 0) for c in cols) + 1e-9

    for col in cols:
        p = profile.profiles[col]
        signals = {}
        reasoning = []

        # 1. Name heuristic [-1..1]
        ns = _name_score(col)
        signals["name"] = max(0.0, ns)
        if ns > 0.5:
            reasoning.append(f"Name '{col}' matches target keywords strongly")
        elif ns > 0:
            reasoning.append(f"Name '{col}' partially matches target keywords")
        elif ns < 0:
            reasoning.append(f"Name '{col}' looks like a feature (lag/index/date pattern)")
        else:
            reasoning.append(f"Name '{col}' has no strong signal either way")

        # 2. Low collinearity with other features [0..1]
        # Targets sit outside feature clusters — less correlated with the pack
        cs = 1.0 - profile.avg_corr.get(col, 0)
        signals["low_collinear"] = float(cs)
        if cs > 0.7:
            reasoning.append(f"Low average correlation with other columns ({1-cs:.2f}) — not part of a feature cluster")
        elif cs < 0.4:
            reasoning.append(f"High average correlation ({1-cs:.2f}) — likely a feature, not a target")
        else:
            reasoning.append(f"Moderate correlation with other columns ({1-cs:.2f})")

        # 3. High variance [0..1]
        vs = p.variance / max_var
        signals["high_variance"] = float(vs)
        if vs > 0.6:
            reasoning.append(f"High variance (σ²={p.variance:.3f}) — wide range typical of outcome variables")
        elif vs < 0.1:
            reasoning.append(f"Low variance (σ²={p.variance:.3f}) — may be a normalised input feature")
        else:
            reasoning.append(f"Moderate variance (σ²={p.variance:.3f})")

        # 4. Low autocorrelation [0..1]
        # Lag features are highly autocorrelated; targets usually aren't
        acs = 1.0 - abs(p.autocorr_lag1) / max_ac
        signals["low_autocorr"] = float(acs)
        if acs > 0.7:
            reasoning.append(f"Low autocorrelation ({p.autocorr_lag1:.3f}) — not self-predictive like lag features")
        elif acs < 0.3:
            reasoning.append(f"High autocorrelation ({p.autocorr_lag1:.3f}) — behaves like a lag/temporal feature")
        else:
            reasoning.append(f"Moderate autocorrelation ({p.autocorr_lag1:.3f})")

        # 5. High mutual information with others [0..1]
        # If other features are informative about this column, it's the thing being predicted
        mis = profile.avg_mi.get(col, 0) / max_mi
        signals["mutual_info"] = float(mis)
        if mis > 0.6:
            reasoning.append(f"High mutual information with other features — they predict this column well")
        elif mis < 0.2:
            reasoning.append(f"Low mutual information — other features don't explain this column much")
        else:
            reasoning.append(f"Moderate mutual information with other features")

        # 6. Residual variance (variance not explained by best peer) [0..1]
        best_peer_corr = profile.corr_matrix[col].drop(col).abs().max()
        residual = p.variance * (1.0 - best_peer_corr ** 2)
        res_s = residual / max_var
        signals["residual_var"] = float(res_s)
        if res_s > 0.5:
            reasoning.append(f"High residual variance — most of its variation is unexplained by peers")
        else:
            reasoning.append(f"Low residual variance — well explained by correlated columns")

        # Weighted composite score
        score = (
            _name_score_normalised(col) * 0.25 +
            cs   * 0.15 +
            vs   * 0.10 +
            acs  * 0.18 +
            mis  * 0.15 +
            res_s * 0.17
        )

        # Constant columns are terrible targets
        if p.is_constant:
            score = -1.0
            reasoning = ["Column is constant — cannot be a target"]

        scored.append(CandidateScore(
            name=col,
            score=float(score),
            signals=signals,
            reasoning=reasoning,
            confidence=0.0,  # filled below
        ))

    ranked = sorted(scored, key=lambda x: -x.score)

    # Gap-based detection confidence
    gap = ranked[0].score - ranked[1].score if len(ranked) > 1 else 1.0
    detection_confidence = min(1.0, gap / 0.15)

    # Assign per-candidate confidence relative to top
    for c in ranked:
        c.confidence = max(0.0, 1.0 - abs(ranked[0].score - c.score) / 0.5)

    return TargetInferenceResult(
        ranked=ranked,
        top=ranked[0],
        detection_confidence=float(detection_confidence),
        auto_select=detection_confidence > 0.60,
    )


def construct_target(
    df: pd.DataFrame,
    source_col: str,
    horizon: int,
) -> tuple[pd.DataFrame, np.ndarray, str]:
    """
    Construct a forecast target by shifting source_col forward by horizon.
    Returns (X_df, y_array, target_name).
    X_df has the first (n - horizon) rows.
    y_array is source_col shifted forward by horizon.
    """
    if source_col not in df.columns:
        raise ValueError(f"Column '{source_col}' not in dataset")
    if horizon < 1 or horizon >= len(df):
        raise ValueError(f"Horizon must be between 1 and {len(df)-1}")

    n = len(df)
    X = df.iloc[:n - horizon].reset_index(drop=True)
    y = df[source_col].values[horizon:]
    target_name = f"{source_col}_t+{horizon}"

    return X, y, target_name


# ── Private helpers ──────────────────────────────────────────────────

def _name_score(name: str) -> float:
    n = name.lower().strip()
    # Exact match or boundary match → strong signal
    if any(kw == n or n.endswith("_" + kw) or n.startswith(kw + "_") for kw in TARGET_KW):
        return 1.0
    # Substring match
    if any(kw in n for kw in TARGET_KW):
        return 0.6
    # Feature keyword → penalty
    if any(kw in n for kw in FEATURE_KW):
        return -0.8
    return 0.0


def _name_score_normalised(name: str) -> float:
    """Maps _name_score [-1..1] → [0..1] for weighted sum."""
    raw = _name_score(name)
    return (raw + 1.0) / 2.0
