"""
pipeline/problem_detector.py — Automatic problem type detection.

Analyzes a dataset and target column to produce a ProblemSpec that drives
the rest of the pipeline (batch strategy, feedback mode, memory bucketing).

Detects:
  problem_type   — TIME_SERIES | CROSS_SECTIONAL
  target_type    — REGRESSION | BINARY_CLASS | MULTI_CLASS
  batch_strategy — ROLLING_WINDOW | RANDOM | STRATIFIED
  feedback_mode  — NEXT_PERIOD | DELAYED_OUTCOME
  horizon        — 0 = same-row prediction, N = predict N steps ahead

Detection signals (no user required for auto_confirm=True):
  - datetime column present            → TIME_SERIES
  - target autocorrelation ≥ 0.30      → TIME_SERIES (with lower confidence)
  - monotonically increasing index     → TIME_SERIES hint
  - target unique values ≤ 2           → BINARY_CLASS
  - target unique values 3–20 + int    → MULTI_CLASS
  - otherwise                          → REGRESSION

Interactive mode asks user to confirm or override each field.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, List


# ── ProblemSpec ───────────────────────────────────────────────────────

@dataclass
class ProblemSpec:
    problem_type: str            # "TIME_SERIES" | "CROSS_SECTIONAL"
    target_type: str             # "REGRESSION" | "BINARY_CLASS" | "MULTI_CLASS"
    batch_strategy: str          # "ROLLING_WINDOW" | "RANDOM" | "STRATIFIED"
    feedback_mode: str           # "NEXT_PERIOD" | "DELAYED_OUTCOME"
    horizon: int                 # 0 = same row, N = predict N ahead
    n_classes: int               # 1 for regression, 2+ for classification
    class_balance: float         # minority-class ratio (1.0 for regression)
    temporal_col: Optional[str]  # detected date/time column name
    group_col: Optional[str]     # detected entity/group column name
    target_col: str
    detection_confidence: float
    detection_notes: List[str]   = field(default_factory=list)
    user_confirmed: bool         = False


# ── Public API ────────────────────────────────────────────────────────

def detect_problem(
    df: pd.DataFrame,
    target_col: str,
    auto_confirm: bool = False,
    llm_client=None,
) -> ProblemSpec:
    """
    Analyze df and return a ProblemSpec.

    If auto_confirm=False, prints results and prompts the user to
    confirm or override each field interactively.
    """
    notes: List[str] = []

    print("\n" + "=" * 60)
    print("  PROBLEM DETECTOR")
    print("=" * 60)
    print(f"  Dataset : {len(df)} rows × {len(df.columns)} cols")
    print(f"  Target  : '{target_col}'")
    print()

    # ── 1. Target type ────────────────────────────────────────────────
    target = df[target_col]
    n_unique = int(target.nunique())
    target_type, n_classes, class_balance = _detect_target_type(target, n_unique)
    notes.append(
        f"Target '{target_col}': {n_unique} unique values → {target_type} "
        f"(minority={class_balance:.3f})"
    )
    print(f"  [1/4] Target type      : {target_type}  "
          f"({n_unique} unique, minority_ratio={class_balance:.3f})")

    # ── 2. Problem type ───────────────────────────────────────────────
    temporal_col, group_col = _detect_temporal_structure(df)
    autocorr    = _autocorr_lag1(df, target_col)

    # Check for temporal column name hints (even if dtype is int, not datetime)
    _temporal_name_hints = {"date", "time", "timestamp", "datetime", "ds", "dt",
                            "year", "week", "period", "fiscal", "quarter", "month",
                            "day", "hour", "minute", "second", "epoch", "ts"}
    _has_temporal_name_hint = any(
        any(hint in col.lower() for hint in _temporal_name_hints)
        for col in df.columns if col != target_col
    )

    if temporal_col is not None:
        problem_type = "TIME_SERIES"
        confidence   = 0.95
        notes.append(f"Datetime column '{temporal_col}' detected → TIME_SERIES")
    elif abs(autocorr) >= 0.60 and _has_temporal_name_hint:
        # High autocorrelation AND a temporal column name hint → TIME_SERIES.
        # Requiring BOTH avoids mis-classifying geographically/alphabetically-ordered
        # cross-sectional data (e.g. California Housing has spatial autocorr ≈ 0.85
        # but no temporal column, so it should be CROSS_SECTIONAL).
        problem_type = "TIME_SERIES"
        confidence   = 0.75
        notes.append(
            f"Target autocorr_lag1={autocorr:.3f} ≥ 0.60 + temporal name hint → TIME_SERIES"
        )
    else:
        problem_type = "CROSS_SECTIONAL"
        confidence   = 0.85
        notes.append("No temporal structure detected → CROSS_SECTIONAL")

    print(f"  [2/4] Problem type     : {problem_type}  "
          f"(autocorr={autocorr:.3f}, temporal_col='{temporal_col}', group_col='{group_col}')")

    # ── 3. Batch strategy + feedback mode ─────────────────────────────
    if problem_type == "TIME_SERIES":
        batch_strategy = "ROLLING_WINDOW"
        feedback_mode  = "NEXT_PERIOD"
    else:
        batch_strategy = "STRATIFIED" if target_type != "REGRESSION" else "RANDOM"
        feedback_mode  = "DELAYED_OUTCOME"

    print(f"  [3/4] Batch strategy   : {batch_strategy}")
    print(f"  [4/4] Feedback mode    : {feedback_mode}")
    print(f"\n  Detection confidence   : {confidence:.0%}")
    for n in notes:
        print(f"    • {n}")

    # ── Optional LLM sanity check ─────────────────────────────────────
    if llm_client:
        llm_note = _llm_validate(
            llm_client, target_col, target_type, problem_type,
            n_unique, class_balance, notes
        )
        if llm_note:
            print(f"\n  LLM note: {llm_note}")

    # ── Build spec ────────────────────────────────────────────────────
    spec = ProblemSpec(
        problem_type       = problem_type,
        target_type        = target_type,
        batch_strategy     = batch_strategy,
        feedback_mode      = feedback_mode,
        horizon            = 0,
        n_classes          = n_classes,
        class_balance      = class_balance,
        temporal_col       = temporal_col,
        group_col          = group_col,
        target_col         = target_col,
        detection_confidence = confidence,
        detection_notes    = notes,
    )

    if auto_confirm:
        spec.user_confirmed = True
        print("\n  ✓ Auto-confirmed.")
        return spec

    return _interactive_confirm(spec)


# ── Detection helpers ─────────────────────────────────────────────────

def _detect_target_type(target: pd.Series, n_unique: int):
    """Returns (target_type, n_classes, class_balance)."""

    # Non-numeric → classification
    if not pd.api.types.is_numeric_dtype(target):
        target_type = "BINARY_CLASS" if n_unique == 2 else "MULTI_CLASS"
        vc = target.value_counts(normalize=True)
        minority = float(vc.iloc[-1])
        return target_type, n_unique, minority

    # Binary numeric (0/1 or two values)
    if n_unique <= 2:
        vc = target.value_counts(normalize=True)
        minority = float(vc.iloc[-1])
        return "BINARY_CLASS", 2, minority

    # Small integer set → multi-class
    if n_unique <= 20 and _all_integers(target):
        vc = target.value_counts(normalize=True)
        minority = float(vc.iloc[-1])
        return "MULTI_CLASS", n_unique, minority

    # Continuous
    return "REGRESSION", 1, 1.0


def _all_integers(series: pd.Series) -> bool:
    try:
        vals = series.dropna()
        return bool(np.all(vals == vals.astype(int)))
    except Exception:
        return False


def _detect_temporal_structure(df: pd.DataFrame):
    """Returns (temporal_col, group_col) by inspecting column dtypes."""
    temporal_col = None
    group_col    = None

    # Look for explicit datetime dtype
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            temporal_col = col
            break

    # Try to parse date-like string columns
    if temporal_col is None:
        for col in df.select_dtypes(include="object").columns:
            sample = df[col].dropna().head(30)
            try:
                parsed = pd.to_datetime(sample, infer_datetime_format=True, errors="raise")
                if parsed.notna().mean() >= 0.8:
                    temporal_col = col
                    break
            except Exception:
                continue

    # Group column: high-cardinality string with many repeats
    for col in df.select_dtypes(include="object").columns:
        if col == temporal_col:
            continue
        n_uniq   = df[col].nunique()
        avg_rows = len(df) / max(n_uniq, 1)
        if 2 <= n_uniq <= len(df) * 0.5 and avg_rows >= 3:
            group_col = col
            break

    return temporal_col, group_col


def _autocorr_lag1(df: pd.DataFrame, target_col: str) -> float:
    try:
        series = df[target_col].dropna()
        if len(series) < 30:
            return 0.0
        return float(series.autocorr(lag=1))
    except Exception:
        return 0.0



def _llm_validate(
    llm_client,
    target_col: str,
    target_type: str,
    problem_type: str,
    n_unique: int,
    class_balance: float,
    notes: List[str],
) -> Optional[str]:
    prompt = (
        f"Dataset auto-detection result:\n"
        f"  target='{target_col}', unique_values={n_unique}, "
        f"minority_ratio={class_balance:.3f}\n"
        f"  detected: {problem_type} / {target_type}\n"
        f"  signals: {'; '.join(notes)}\n\n"
        f"In one sentence: confirm whether this detection looks correct "
        f"and flag any concern."
    )
    try:
        resp = llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=80,
            temperature=0.1,
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return None


# ── Interactive confirmation ──────────────────────────────────────────

def _interactive_confirm(spec: ProblemSpec) -> ProblemSpec:
    print("\n  Press Enter to accept each value, or type an override.")
    print("  " + "-" * 50)

    # Problem type
    raw = input(
        f"  Problem type [TIME_SERIES / CROSS_SECTIONAL]  ({spec.problem_type}): "
    ).strip().upper()
    if raw in ("TIME_SERIES", "CROSS_SECTIONAL"):
        spec.problem_type = raw
        # Re-derive dependent fields
        if spec.problem_type == "TIME_SERIES":
            spec.batch_strategy = "ROLLING_WINDOW"
            spec.feedback_mode  = "NEXT_PERIOD"
        else:
            spec.batch_strategy = "STRATIFIED" if spec.target_type != "REGRESSION" else "RANDOM"
            spec.feedback_mode  = "DELAYED_OUTCOME"

    # Target type
    raw = input(
        f"  Target type   [REGRESSION / BINARY_CLASS / MULTI_CLASS]  ({spec.target_type}): "
    ).strip().upper()
    if raw in ("REGRESSION", "BINARY_CLASS", "MULTI_CLASS"):
        spec.target_type = raw

    # Horizon (time series only)
    if spec.problem_type == "TIME_SERIES":
        raw = input(
            f"  Forecast horizon (0 = same row, N = predict N steps ahead)  ({spec.horizon}): "
        ).strip()
        if raw.lstrip("-").isdigit():
            spec.horizon = int(raw)

    # Batch strategy
    opts = "ROLLING_WINDOW" if spec.problem_type == "TIME_SERIES" else "RANDOM / STRATIFIED"
    raw = input(
        f"  Batch strategy [{opts}]  ({spec.batch_strategy}): "
    ).strip().upper()
    if raw in ("ROLLING_WINDOW", "RANDOM", "STRATIFIED"):
        spec.batch_strategy = raw

    spec.user_confirmed = True
    print(f"\n  ✓ Problem spec confirmed:")
    print(f"    {spec.problem_type} / {spec.target_type} / "
          f"{spec.batch_strategy} / horizon={spec.horizon}")
    return spec
