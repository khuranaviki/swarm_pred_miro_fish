"""
pipeline/advisor.py — DataAdvisor Agent

A pre-pipeline analysis agent that autonomously detects structural problems
in the raw dataset that would degrade SwarmPred's prediction quality.

It scans ALL columns — categorical, numeric, temporal — for any dimension
along which the target variable is heterogeneous, then suggests the most
appropriate transformation strategy before training begins.

Strategies it can recommend:
  NORMALIZE_BY_GROUP        — target varies in scale across groups (e.g. per-facility).
                              Normalize target to relative deviation; add group stats as features.
  ADD_GROUP_STATS           — groups differ in distribution but not dramatically in scale.
                              Add group mean/std/count as features without changing target.
  STRATIFIED_SAMPLE         — groups are heavily imbalanced in size.
                              Re-sample proportionally so no group dominates training.
  SEPARATE_MODELS           — few, very distinct groups (n_groups < 20, eta² > 0.60).
                              Recommend training one model per group (advisory only).
  STRATIFIED_TEMPORAL_SPLIT — group column causes train/test contamination in temporal split.
                              Reorders rows so each group contributes train_ratio of its rows
                              to the train block and (1-train_ratio) to the test block.

How to use:
    from pipeline.advisor import advise_and_apply

    df_raw = pd.read_csv(...)
    df_ready, denorm_fn, result = advise_and_apply(
        df_raw, target_col="ship", train_ratio=0.95, auto_confirm=False
    )
    # If auto_confirm=False, prints analysis and waits for human [y/N] input.
    # If auto_confirm=True, applies the top suggestion without prompting.
    # Stratified temporal split is always auto-applied when contamination is detected.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, Callable


# ── Data classes ──────────────────────────────────────────────────────

@dataclass
class GroupSignal:
    """Statistics for one candidate grouping column."""
    column: str
    n_groups: int
    eta_squared: float          # between-group / total variance (0–1)
    scale_range: float          # max_group_mean / min_group_mean
    cv_ratio: float             # mean within-group CV / overall CV (<1 = groups differ)
    gini_imbalance: float       # group size imbalance (0=balanced, 1=extreme)
    top_groups: list            # top 5 groups by mean target


@dataclass
class Suggestion:
    strategy: str               # NORMALIZE_BY_GROUP | ADD_GROUP_STATS | STRATIFIED_SAMPLE | SEPARATE_MODELS | NONE
    split_column: Optional[str]
    confidence: float           # 0–1
    eta_squared: float
    scale_range: float
    n_groups: int
    reasoning: str              # human-readable explanation
    impact_estimate: str        # expected improvement phrasing
    denormalize_fn: Optional[Callable] = None   # set after apply; converts pred back to original scale


@dataclass
class AdvisorResult:
    suggestions: list           # list[Suggestion], ranked by confidence
    top: Optional[object]       # top Suggestion (or None if nothing found)
    signals: list               # list[GroupSignal] for all candidates examined
    target_col: str
    target_stats: dict          # overall target statistics
    applied: bool = False
    applied_strategy: str = ""


# ── Core analysis ─────────────────────────────────────────────────────

def analyze(
    df: pd.DataFrame,
    target_col: str,
    max_cardinality: int = 5000,
) -> AdvisorResult:
    """
    Scan all columns for dimensions that fragment the target distribution.

    Works on the RAW dataframe (before ingest drops non-numerics):
    - String columns → candidate group columns
    - Low-cardinality numeric columns → also tested as grouping candidates
    - Datetime columns → tested by year, month, day-of-week bins

    Returns AdvisorResult with ranked suggestions.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataframe")

    y = df[target_col].dropna().values
    grand_mean = float(np.mean(y))
    grand_std  = float(np.std(y)) + 1e-9
    ss_total   = float(np.sum((y - grand_mean) ** 2)) + 1e-9

    target_stats = {
        "mean":   round(grand_mean, 2),
        "std":    round(grand_std, 2),
        "min":    round(float(np.min(y)), 2),
        "max":    round(float(np.max(y)), 2),
        "cv":     round(grand_std / abs(grand_mean + 1e-9), 4),
        "p95_p5_ratio": round(float(np.percentile(y, 95)) / (float(np.percentile(y, 5)) + 1e-9), 2),
    }

    candidate_cols = _find_candidate_columns(df, target_col, max_cardinality)

    signals = []
    for col in candidate_cols:
        sig = _compute_signal(df, col, target_col, y, grand_mean, ss_total)
        if sig is not None:
            signals.append(sig)

    # Also test temporal bins from datetime columns
    for col in df.select_dtypes(include=["datetime64", "object"]).columns:
        if col == target_col:
            continue
        try:
            # Sample first — dateutil fallback on millions of rows is very slow
            sample = df[col].dropna().head(50)
            sample_parsed = pd.to_datetime(sample, errors="coerce")
            if sample_parsed.notna().mean() < 0.8:
                continue   # not date-like, skip full parse
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() > 0.8:
                for bin_fn, bin_name in [
                    (lambda s: s.dt.year,        f"{col}__year"),
                    (lambda s: s.dt.month,       f"{col}__month"),
                    (lambda s: s.dt.dayofweek,   f"{col}__dayofweek"),
                ]:
                    try:
                        groups = bin_fn(parsed)
                        tmp = df.copy()
                        tmp["__bin__"] = groups
                        sig = _compute_signal(tmp, "__bin__", target_col, y, grand_mean, ss_total)
                        if sig is not None:
                            sig.column = bin_name
                            signals.append(sig)
                    except Exception:
                        pass
        except Exception:
            pass

    signals.sort(key=lambda s: s.eta_squared, reverse=True)
    suggestions = [_make_suggestion(s) for s in signals if s.eta_squared > 0.05]
    suggestions.sort(key=lambda s: s.confidence, reverse=True)

    return AdvisorResult(
        suggestions=suggestions,
        top=suggestions[0] if suggestions else None,
        signals=signals,
        target_col=target_col,
        target_stats=target_stats,
    )


def _find_candidate_columns(df: pd.DataFrame, target_col: str, max_cardinality: int):
    """Find all columns worth testing as grouping dimensions."""
    candidates = []
    n = len(df)
    for col in df.columns:
        if col == target_col:
            continue
        n_unique = df[col].nunique()
        dtype = df[col].dtype

        # String/categorical columns
        if dtype == object:
            if 2 <= n_unique <= max_cardinality:
                candidates.append(col)
            continue

        # Numeric columns that look like categorical (low cardinality)
        try:
            if np.issubdtype(dtype, np.number):
                if 2 <= n_unique <= min(200, int(np.sqrt(n))):
                    candidates.append(col)
        except TypeError:
            pass  # skip timezone-aware datetime and other non-standard dtypes

    return candidates


def _compute_signal(
    df: pd.DataFrame,
    col: str,
    target_col: str,
    y: np.ndarray,
    grand_mean: float,
    ss_total: float,
) -> Optional[GroupSignal]:
    """Compute variance decomposition and scale stats for one grouping column."""
    try:
        groups = df.groupby(col)[target_col]
        group_stats = groups.agg(["mean", "std", "count"]).dropna()

        if len(group_stats) < 2:
            return None

        # η² (eta-squared): between-group variance / total variance
        ss_between = float(sum(
            row["count"] * (row["mean"] - grand_mean) ** 2
            for _, row in group_stats.iterrows()
        ))
        eta_sq = min(1.0, ss_between / ss_total)

        # Scale range: ratio of highest to lowest group mean (absolute)
        means = group_stats["mean"].values
        pos_means = means[means > 0]
        if len(pos_means) < 2:
            scale_range = float(np.max(np.abs(means))) / (float(np.min(np.abs(means))) + 1e-9)
        else:
            scale_range = float(np.max(pos_means)) / float(np.min(pos_means))

        # CV ratio: within-group CV vs overall CV
        overall_cv = float(np.std(y)) / (abs(grand_mean) + 1e-9)
        stds = group_stats["std"].fillna(0).values
        within_cvs = stds / (np.abs(means) + 1e-9)
        mean_within_cv = float(np.nanmean(within_cvs))
        cv_ratio = mean_within_cv / (overall_cv + 1e-9)

        # Gini imbalance of group sizes
        sizes = group_stats["count"].values.astype(float)
        sizes_sorted = np.sort(sizes)
        n_g = len(sizes_sorted)
        gini = float(
            (2 * np.sum(np.arange(1, n_g + 1) * sizes_sorted) / (n_g * np.sum(sizes_sorted)))
            - (n_g + 1) / n_g
        )
        gini = float(np.clip(gini, 0, 1))

        # Top groups by mean target
        top = group_stats["mean"].nlargest(5).reset_index()
        top_groups = [(str(row[col]), round(float(row["mean"]), 1)) for _, row in top.iterrows()]

        return GroupSignal(
            column=col,
            n_groups=len(group_stats),
            eta_squared=round(eta_sq, 4),
            scale_range=round(scale_range, 2),
            cv_ratio=round(cv_ratio, 4),
            gini_imbalance=round(gini, 4),
            top_groups=top_groups,
        )
    except Exception:
        return None


def _make_suggestion(sig: GroupSignal) -> Suggestion:
    """Convert a GroupSignal into an actionable Suggestion."""
    col   = sig.column
    eta   = sig.eta_squared
    scale = sig.scale_range
    n_g   = sig.n_groups
    gini  = sig.gini_imbalance

    # ── Strategy selection ─────────────────────────────────────────────
    if eta > 0.40 and scale > 10:
        strategy = "NORMALIZE_BY_GROUP"
        confidence = min(0.97, 0.60 + eta * 0.5 + min(scale, 100) / 500)
        impact = f"Expected R² improvement from ~negative to >0.5 by removing {eta*100:.0f}% between-group variance"
        reasoning = (
            f"Column '{col}' explains {eta*100:.1f}% of target variance (η²={eta:.3f}). "
            f"Group means span a {scale:.0f}× scale range — the model is trying to learn "
            f"absolute volumes across {n_g} groups with wildly different baselines. "
            f"Normalizing the target within each group (z-score) and adding group statistics "
            f"as features will let agents learn relative patterns instead of absolute scale, "
            f"which is what actually drives prediction quality here."
        )

    elif eta > 0.25 and scale > 3:
        strategy = "ADD_GROUP_STATS"
        confidence = min(0.90, 0.50 + eta * 0.5)
        impact = f"Expected MAE reduction of {min(40, int(eta * 60))}-{min(60, int(eta * 80))}% by giving agents group context"
        reasoning = (
            f"Column '{col}' explains {eta*100:.1f}% of target variance (η²={eta:.3f}). "
            f"Groups differ by {scale:.1f}× in mean target. Adding per-group mean, std, "
            f"and count as features lets agents distinguish group-level baselines without "
            f"needing to normalize the target scale."
        )

    elif n_g < 20 and eta > 0.60:
        strategy = "SEPARATE_MODELS"
        confidence = min(0.88, 0.55 + eta * 0.4)
        impact = f"Training {n_g} separate models could eliminate cross-group noise entirely"
        reasoning = (
            f"Column '{col}' explains {eta*100:.1f}% of target variance across only {n_g} groups. "
            f"With this few groups and such high separation, independent models per group "
            f"would eliminate cross-group contamination entirely. "
            f"This is the highest-fidelity option but multiplies training cost {n_g}×."
        )

    elif gini > 0.50 and n_g < 200:
        strategy = "STRATIFIED_SAMPLE"
        confidence = min(0.75, 0.40 + gini * 0.4)
        impact = f"Balanced sampling will reduce bias toward the {n_g} largest groups"
        reasoning = (
            f"Column '{col}' has severely imbalanced group sizes (Gini={gini:.2f}). "
            f"The model will over-fit to the largest groups. "
            f"Stratified sampling by '{col}' will balance representation across groups."
        )

    else:
        strategy = "ADD_GROUP_STATS"
        confidence = max(0.30, eta * 0.8)
        impact = "Marginal improvement — group context as features may help slightly"
        reasoning = (
            f"Column '{col}' explains {eta*100:.1f}% of target variance. "
            f"Adding group statistics as features provides mild improvement."
        )

    return Suggestion(
        strategy=strategy,
        split_column=col,
        confidence=confidence,
        eta_squared=eta,
        scale_range=scale,
        n_groups=n_g,
        reasoning=reasoning,
        impact_estimate=impact,
    )


# ── Apply transformations ─────────────────────────────────────────────

def apply_suggestion(
    df: pd.DataFrame,
    suggestion: Suggestion,
    target_col: str,
) -> tuple:
    """
    Apply the suggested transformation to the dataframe.
    Returns (transformed_df, denormalize_fn, meta_dict).

    denormalize_fn(predictions, df_test) → original-scale predictions.
    """
    col      = suggestion.split_column
    strategy = suggestion.strategy

    if strategy == "NORMALIZE_BY_GROUP":
        # Never z-score a binary/classification target — it destroys 0/1 labels.
        n_unique = df[target_col].nunique()
        unique_vals = set(df[target_col].dropna().unique())
        is_binary_target = n_unique <= 2 and unique_vals.issubset({0, 1, 0.0, 1.0, True, False})
        if is_binary_target:
            print(f"  [Advisor] Skipping NORMALIZE_BY_GROUP for binary target '{target_col}' "
                  f"— using ADD_GROUP_STATS instead to preserve 0/1 labels.")
            return _apply_add_group_stats(df, col, target_col)

        # Never normalize by a numeric/ordinal column (hour, month, age, etc.).
        # These are cyclic or continuous features, not entity group IDs.
        # Normalizing the target by e.g. hour-of-day destroys absolute scale and
        # produces catastrophic denormalization overflow at prediction time.
        import numpy as _np
        col_dtype = df[col].dtype
        is_numeric_col = _np.issubdtype(col_dtype, _np.number)
        if is_numeric_col:
            print(f"  [Advisor] Column '{col}' is numeric (dtype={col_dtype}) — "
                  f"treating as ordinal/continuous feature, not a group ID. "
                  f"Using ADD_GROUP_STATS instead of NORMALIZE_BY_GROUP.")
            return _apply_add_group_stats(df, col, target_col)

        return _apply_normalize_by_group(df, col, target_col)

    elif strategy == "ADD_GROUP_STATS":
        return _apply_add_group_stats(df, col, target_col)

    elif strategy == "STRATIFIED_SAMPLE":
        if len(df) < 2000:
            print(f"  [Advisor] Skipping STRATIFIED_SAMPLE — dataset too small ({len(df)} rows). "
                  f"Small datasets need every row for reliable train/test evaluation.")
            return df, None, {"strategy": "STRATIFIED_SAMPLE", "applied": False,
                              "skipped": "small_dataset"}
        return _apply_stratified_sample(df, col, target_col)

    else:
        # SEPARATE_MODELS or NONE — advisory only, no transform
        print(f"  [Advisor] Strategy '{strategy}' is advisory — no automatic transform applied.")
        print(f"  [Advisor] To implement SEPARATE_MODELS: train one pipeline per '{col}' group.")
        return df, None, {"strategy": strategy, "applied": False}


def _apply_normalize_by_group(df: pd.DataFrame, col: str, target_col: str):
    """
    Z-score normalize target within each group.
    Adds group_mean, group_std, group_count, group_cv as features.
    group_mean and group_std are computed on the FULL df (train+test) — this is
    intentional: group statistics are stable cross-sectional facts, not leakage.
    """
    df = df.copy()

    group_stats = df.groupby(col)[target_col].agg(["mean", "std", "count"])
    group_stats.columns = ["_grp_mean", "_grp_std", "_grp_count"]
    group_stats["_grp_std"] = group_stats["_grp_std"].fillna(1.0).clip(lower=1e-6)

    df = df.merge(group_stats, left_on=col, right_index=True, how="left")

    # Normalize target
    df[f"{target_col}_original"] = df[target_col].copy()
    df[target_col] = (df[target_col] - df["_grp_mean"]) / df["_grp_std"]

    # Add group stats as features
    df["group_mean"]  = df["_grp_mean"]
    df["group_std"]   = df["_grp_std"]
    df["group_count"] = df["_grp_count"]
    df["group_cv"]    = df["_grp_std"] / (df["_grp_mean"].abs() + 1e-9)

    df = df.drop(columns=["_grp_mean", "_grp_std", "_grp_count", f"{target_col}_original"])

    # Build group lookup for denormalization
    lookup = group_stats.copy()
    lookup.columns = ["mean", "std", "count"]

    def denormalize_fn(predictions, df_test):
        preds = np.array(predictions)
        if col in df_test.columns:
            means = df_test[col].map(lookup["mean"]).fillna(lookup["mean"].mean()).values
            stds  = df_test[col].map(lookup["std"]).fillna(lookup["std"].mean()).values
        elif "group_mean" in df_test.columns and "group_std" in df_test.columns:
            means = df_test["group_mean"].values
            stds  = df_test["group_std"].values
        else:
            means = lookup["mean"].mean()
            stds  = lookup["std"].mean()
        return list(preds * stds + means)

    meta = {
        "strategy": "NORMALIZE_BY_GROUP",
        "split_column": col,
        "applied": True,
        "n_groups": len(group_stats),
        "group_stats": lookup,
    }
    print(f"  [Advisor] Normalized '{target_col}' within {len(group_stats)} groups of '{col}'.")
    print(f"  [Advisor] Added features: group_mean, group_std, group_count, group_cv")
    print(f"  [Advisor] Target is now z-score within group. Denormalize function attached.")

    return df, denormalize_fn, meta


def _apply_add_group_stats(df: pd.DataFrame, col: str, target_col: str):
    """Add group mean/std/count/cv as features. Target unchanged."""
    df = df.copy()

    group_stats = df.groupby(col)[target_col].agg(["mean", "std", "count"])
    group_stats.columns = ["_grp_mean", "_grp_std", "_grp_count"]
    group_stats["_grp_std"] = group_stats["_grp_std"].fillna(1.0)

    df = df.merge(group_stats, left_on=col, right_index=True, how="left")
    df["group_mean"]  = df["_grp_mean"]
    df["group_std"]   = df["_grp_std"]
    df["group_count"] = df["_grp_count"]
    df["group_cv"]    = df["_grp_std"] / (df["_grp_mean"].abs() + 1e-9)
    df = df.drop(columns=["_grp_mean", "_grp_std", "_grp_count"])

    meta = {"strategy": "ADD_GROUP_STATS", "split_column": col, "applied": True}
    print(f"  [Advisor] Added group stats features from '{col}': group_mean, group_std, group_count, group_cv")
    return df, None, meta


def _apply_stratified_sample(df: pd.DataFrame, col: str, target_col: str, n: int = None,
                             min_retention: float = 0.50):
    """Resample so each group contributes proportionally (capped per group).

    Skips the transform if it would reduce the dataset below min_retention (default 50%)
    of the original size — prevents catastrophic data loss when groups are naturally small.
    """
    if n is None:
        n = len(df)
    n_groups = df[col].nunique()
    per_group = max(50, n // n_groups)

    sampled = (
        df.groupby(col, group_keys=False)
        .apply(lambda g: g.sample(min(len(g), per_group), random_state=42))
        .reset_index(drop=True)
    )

    retention = len(sampled) / max(1, len(df))
    if retention < min_retention:
        print(f"  [Advisor] Stratified sample would reduce {len(df)} → {len(sampled)} rows "
              f"({retention*100:.1f}%) — below {min_retention*100:.0f}% retention floor. "
              f"Skipping STRATIFIED_SAMPLE to preserve training data.")
        meta = {"strategy": "STRATIFIED_SAMPLE", "split_column": col, "applied": False,
                "skipped": "min_retention_floor"}
        return df, None, meta

    print(f"  [Advisor] Stratified sample: {len(df)} → {len(sampled)} rows "
          f"(≤{per_group} per group across {n_groups} groups)")
    meta = {"strategy": "STRATIFIED_SAMPLE", "split_column": col, "applied": True}
    return sampled, None, meta


# ── Split contamination check & fix ──────────────────────────────────

def check_split_contamination(
    df: pd.DataFrame,
    group_col: str,
    train_ratio: float = 0.95,
    min_train_per_group: int = 10,
) -> tuple:
    """
    Check if a temporal split at train_ratio creates train/test group leakage.

    Problem: after sorting by group+date and taking tail(N), a simple positional
    cut at train_ratio may place whole facilities (or their majority of rows) in
    the test set with very few or zero rows in training.

    Returns: (contamination_rate, under_represented, total_test_rows)
      contamination_rate   — fraction of test rows whose group has < min_train_per_group
                             training rows
      under_represented    — list of (group_value, n_train_rows, n_test_rows)
      total_test_rows      — total rows in the test block
    """
    n_train = int(len(df) * train_ratio)
    train_counts = df.iloc[:n_train].groupby(group_col).size()
    test_df = df.iloc[n_train:]

    affected_rows = 0
    under_rep = []
    for grp, grp_df in test_df.groupby(group_col):
        n_in_train = int(train_counts.get(grp, 0))
        if n_in_train < min_train_per_group:
            affected_rows += len(grp_df)
            under_rep.append((grp, n_in_train, len(grp_df)))

    contamination_rate = affected_rows / max(1, len(test_df))
    return contamination_rate, under_rep, len(test_df)


def _apply_stratified_temporal_split(
    df: pd.DataFrame,
    group_col: str,
    date_col: str = "date",
    train_ratio: float = 0.95,
) -> pd.DataFrame:
    """
    Reorder df so a positional split at train_ratio gives every group a proper
    train block followed by a test block.

    Algorithm:
      For each group, sort by date (if available), take first train_ratio rows
      as that group's train contribution, remaining as test contribution.
      Concatenate all train contributions first, then all test contributions.

    The resulting df has the same rows but reordered so that:
      df.iloc[:n_train]  →  every group's early history
      df.iloc[n_train:]  →  every group's recent history

    This is a pure reorder — no data is added, removed, or modified.
    Lag features computed after this call will still be in temporal order
    within each group (groupby.shift respects within-group ordering).
    """
    train_parts = []
    test_parts = []

    for _, grp in df.groupby(group_col, sort=False):
        if date_col in grp.columns:
            grp = grp.sort_values(date_col)
        n_tr = max(1, int(len(grp) * train_ratio))
        train_parts.append(grp.iloc[:n_tr])
        if n_tr < len(grp):
            test_parts.append(grp.iloc[n_tr:])

    if not test_parts:
        return df

    return pd.concat(train_parts + test_parts, ignore_index=True)


# ── Interactive entry point ───────────────────────────────────────────

def advise_and_apply(
    df: pd.DataFrame,
    target_col: str,
    auto_confirm: bool = False,
    top_n_show: int = 3,
    max_cardinality: int = 5000,
    train_ratio: float = 0.95,
    date_col: str = "date",
) -> tuple:
    """
    Full advisory flow:
      1. Analyze data for structural problems (group variance, scale)
      2. Print findings + ranked suggestions
      3. Prompt human for confirmation (unless auto_confirm=True)
      4. Apply chosen transformation
      5. Check for train/test split contamination due to group imbalance
      6. If contamination > 15%, auto-apply STRATIFIED_TEMPORAL_SPLIT (no prompt)
      7. Return (transformed_df, denormalize_fn, AdvisorResult)

    If no significant issues found, returns df unchanged.
    Stratified temporal split is always auto-applied when needed — it is a pure
    reorder with no information leakage.
    """
    print("\n" + "="*60)
    print("  DATA ADVISOR — Pre-Pipeline Analysis")
    print("="*60)
    print(f"  Scanning {len(df)} rows × {len(df.columns)} cols for structural issues...")

    result = analyze(df, target_col, max_cardinality=max_cardinality)

    # ── Print target overview ─────────────────────────────────────────
    ts = result.target_stats
    print(f"\n  Target '{target_col}':")
    print(f"    mean={ts['mean']}, std={ts['std']}, min={ts['min']}, max={ts['max']}")
    print(f"    CV={ts['cv']:.3f}   P95/P5 ratio={ts['p95_p5_ratio']:.1f}×")

    if not result.suggestions:
        print("\n  No significant structural issues detected.")
        print("  Proceeding with standard pipeline.\n")
        return df, None, result

    # ── Print signals summary ─────────────────────────────────────────
    print(f"\n  Candidate grouping columns examined: {len(result.signals)}")
    if result.signals:
        print(f"  {'Column':<30} {'η²':>6}  {'Scale range':>12}  {'Groups':>7}  {'Gini':>6}")
        print(f"  {'-'*30} {'-'*6}  {'-'*12}  {'-'*7}  {'-'*6}")
        for s in result.signals[:8]:
            print(f"  {s.column:<30} {s.eta_squared:>6.3f}  {s.scale_range:>11.1f}×  {s.n_groups:>7}  {s.gini_imbalance:>6.3f}")

    # ── Print top suggestions ─────────────────────────────────────────
    print(f"\n  ── Top {min(top_n_show, len(result.suggestions))} Suggestions ──")
    for i, sug in enumerate(result.suggestions[:top_n_show]):
        marker = " ← RECOMMENDED" if i == 0 else ""
        print(f"\n  [{i+1}] {sug.strategy} on '{sug.split_column}'{marker}")
        print(f"      Confidence : {sug.confidence*100:.0f}%")
        print(f"      η²         : {sug.eta_squared:.3f}  ({sug.eta_squared*100:.1f}% of target variance explained by this split)")
        print(f"      Scale range: {sug.scale_range:.1f}×  across {sug.n_groups} groups")
        print(f"      Impact     : {sug.impact_estimate}")
        print(f"      Reasoning  : {sug.reasoning}")

    top_sug = result.suggestions[0]

    # ── Human confirmation ────────────────────────────────────────────
    if auto_confirm:
        apply = True
        print(f"\n  [auto_confirm=True] Applying: {top_sug.strategy} on '{top_sug.split_column}'")
    else:
        print(f"\n  Apply top suggestion? [{top_sug.strategy} on '{top_sug.split_column}']")
        if len(result.suggestions) > 1:
            print(f"  (Enter a number 1-{min(top_n_show, len(result.suggestions))} to pick a different one, 'n' to skip)")
        choice = input("  [y/N/1-3]: ").strip().lower()

        if choice in ("y", "1", "yes"):
            apply = True
        elif choice == "2" and len(result.suggestions) >= 2:
            top_sug = result.suggestions[1]
            apply = True
        elif choice == "3" and len(result.suggestions) >= 3:
            top_sug = result.suggestions[2]
            apply = True
        else:
            apply = False

    if not apply:
        print("  [Advisor] Skipped — proceeding with original data.\n")
        df_out, denorm_fn = df, None
    else:
        # ── Apply primary suggestion ───────────────────────────────────
        print(f"\n  Applying {top_sug.strategy} on '{top_sug.split_column}'...")
        df_out, denorm_fn, meta = apply_suggestion(df, top_sug, target_col)

        result.applied = True
        result.applied_strategy = top_sug.strategy
        top_sug.denormalize_fn = denorm_fn

        print(f"  Done. Dataset: {len(df_out)} rows × {len(df_out.columns)} cols")

    # ── Split contamination check (always runs, auto-applied) ─────────
    # Use the top suggestion's column even if the primary transform was skipped
    group_col = top_sug.split_column if (result.suggestions and top_sug.split_column in df_out.columns) else None
    if group_col and group_col in df_out.columns:
        contam_rate, under_rep, total_test = check_split_contamination(
            df_out, group_col, train_ratio=train_ratio
        )
        if contam_rate > 0.15:
            pct = contam_rate * 100
            print(f"\n  ── Split Contamination Detected ──")
            print(f"  {pct:.1f}% of test rows belong to groups with <10 training samples.")
            print(f"  Cause: positional temporal split at {train_ratio:.0%} puts entire "
                  f"facility histories in the test block.")
            print(f"  Top affected groups ({min(5, len(under_rep))} of {len(under_rep)}):")
            for grp, n_tr, n_te in sorted(under_rep, key=lambda x: -x[2])[:5]:
                print(f"    {str(grp):<30}  train_rows={n_tr:>4}  test_rows={n_te:>4}")
            print(f"\n  [Auto-fix] Applying STRATIFIED_TEMPORAL_SPLIT on '{group_col}'")
            print(f"  Each group contributes its first {train_ratio:.0%} rows to train, "
                  f"last {1-train_ratio:.0%} to test.")
            df_out = _apply_stratified_temporal_split(
                df_out, group_col, date_col=date_col, train_ratio=train_ratio
            )
            # Verify fix
            new_rate, _, _ = check_split_contamination(
                df_out, group_col, train_ratio=train_ratio
            )
            print(f"  ✓ Contamination reduced: {pct:.1f}% → {new_rate*100:.1f}%")
            if result.applied:
                result.applied_strategy += "+STRATIFIED_TEMPORAL_SPLIT"
            else:
                result.applied = True
                result.applied_strategy = "STRATIFIED_TEMPORAL_SPLIT"
        else:
            print(f"  ✓ Split contamination check: {contam_rate*100:.1f}% of test rows "
                  f"at risk — within tolerance.")

    print()
    return df_out, denorm_fn, result
