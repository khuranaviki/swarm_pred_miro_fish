"""
run_generic_batched.py — File-agnostic batch training pipeline for SwarmPred.

Replaces run_batched_b2c.py with a fully configurable entrypoint that accepts
any CSV, JSON, or Parquet file. Handles:
  - Auto-encoding of categorical columns
  - Auto-generation of temporal features from a date column
  - Auto-generation of lag features for time-series problems with a group column
  - DataAdvisor (NORMALIZE_BY_GROUP, ADD_GROUP_STATS, STRATIFIED_TEMPORAL_SPLIT)
  - Automatic problem-type detection
  - Adaptive cold/warm batch training
  - Results written to {output_dir}/results.json and {output_dir}/training_progress.json

Usage (CLI):
    python run_generic_batched.py --config path/to/config.json
    python run_generic_batched.py --data path/to/file.csv --target TargetCol

Usage (Python):
    from run_generic_batched import run_pipeline
    run_pipeline(config)
"""

import os
import sys
import json
import time
import uuid
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import asdict
from typing import Optional, Dict, Any

# ── Load .env ─────────────────────────────────────────────────────────
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

sys.path.insert(0, str(Path(__file__).parent))

from pipeline.advisor import (
    advise_and_apply, apply_suggestion, _apply_stratified_temporal_split,
)
from pipeline.ingest import load_dataframe
from pipeline.profiler import profile_dataset
from pipeline.clusterer import cluster_features
from pipeline.splitter import split_dataset
from pipeline.agents import SwarmAgent
from pipeline.orchestrator import Orchestrator
from pipeline.coordinator import SwarmCoordinator
from pipeline.evaluator import evaluate
from pipeline.problem_detector import detect_problem
from pipeline.trainer import make_trainer
from pipeline.batch_generator import make_batch_generator_factory


# ── Lag-period auto-detection ─────────────────────────────────────────

def _auto_lag_periods(X: "pd.DataFrame") -> list:
    """
    Infer sensible target-lag periods from feature column names.
      - Hourly data (has 'hr' or 'hour' column):  [1, 24, 168]
      - Daily  data (has 'weekday'/'dayofweek'):   [1, 7, 30]
      - Default TIME_SERIES:                        [1, 7]
    Returns empty list if no meaningful lags can be determined.
    """
    cols_lower = {c.lower() for c in X.columns}
    if "hr" in cols_lower or "hour" in cols_lower:
        return [1, 24, 168]
    if "weekday" in cols_lower or "dayofweek" in cols_lower or "day_of_week" in cols_lower:
        return [1, 7, 30]
    return [1, 7]


# ── Default config values ─────────────────────────────────────────────

DEFAULTS: Dict[str, Any] = {
    "target_col":           None,
    "date_col":             None,
    "group_col":            None,
    "stop_mode":            "convergence",
    "min_r2_gain":          0.05,
    "min_acceptance_rate":  0.05,
    "cold_rows_per_group":  100,
    "warm_rows_per_group":  30,
    "cold_batches":         3,
    "max_batches":          None,
    "time_budget_seconds":  None,
    "run_id":               None,
    "output_dir":           "./runs",
    "warmstart_rounds":     100,
    "coldstart_rounds":     300,
    "max_agents":           6,
    "corr_threshold":       0.50,
    "train_ratio":          0.95,
    "advisor_sample_rows":  50_000,
    "leakage_threshold":    None,   # float 0-1: drop features with |corr(feat,target)| > this
    "problem_type_override": None,  # REGRESSION | BINARY_CLASS | MULTI_CLASS — overrides auto-detection
    "use_smote":            "auto",  # auto | True | False — auto enables SMOTE when positive rate < 25%
    "algorithm":            "lightgbm",  # lightgbm | xgboost | random_forest | extra_trees | auto
    "feature_strategy":     "all_features",   # cluster | all_features | adaptive | auto
    "mutation_p_hyperparam":      0.40,
    "mutation_p_transform":       0.20,
    "mutation_p_algorithm":       0.15,
    "mutation_p_derived_feature": 0.10,
    "mutation_p_feature_set":     0.15,
    # MiroFish-inspired features
    "enable_debate":              False,
    "enable_dual_env":            False,
    "enable_interrogation":       False,
    "interrogation_interval":     3,
    "enable_report":              False,
    "graph_memory":               False,
}


# ── Custom JSON encoder ───────────────────────────────────────────────

class _NumpyEncoder(json.JSONEncoder):
    """Converts numpy scalars, arrays, and non-serialisable types to plain Python.
    NaN and Inf are mapped to None so the output is always valid JSON."""
    def default(self, obj):
        import math
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            v = float(obj)
            return None if not math.isfinite(v) else v
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        if hasattr(obj, "__float__"):
            try:
                v = float(obj)
                return None if not math.isfinite(v) else v
            except Exception:
                pass
        return super().default(obj)

    def iterencode(self, obj, _one_shot=False):
        """Pre-process the whole object to replace NaN/Inf before encoding."""
        import math
        def _clean(o):
            if isinstance(o, dict):
                return {k: _clean(v) for k, v in o.items()}
            if isinstance(o, list):
                return [_clean(v) for v in o]
            if isinstance(o, float) and not math.isfinite(o):
                return None
            return o
        return super().iterencode(_clean(obj), _one_shot)


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, cls=_NumpyEncoder)


# ── Data loading ──────────────────────────────────────────────────────

def _load_file(data_path: str) -> pd.DataFrame:
    p = Path(data_path)
    ext = p.suffix.lower()
    print(f"Loading {p} ...", flush=True)
    if ext == ".parquet":
        df = pd.read_parquet(p)
    elif ext == ".json":
        df = pd.read_json(p)
    else:
        # default: CSV (also catches .tsv etc. with sep auto-detect)
        df = pd.read_csv(p)
    print(f"  Raw shape: {df.shape}", flush=True)
    return df


# ── Feature engineering ───────────────────────────────────────────────

def _encode_categoricals(df: pd.DataFrame, target_col: Optional[str]) -> pd.DataFrame:
    """Label-encode all object/category columns except target_col."""
    df = df.copy()
    for col in df.columns:
        if col == target_col:
            continue
        if df[col].dtype == object or str(df[col].dtype) == "category":
            codes = {v: i for i, v in enumerate(sorted(df[col].dropna().unique(), key=str))}
            df[col] = df[col].map(codes).fillna(-1).astype(int)
    return df


def _add_temporal_features(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Derive year, month, dayofweek, week_of_year, is_weekend from a date column."""
    df = df.copy()
    if date_col not in df.columns:
        return df
    parsed = pd.to_datetime(df[date_col], errors="coerce")
    valid = parsed.notna()
    if valid.sum() == 0:
        return df
    df["year"]        = parsed.dt.year.where(valid, 0).astype(int)
    df["month"]       = parsed.dt.month.where(valid, 0).astype(int)
    df["dayofweek"]   = parsed.dt.dayofweek.where(valid, 0).astype(int)
    df["week_of_year"] = (
        parsed.dt.isocalendar().week
        .fillna(0).astype(int)
    )
    df["is_weekend"]  = parsed.dt.dayofweek.isin([5, 6]).where(valid, False).astype(int)
    print(f"  Temporal features added from '{date_col}'.", flush=True)
    return df


_LAG_COLS = ["y_lag1", "y_lag7", "y_roll7", "y_lag30", "y_roll30"]


def _add_lag_features(
    df: pd.DataFrame,
    group_col: str,
    target_col: str,
) -> pd.DataFrame:
    """Add grouped lag features (y_lag1, y_lag7, y_roll7, y_lag30, y_roll30) per group_col."""
    df = df.copy()
    if group_col not in df.columns or target_col not in df.columns:
        return df
    grp = df.groupby(group_col)[target_col]
    df["y_lag1"]   = grp.shift(1)
    df["y_lag7"]   = grp.shift(7)
    df["y_roll7"]  = grp.transform(lambda s: s.shift(1).rolling(7,  min_periods=3).mean())
    df["y_lag30"]  = grp.shift(30)
    df["y_roll30"] = grp.transform(lambda s: s.shift(1).rolling(30, min_periods=10).mean())
    # Require at least 7-lag to be valid (drop early rows)
    req_cols = ["y_lag1", "y_lag7", "y_roll7"]
    before = len(df)
    mask = df[req_cols].notna().all(axis=1)
    df = df[mask].reset_index(drop=True)
    print(
        f"  Grouped lag features added (y_lag1/7/30, y_roll7/30). "
        f"Dropped {before - len(df)} rows with NaN lags.",
        flush=True,
    )
    return df


def _add_global_lag_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """
    Add global lag features for time-series datasets without a group column.
    Assumes df is already sorted by time ascending.
    """
    df = df.copy()
    if target_col not in df.columns:
        return df
    s = df[target_col]
    df["y_lag1"]   = s.shift(1)
    df["y_lag7"]   = s.shift(7)
    df["y_roll7"]  = s.shift(1).rolling(7,  min_periods=3).mean()
    df["y_lag30"]  = s.shift(30)
    df["y_roll30"] = s.shift(1).rolling(30, min_periods=10).mean()
    # Also add first-difference (rate of change)
    df["y_diff1"]  = s.diff(1)
    # Require 7-lag minimum (drops first 7 rows)
    req_cols = ["y_lag1", "y_lag7", "y_roll7"]
    before = len(df)
    mask = df[req_cols].notna().all(axis=1)
    df = df[mask].reset_index(drop=True)
    print(
        f"  Global lag features added (y_lag1/7/30, y_roll7/30, y_diff1). "
        f"Dropped {before - len(df)} rows with NaN lags.",
        flush=True,
    )
    return df


# ── Advisor helpers ───────────────────────────────────────────────────

def _capture_advisor_actions(advisor_result, stratified_applied: bool) -> list:
    """Build the advisor_actions list for results.json."""
    actions = []
    for sug in advisor_result.suggestions:
        actions.append({
            "strategy":     sug.strategy,
            "split_column": sug.split_column,
            "confidence":   round(float(sug.confidence), 4),
            "eta2":         round(float(sug.eta_squared), 4),
            "scale_range":  round(float(sug.scale_range), 4),
            "n_groups":     int(sug.n_groups),
        })
    if stratified_applied:
        actions.append({"strategy": "STRATIFIED_TEMPORAL_SPLIT", "applied": True})
    return actions


# ── Main pipeline function ────────────────────────────────────────────

def run_pipeline(config: dict) -> dict:
    """
    Main entrypoint. Accepts a config dict, trains the swarm, writes output files,
    and returns a results dict.
    """
    # Merge defaults
    cfg = {**DEFAULTS, **config}

    run_id     = cfg.get("run_id") or str(uuid.uuid4())
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    progress_path = output_dir / "training_progress.json"
    results_path  = output_dir / "results.json"

    t_start = time.time()

    # Write initial progress
    _write_json(progress_path, {
        "run_id":           run_id,
        "status":           "loading",
        "current_batch":    0,
        "last_mae":         None,
        "last_r2":          None,
        "target_type":      None,
        "convergence_metric": None,
        "elapsed_s":        0.0,
        "batch_history":    [],
    })

    # ── 1. Load data ──────────────────────────────────────────────────
    df_raw = _load_file(cfg["data_path"])
    filename = Path(cfg["data_path"]).name
    n_raw = len(df_raw)

    target_col = cfg.get("target_col")
    date_col   = cfg.get("date_col")
    group_col  = cfg.get("group_col")

    if target_col is None:
        raise ValueError("target_col is required (auto-detect not yet supported via CLI).")

    if target_col not in df_raw.columns:
        raise ValueError(f"target_col '{target_col}' not found in dataframe columns: {list(df_raw.columns)}")

    print(f"  n_rows={n_raw}, target='{target_col}', date='{date_col}', group='{group_col}'",
          flush=True)

    # ── 2. Sort by group + date if available ──────────────────────────
    sort_cols = [c for c in [group_col, date_col] if c and c in df_raw.columns]
    if sort_cols:
        df_raw = df_raw.sort_values(sort_cols).reset_index(drop=True)
        print(f"  Sorted by {sort_cols}.", flush=True)

    # ── 3. Advisor on a sample ────────────────────────────────────────
    advisor_sample_rows = int(cfg["advisor_sample_rows"])
    train_ratio         = float(cfg["train_ratio"])

    print(f"\n  Advisor sampling {min(advisor_sample_rows, n_raw):,} / {n_raw:,} rows...",
          flush=True)
    sample_idx = np.linspace(0, n_raw - 1, min(advisor_sample_rows, n_raw), dtype=int)
    df_sample  = df_raw.iloc[sample_idx].reset_index(drop=True)

    _, _, advisor_result = advise_and_apply(
        df_sample,
        target_col   = target_col,
        auto_confirm = True,
        train_ratio  = train_ratio,
        date_col     = date_col or "date",
    )

    # Apply detected strategy to full dataset
    stratified_applied = False
    print(f"\n  Applying transform to full {n_raw:,} rows...", flush=True)
    if advisor_result.applied and advisor_result.suggestions:
        top_sug = advisor_result.suggestions[0]
        df_advised, denorm_fn, _ = apply_suggestion(df_raw, top_sug, target_col)
        print(f"  {top_sug.strategy} applied on '{top_sug.split_column}'", flush=True)
    else:
        df_advised = df_raw.copy()
        denorm_fn  = None
        print("  No transform applied.", flush=True)

    # Apply stratified temporal split if group + date columns are available
    if group_col and date_col and group_col in df_advised.columns and date_col in df_advised.columns:
        print(f"  Applying stratified temporal split on '{group_col}' / '{date_col}'...",
              flush=True)
        df_advised = _apply_stratified_temporal_split(
            df_advised, group_col, date_col, train_ratio
        )
        stratified_applied = True
        print(f"  Stratified temporal split done ({n_raw:,} rows reordered).", flush=True)

    advisor_actions = _capture_advisor_actions(advisor_result, stratified_applied)

    # ── 4. Feature engineering ─────────────────────────────────────────
    # 4a. Temporal features
    if date_col and date_col in df_advised.columns:
        df_advised = _add_temporal_features(df_advised, date_col)

    # 4b. Encode categoricals (before lag features, after date parse)
    df_advised = _encode_categoricals(df_advised, target_col)

    # 4c. Lag features — added whenever date_col is present (time-series indicator).
    #     - With group_col: grouped lags per entity (e.g., per city, per product)
    #     - Without group_col: global lags on sorted time-series (e.g., daily sensor data)
    #     If the problem spec later determines NOT time-series, lags are dropped below.
    lags_added = False
    if date_col:
        if group_col and group_col in df_advised.columns:
            df_advised = _add_lag_features(df_advised, group_col, target_col)
        else:
            df_advised = _add_global_lag_features(df_advised, target_col)
        lags_added = True

    # 4d. Drop the raw date column (non-numeric, now encoded as temporal features)
    if date_col and date_col in df_advised.columns:
        df_advised = df_advised.drop(columns=[date_col])
        print(f"  Dropped raw date column '{date_col}'.", flush=True)

    # 4e. Drop raw group column (already label-encoded earlier)
    # After encode_categoricals the group_col is integer — keep it as a feature.
    # However if it is still string (e.g. not in object dtype after encoding), drop it.
    if group_col and group_col in df_advised.columns:
        if df_advised[group_col].dtype == object:
            df_advised = df_advised.drop(columns=[group_col])

    # 4f. Drop features with high leakage (Pearson corr, conditional, NaN-pattern)
    # NOTE: Statistical checks can only catch obvious signals. True leakage detection
    # requires business context (what's available BEFORE vs AFTER the target event).
    # Use cfg["drop_columns"] to explicitly exclude post-outcome columns.
    leakage_threshold = cfg.get("leakage_threshold")
    leakage_dropped: list = []
    if leakage_threshold is not None and 0.0 < float(leakage_threshold) <= 1.0:
        thr = float(leakage_threshold)
        tgt_series = df_advised[target_col].fillna(df_advised[target_col].median())
        tgt_binary = tgt_series.nunique() == 2
        tgt_vals = set(tgt_series.unique())
        cols_to_drop = []
        cols_to_warn = []   # suspicious but not auto-dropped

        # Sample for speed on large datasets (leakage detectable on 50K rows)
        sample_size = min(50_000, len(df_advised))
        sample_idx  = np.linspace(0, len(df_advised) - 1, sample_size, dtype=int)
        df_s   = df_advised.iloc[sample_idx]
        tgt_s  = tgt_series.iloc[sample_idx]

        for col in list(df_advised.columns):
            if col == target_col:
                continue
            feat = df_s[col]
            reason = None
            is_numeric = pd.api.types.is_numeric_dtype(feat)

            # Check 1: NaN-pattern leakage — NaN presence correlates with target
            # (catches "Churn Reason" = NaN when Churn=0, filled when Churn=1)
            # Auto-drop: this is almost always post-outcome data
            if reason is None and tgt_binary and feat.isna().any():
                nan_mask = feat.isna()
                nan_rate = float(nan_mask.mean())
                if 0.05 < nan_rate < 0.95:  # skip near-empty or near-full NaN cols
                    tgt_max = tgt_s.max()
                    non_nan_hit = float((tgt_s[~nan_mask] == tgt_max).mean())
                    nan_hit     = float((tgt_s[nan_mask] == tgt_max).mean())
                    separation  = abs(non_nan_hit - nan_hit)
                    if separation >= thr:
                        reason = f"nan_pattern(non_nan_p={non_nan_hit:.2f},nan_p={nan_hit:.2f},sep={separation:.2f})"

            # Check 2: Pearson |corr| > threshold (numeric only)
            if reason is None and is_numeric:
                try:
                    feat_filled = feat.fillna(0)
                    c = abs(float(feat_filled.corr(tgt_s)))
                    if c > thr:
                        reason = f"corr={round(c, 4)}"
                except Exception:
                    pass

            # Check 3: Conditional leakage — any feature value strongly implies target
            # (catches sparse/binary future-outcome columns with low Pearson corr)
            # Only applied to binary/sparse indicator columns (nunique <= 5)
            if reason is None and tgt_binary and is_numeric:
                try:
                    feat_filled = feat.fillna(0)
                    if feat_filled.nunique() <= 5:
                        tgt_max = tgt_s.max()
                        for val in feat_filled.unique():
                            if val == 0:
                                continue
                            mask = feat_filled == val
                            if mask.sum() < 5:
                                continue
                            hit_rate = float((tgt_s[mask] == tgt_max).mean())
                            # P >= 0.95: near-perfect prediction = almost certainly leakage
                            if hit_rate >= 0.95:
                                reason = f"conditional_leak(val={val},n={int(mask.sum())},p={hit_rate:.2f})"
                                break
                            # P >= 0.80: suspicious but could be legitimate
                            elif hit_rate >= 0.80:
                                cols_to_warn.append((col, f"suspicious_conditional(val={val},n={int(mask.sum())},p={hit_rate:.2f})"))
                                break
                except Exception:
                    pass

            if reason:
                cols_to_drop.append((col, reason))

        # Also auto-drop columns explicitly listed in cfg["drop_columns"]
        explicit_drops = cfg.get("drop_columns", [])
        if explicit_drops:
            for col in explicit_drops:
                if col in df_advised.columns and col != target_col:
                    cols_to_drop.append((col, "explicit_drop(user-specified)"))

        if cols_to_drop:
            drop_names = [c for c, _ in cols_to_drop]
            df_advised = df_advised.drop(columns=drop_names)
            leakage_dropped = [{"col": c, "reason": r} for c, r in cols_to_drop]
            print(
                f"  Leakage filter (threshold={thr}): dropped {len(drop_names)} column(s):",
                flush=True,
            )
            for col, reason in cols_to_drop:
                print(f"    ✗ {col}: {reason}", flush=True)
        else:
            print(f"  Leakage filter (threshold={thr}): no leaky columns found.", flush=True)

        if cols_to_warn:
            print(f"  Leakage warnings ({len(cols_to_warn)} columns — review for business context):",
                  flush=True)
            for col, reason in cols_to_warn:
                print(f"    ⚠ {col}: {reason}", flush=True)

    print(f"  After feature engineering: {len(df_advised)} rows x {len(df_advised.columns)} cols",
          flush=True)

    # ── 4g. Restore binary labels if advisor z-scored them ────────────
    # NORMALIZE_BY_GROUP z-scores the target. For classification targets this
    # destroys 0/1 labels. The advisor now blocks this, but guard here too.
    _orig_col = f"{target_col}_original"
    if _orig_col in df_advised.columns:
        # Advisor ran NORMALIZE_BY_GROUP — restore original binary labels
        _n_uniq_orig = df_advised[_orig_col].nunique()
        if _n_uniq_orig <= 5:   # likely categorical/binary
            print(f"  [Guard] Restoring original labels for '{target_col}' "
                  f"(advisor had z-scored it). n_unique={_n_uniq_orig}", flush=True)
            df_advised[target_col] = df_advised[_orig_col]

    # ── 5. Problem detection ───────────────────────────────────────────
    spec = detect_problem(df_advised, target_col=target_col, auto_confirm=True)

    # Apply user-requested override (e.g. force BINARY_CLASS on a numeric target)
    _override = cfg.get("problem_type_override")
    _valid_types = {"REGRESSION", "BINARY_CLASS", "MULTI_CLASS"}
    if _override and str(_override).upper() in _valid_types:
        _override = str(_override).upper()
        if spec.target_type != _override:
            print(f"  [Override] Changing target_type {spec.target_type} → {_override}", flush=True)
            spec.target_type = _override
            # Fix n_classes for classification overrides
            if _override == "BINARY_CLASS" and (not spec.n_classes or spec.n_classes < 2):
                spec.n_classes = 2
            elif _override == "MULTI_CLASS" and (not spec.n_classes or spec.n_classes < 2):
                # Count unique values in target
                spec.n_classes = int(df_advised[target_col].nunique())

    # If problem is NOT time series, remove lag features we added speculatively
    if lags_added and spec.problem_type != "TIME_SERIES":
        lag_cols = [c for c in _LAG_COLS + ["y_diff1"] if c in df_advised.columns]
        if lag_cols:
            df_advised = df_advised.drop(columns=lag_cols)
            print(f"  Removed lag features (problem is {spec.problem_type}).", flush=True)

    # If TIME_SERIES but no lags were added (no date_col specified), add global lags now.
    # The data is assumed to be in time order (sorted at step 2 or by its natural index).
    # Autocorrelation > 0.5 (the threshold for TIME_SERIES detection) means lag features
    # will be highly predictive.
    if spec.problem_type == "TIME_SERIES" and not lags_added:
        print(
            f"  [AutoLag] TIME_SERIES detected (autocorr≥0.6) but no date_col — "
            f"adding global lag features from current row order.",
            flush=True,
        )
        df_advised = _add_global_lag_features(df_advised, target_col)
        lags_added = True

    # ── 6. Train / test split ──────────────────────────────────────────
    feature_df = df_advised.drop(columns=[target_col])
    targets    = df_advised[target_col].values

    # Normalize multiclass labels to 0-indexed so that trainer predictions
    # (argmax → 0..n_classes-1) and evaluator y_true are on the same scale.
    if spec.target_type == "MULTI_CLASS":
        _label_min = int(targets.min())
        if _label_min != 0:
            targets = targets - _label_min
            print(f"  Remapped MULTI_CLASS labels from min={_label_min} to min=0 "
                  f"(range: 0..{int(targets.max())})", flush=True)

    ingest = load_dataframe(feature_df)
    is_temporal = (spec.problem_type == "TIME_SERIES")

    # Auto-adjust train_ratio for small datasets to ensure a statistically
    # reliable test set. Classification needs more test rows (to have enough
    # minority class examples for AUC). Target: at least 150 test rows for
    # classification, 100 for regression.
    _n_total = len(ingest.df)
    _min_test_rows = 150 if spec.target_type in ("BINARY_CLASS", "MULTI_CLASS") else 100
    _effective_train_ratio = train_ratio
    if _n_total * (1 - train_ratio) < _min_test_rows:
        _effective_train_ratio = max(0.70, 1.0 - _min_test_rows / _n_total)
        if _effective_train_ratio < train_ratio:
            print(
                f"  [AutoSplit] Adjusted train_ratio {train_ratio:.2f} → "
                f"{_effective_train_ratio:.2f} to ensure ≥{_min_test_rows} test rows "
                f"(n_total={_n_total})",
                flush=True,
            )

    split  = split_dataset(ingest.df, targets, is_temporal=is_temporal, train_ratio=_effective_train_ratio)

    X_train = split.X_train
    y_train = split.y_train
    X_test  = split.X_test
    y_test  = split.y_test

    # ── 6a. Lag-target features for TIME_SERIES ────────────────────────
    # Create target lag columns using the full ordered series (train + test).
    # Using actual y values for test lags is correct for time-series — in
    # production you know the previous period's actual value when predicting.
    # Lags are prefixed "_tlag_" to avoid collision with existing feature names.
    if spec.problem_type == "TIME_SERIES":
        _lag_periods = _auto_lag_periods(X_train)
        if _lag_periods:
            print(f"  [LagFeatures] Injecting target lags {_lag_periods} for TIME_SERIES",
                  flush=True)
            _y_all  = np.concatenate([y_train, y_test])
            _fill   = float(np.mean(y_train))      # NaN fill = training mean (no leakage)
            for _lag in _lag_periods:
                _col = f"_tlag_{_lag}"
                _arr = np.concatenate([np.full(_lag, _fill), _y_all[:-_lag]])
                X_train[_col] = _arr[:len(y_train)]
                X_test[_col]  = _arr[len(y_train):]
            print(f"  [LagFeatures] Added {len(_lag_periods)} lag cols: "
                  f"{[f'_tlag_{l}' for l in _lag_periods]}", flush=True)

    print(f"\n  Train: {len(X_train)} rows   Test: {len(X_test)} rows", flush=True)

    # ── 6b. Optional SMOTE oversampling (BINARY_CLASS + severe imbalance only) ──
    _use_smote_cfg = cfg.get("use_smote", "auto")
    _pos_rate = float(np.mean(y_train > 0.5)) if len(y_train) > 0 else 0.5
    # Resolve "auto": enable SMOTE only on larger datasets with severe imbalance.
    # For small datasets (< 3000 training rows), SMOTE synthetic samples from
    # interpolating categorical-heavy features are unreliable and tend to hurt
    # final test AUC even when training validation looks good.
    _n_train_for_smote = len(X_train)
    if str(_use_smote_cfg).lower() in ("auto", "none", "null", ""):
        if (spec.target_type == "BINARY_CLASS"
                and _pos_rate < 0.20
                and _n_train_for_smote >= 3000):
            _use_smote = True
            print(
                f"  [AutoSMOTE] Class imbalance detected (pos_rate={_pos_rate:.1%}, "
                f"n_train={_n_train_for_smote}) — SMOTE auto-enabled",
                flush=True,
            )
        else:
            _use_smote = False
            if spec.target_type == "BINARY_CLASS" and _pos_rate < 0.25:
                print(
                    f"  [AutoSMOTE] Imbalance detected (pos_rate={_pos_rate:.1%}) but "
                    f"n_train={_n_train_for_smote} < 3000 — using scale_pos_weight instead",
                    flush=True,
                )
    else:
        _use_smote = bool(_use_smote_cfg)
    if _use_smote and spec.target_type == "BINARY_CLASS" and _pos_rate < 0.4:
        try:
            from imblearn.over_sampling import SMOTE
            _sm = SMOTE(random_state=42, k_neighbors=min(5, int(np.sum(y_train > 0.5)) - 1))
            X_sm, y_sm = _sm.fit_resample(X_train.values, y_train)
            X_train = pd.DataFrame(X_sm, columns=X_train.columns)
            y_train = y_sm
            _new_pos_rate = float(np.mean(y_train > 0.5))
            print(
                f"  [SMOTE] Oversampled training set: {len(X_train)} rows "
                f"(positive rate {_pos_rate*100:.1f}% → {_new_pos_rate*100:.1f}%)",
                flush=True,
            )
        except ImportError:
            print(
                "  [SMOTE] imbalanced-learn not installed — skipping. "
                "Run: pip install imbalanced-learn",
                flush=True,
            )
        except Exception as e:
            print(f"  [SMOTE] Failed ({e}) — continuing without oversampling.", flush=True)
    elif _use_smote and spec.target_type != "BINARY_CLASS":
        print("  [SMOTE] Skipped — only applies to BINARY_CLASS problems.", flush=True)

    # ── 6c. Auto log1p target transform for skewed regression targets ─────
    # For right-skewed non-negative targets (e.g., bike counts, house prices):
    # log1p compresses the scale, reducing the influence of outliers and often
    # dramatically improving R². Agents train on log-scale target; evaluation
    # metrics are also on log-scale (R² is scale-invariant; MAE in log-units).
    _log_target_applied = False
    _y_skew = 0.0  # default — also used in results
    if spec.target_type == "REGRESSION":
        _y_min = float(np.min(y_train))
        _y_skew = float(pd.Series(y_train.astype(float)).skew())
        if _y_skew > 1.5 and _y_min >= 0:
            y_train = np.log1p(y_train)
            y_test  = np.log1p(y_test)
            _log_target_applied = True
            print(
                f"  [AutoTransform] log1p applied to target "
                f"(skew={_y_skew:.2f}, min={_y_min:.4f})",
                flush=True,
            )
        else:
            print(
                f"  [AutoTransform] log1p skipped "
                f"(skew={_y_skew:.2f}, min={_y_min:.4f})",
                flush=True,
            )

    # ── 7. Cluster + build agents ──────────────────────────────────────
    # LLM client (initialized here so "adaptive" strategy can use it for seeding)
    use_llm    = True
    llm_client = None
    api_key    = os.environ.get("OPENAI_API_KEY")
    if api_key:
        try:
            from openai import OpenAI
            llm_client = OpenAI(api_key=api_key)
            print("  LLM enabled (gpt-4o-mini)", flush=True)
        except ImportError:
            use_llm = False
            print("  openai package not installed — LLM disabled", flush=True)
    else:
        use_llm = False
        print("  OPENAI_API_KEY not set — LLM disabled", flush=True)

    print("\n[Setup] Clustering features and building agents...", flush=True)
    feat_profile   = profile_dataset(ingest.df, mi_sample=200)
    _feature_strategy = str(cfg.get("feature_strategy") or "all_features")

    # Build target_info for adaptive strategy LLM seeding
    _target_info_for_cluster = {
        "name":    str(cfg.get("target_col", "target")),
        "type":    getattr(spec, "target_type", "REGRESSION"),
        "problem": getattr(spec, "problem_type", "CROSS_SECTIONAL"),
    }
    # y_train as pd.Series for correlation computation
    _y_series = pd.Series(y_train) if not isinstance(y_train, pd.Series) else y_train

    cluster_result = cluster_features(
        ingest.df, feat_profile,
        corr_threshold    = float(cfg["corr_threshold"]),
        max_active_agents = int(cfg["max_agents"]),
        feature_strategy  = _feature_strategy,
        y                 = _y_series,
        llm_client        = llm_client if _feature_strategy == "adaptive" else None,
        target_info       = _target_info_for_cluster,
    )
    print(f"  Feature strategy: {_feature_strategy}", flush=True)
    print(
        f"  {len(cluster_result.clusters)} clusters — "
        f"{cluster_result.n_active} active, {cluster_result.n_dormant} dormant",
        flush=True,
    )

    agents_list = [
        SwarmAgent(agent_id=f"agent_{i+1}", cluster=c)
        for i, c in enumerate(cluster_result.clusters)
    ]

    models_dir = output_dir / "models"
    evo_path   = str(output_dir / "evolution_memory.json")
    coord_path = str(output_dir / "coordinator_memory.json")

    _graph_mem_path = str(output_dir / "graph_memory.json") if cfg.get("graph_memory") else None
    orchestrator = Orchestrator(
        agents                = agents_list,
        cluster_result        = cluster_result,
        convergence_threshold = 0.10,
        use_llm               = use_llm,
        llm_client            = llm_client,
        # MiroFish-inspired options
        enable_debate         = bool(cfg.get("enable_debate")),
        enable_dual_env       = bool(cfg.get("enable_dual_env")),
        graph_memory_path     = _graph_mem_path,
    )
    # Coordinator thresholds adapt to problem type.
    #
    # REGRESSION: R²-proxy is reliable. Demote agents that are consistently
    #   worse than predicting the mean (R² < 0) — but allow 3 bad windows
    #   instead of 1 to tolerate batch noise.
    #
    # CLASSIFICATION: The MAE-based R²-proxy is UNRELIABLE — a good binary
    #   classifier with AUC=0.75 can have R² near 0 because it outputs
    #   probabilities in [0,1] against hard 0/1 labels. Only demote truly
    #   catastrophic agents (R² < -0.80 for 5 consecutive windows).
    _is_classification = spec.target_type in ("BINARY_CLASS", "MULTI_CLASS")
    # Classification: R²-proxy unreliable (probabilities vs 0/1 labels);
    #   only demote catastrophically bad agents (R² < -0.80 for 5 windows).
    # Regression: demote agents that fail to explain ≥5% of variance for 3 windows.
    _demote_thresh  = -0.80 if _is_classification else  0.05
    _restore_thresh =  0.10 if _is_classification else  0.15
    _demote_window  = 5    if _is_classification else  3
    _restore_window = 3

    coordinator = SwarmCoordinator(
        min_active           = 2,
        demote_r2_threshold  = _demote_thresh,
        restore_r2_threshold = _restore_thresh,
        demote_window        = _demote_window,
        restore_window       = _restore_window,
        benched_weight       = 0.10,
        use_llm              = use_llm,
        llm_client           = llm_client,
        memory_path          = coord_path,
    )

    # ── 8. Batch generator ─────────────────────────────────────────────
    cold_rpg = cfg.get("cold_rows_per_group") or 100
    warm_rpg = cfg.get("warm_rows_per_group") or 30
    cold_batches = int(cfg.get("cold_batches") or 3)

    # Estimate number of groups for window sizing
    n_groups = 1
    if group_col and group_col in df_advised.columns:
        n_groups = max(1, int(df_advised[group_col].nunique()))
    elif group_col and group_col in df_raw.columns:
        n_groups = max(1, int(df_raw[group_col].nunique()))

    if is_temporal:
        cold_window = max(500, cold_rpg * n_groups)
        warm_window = max(500, warm_rpg * n_groups)
        val_window  = max(100, warm_window // 10)
    else:
        cold_window = None
        warm_window = None
        val_window  = None

    print(f"\n[Batch config]", flush=True)
    print(f"  stop_mode     : {cfg['stop_mode']}", flush=True)
    if is_temporal:
        print(f"  cold_window   : {cold_window}", flush=True)
        print(f"  warm_window   : {warm_window}", flush=True)
        print(f"  val_window    : {val_window}", flush=True)
        print(f"  cold_batches  : {cold_batches}", flush=True)

    # ── Batch sizing recommendation (CROSS_SECTIONAL only) ──────────────
    # For cross-sectional datasets, the default batch size is n_train // 10,
    # which fragments feature interactions and systematically underperforms a
    # full-data LGB baseline. Auto-apply full-dataset batches for datasets
    # ≤ 30K rows (fast enough per batch). For larger datasets, recommend but
    # don't auto-apply — warn the user about per-batch time cost.
    # Threshold: at ~30K rows + 6 agents, each batch takes ~30-60s; above
    # that, first batch could take minutes and the user should decide.
    _FULL_BATCH_AUTO_THRESHOLD = 30_000
    _cross_batch_size = cfg.get("cross_batch_size") or None
    if not is_temporal and _cross_batch_size is None:
        _recommended_batch = len(X_train)
        _default_batch     = max(200, len(X_train) // 10)
        _ratio_improvement = _recommended_batch / _default_batch
        _is_large          = len(X_train) > _FULL_BATCH_AUTO_THRESHOLD

        # LLM reasoning if available, else rule-based explanation
        _batch_reason = None
        if llm_client is not None:
            try:
                _bp = (
                    f"Dataset: {len(X_train)} training rows, "
                    f"{X_train.shape[1]} features, "
                    f"problem type: {spec.target_type} (CROSS_SECTIONAL).\n"
                    f"Two batch size options:\n"
                    f"  A) Default slice batches: {_default_batch} rows/batch "
                    f"({_ratio_improvement:.0f}x smaller than training set)\n"
                    f"  B) Full-dataset batches: {_recommended_batch} rows/batch "
                    f"(all training data each pass, warm-started)\n\n"
                    f"In 2 sentences, explain why option B is better for cross-sectional "
                    f"tabular data and what trade-off the user should know."
                )
                _resp = llm_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": _bp}],
                    max_tokens=120,
                    temperature=0.2,
                )
                _batch_reason = _resp.choices[0].message.content.strip()
            except Exception:
                pass

        if _batch_reason is None:
            _batch_reason = (
                f"Cross-sectional rows have no temporal ordering, so slicing into "
                f"{_default_batch}-row batches fragments feature interactions and "
                f"limits each agent to seeing only 1/{_ratio_improvement:.0f} of the "
                f"data per pass — this systematically underperforms a single full-data "
                f"baseline model. Training on all {_recommended_batch} rows each pass "
                f"(warm-started from prior pass) lets every agent learn global patterns "
                f"while still evolving hyperparameters across passes."
            )

        print(f"\n{'='*60}", flush=True)
        print(f"  BATCH SIZE RECOMMENDATION", flush=True)
        print(f"{'='*60}", flush=True)
        print(f"\n  Recommended  : cross_batch_size = {_recommended_batch} "
              f"(full training set per pass)", flush=True)
        print(f"  Default would: {_default_batch} rows/batch "
              f"({_ratio_improvement:.0f}x smaller)", flush=True)
        print(f"\n  Reasoning: {_batch_reason}\n", flush=True)

        if _is_large:
            # Recommend but don't auto-apply — warn about per-batch time cost
            _est_min = int(len(X_train) / 5000 * 0.5)  # rough estimate: 0.5s per 5K rows per agent
            print(f"  ⚠ Large dataset ({len(X_train):,} rows > {_FULL_BATCH_AUTO_THRESHOLD:,} threshold).", flush=True)
            print(f"  Estimated time per batch: ~{_est_min}+ min for {int(cfg.get('max_agents', 6))} agents.", flush=True)
            print(f"  Using default batch size ({_default_batch} rows). To override, set:", flush=True)
            print(f"    cross_batch_size: {_recommended_batch}   (full dataset, slower per batch)", flush=True)
            print(f"    cross_batch_size: {_default_batch * 3}   (3x larger, balanced)", flush=True)
        else:
            print(f"  [auto_confirm=True] Applying full-dataset batches "
                  f"(override via cross_batch_size in your config)", flush=True)
            cfg["cross_batch_size"] = _recommended_batch
            _cross_batch_size       = _recommended_batch

    # cross_batch_size: override the StratifiedBatchGenerator's auto batch size.
    # Set to a large number (e.g. len(X_train)) to train on the full dataset each batch —
    # useful for cross-sectional benchmarks where the LGB baseline uses full-data training.
    _cross_batch_size = cfg.get("cross_batch_size") or None

    batch_gen_factory = make_batch_generator_factory(
        X            = X_train,
        y            = y_train,
        problem_spec = spec,
        batch_size   = _cross_batch_size,
        val_window   = val_window,
        cold_window  = cold_window,
        warm_window  = warm_window,
        cold_batches = cold_batches,
    )

    # ── 9. Progress hook (writes training_progress.json after every batch) ──
    batch_history_log = []

    def _progress_hook(bm):
        batch_history_log.append({
            "batch_num":   bm.batch_num,
            "val_mae":     round(float(bm.val_mae), 6),
            "val_r2":      round(float(bm.val_r2), 6),
            "best_agent":  bm.best_agent,
            "worst_agent": bm.worst_agent,
            "n_active":    bm.n_active,
            "n_benched":   bm.n_benched,
            "lesson":      bm.lesson,
        })
        _tt = spec.target_type or "REGRESSION"
        _is_class = _tt in ("BINARY_CLASS", "MULTI_CLASS")
        _write_json(progress_path, {
            "run_id":             run_id,
            "status":             "training",
            "current_batch":      bm.batch_num,
            "last_mae":           round(float(bm.val_mae), 6),
            "last_r2":            round(float(bm.val_r2), 6),
            "target_type":        _tt,
            "convergence_metric": "AUC" if _is_class else "R²",
            "primary_metric":     "AUC"  if _is_class else "R²",
            "secondary_metric":   "1-F1" if _is_class else "MAE",
            "elapsed_s":          round(time.time() - t_start, 1),
            "batch_history":      list(batch_history_log),
        })

    # ── 10. Batch training ─────────────────────────────────────────────
    _is_classification = spec.target_type in ("BINARY_CLASS", "MULTI_CLASS")
    _conv_metric_cfg   = cfg.get("convergence_metric") or "auto"
    _effective_metric  = (
        _conv_metric_cfg if _conv_metric_cfg in ("auc", "r2")
        else ("auc" if _is_classification else "r2")
    )
    print(f"  Convergence metric : {_effective_metric.upper()} (user={'override' if _conv_metric_cfg in ('auc','r2') else 'auto'})", flush=True)

    trainer = make_trainer(
        orchestrator        = orchestrator,
        coordinator         = coordinator,
        problem_spec        = spec,
        llm_client          = llm_client,
        save_dir            = str(models_dir),
        warmstart_rounds    = int(cfg["warmstart_rounds"]),
        coldstart_rounds    = int(cfg["coldstart_rounds"]),
        checkpoint_interval = 5,
        enable_evolution    = True,
        evolution_path      = evo_path,
        stop_mode           = str(cfg["stop_mode"]),
        time_budget_seconds = cfg.get("time_budget_seconds"),
        max_batches         = cfg.get("max_batches"),
        convergence_window  = int(cfg.get("convergence_window", 5)),
        min_batches         = int(cfg.get("min_batches", 10)),
        min_r2_gain         = float(cfg["min_r2_gain"]),
        min_acceptance_rate = float(cfg["min_acceptance_rate"]),
        progress_hook       = _progress_hook,
        algorithm           = str(cfg.get("algorithm", "lightgbm")),
        mutation_adaptive           = bool(cfg.get("mutation_adaptive", True)),
        mutation_p_hyperparam       = float(cfg.get("mutation_p_hyperparam", 0.55)),
        mutation_p_transform        = float(cfg.get("mutation_p_transform", 0.20)),
        mutation_p_algorithm        = float(cfg.get("mutation_p_algorithm", 0.15)),
        mutation_p_derived_feature  = float(cfg.get("mutation_p_derived_feature", 0.10)),
        mutation_p_feature_set      = float(cfg.get("mutation_p_feature_set", 0.15)),
        categorical_cols            = ingest.categorical_cols,
        # MiroFish-inspired options
        enable_interrogation        = bool(cfg.get("enable_interrogation")),
        interrogation_interval      = int(cfg.get("interrogation_interval", 3)),
        enable_report               = bool(cfg.get("enable_report")),
    )
    train_result = trainer.fit(batch_gen_factory)

    # ── 11. Final evaluation ───────────────────────────────────────────
    print("\n" + "=" * 60, flush=True)
    print("  FINAL EVALUATION — held-out test set", flush=True)
    print("=" * 60, flush=True)
    eval_result = evaluate(orchestrator, X_test, y_test, verbose=True, problem_spec=spec)

    # ── 12. Agent states (only active-cluster agents; dormant clusters are never trained) ──
    agent_states = {
        aid: coordinator._states.get(aid, "ACTIVE")
        for aid, agent in orchestrator.agents.items()
        if agent.cluster.is_active
    }

    # ── 13. Trust narrative ────────────────────────────────────────────
    trust_narrative = ""
    if hasattr(orchestrator, "memory") and orchestrator.memory.trust_narrative:
        trust_narrative = orchestrator.memory.trust_narrative

    # ── 14. Build results dict ─────────────────────────────────────────
    ev = eval_result

    # Serialise batch history
    bh = [
        {
            "batch_num":   b.batch_num,
            "val_mae":     round(float(b.val_mae), 6),
            "val_r2":      round(float(b.val_r2), 6),
            "best_agent":  b.best_agent,
            "worst_agent": b.worst_agent,
            "n_active":    b.n_active,
            "n_benched":   b.n_benched,
            "lesson":      b.lesson,
        }
        for b in train_result.batch_history
    ]

    # Serialise per-agent eval
    per_agent_list = [
        {
            "agent_id":    a.agent_id,
            "cluster_type": a.cluster_type,
            "mae":         a.mae,
            "rmse":        a.rmse,
            "r2":          a.r2,
            "mape":        a.mape,
            "color":       a.color,
        }
        for a in ev.per_agent
    ]

    # Class balance for problem spec
    class_balance = round(float(spec.class_balance), 4) if spec.class_balance is not None else None

    results = {
        "run_id": run_id,
        "status": "complete",
        "input": {
            "filename":   filename,
            "n_rows":     n_raw,
            "target_col": target_col,
            "date_col":   date_col,
            "group_col":  group_col,
        },
        "problem_spec": {
            "problem_type":         spec.problem_type,
            "target_type":          spec.target_type,
            "batch_strategy":       spec.batch_strategy,
            "n_classes":            spec.n_classes,
            "class_balance":        class_balance,
            "temporal_col":         spec.temporal_col,
            "group_col":            spec.group_col,
            "problem_type_override": cfg.get("problem_type_override"),
        },
        "advisor_actions":  advisor_actions,
        "leakage_dropped":  leakage_dropped,
        "auto_transforms": {
            "log_target_applied":    _log_target_applied,
            "target_skew_detected":  round(_y_skew, 3),
            "smote_applied":         _use_smote and spec.target_type == "BINARY_CLASS",
            "feature_strategy_used": _feature_strategy,
            "lag_features_added":    lags_added,
        },
        "config": {k: v for k, v in cfg.items() if k != "run_id"},
        "training": {
            "n_batches":      train_result.n_batches,
            "final_val_mae":  round(float(train_result.final_val_mae), 6),
            "final_val_r2":   round(float(train_result.final_val_r2), 6),
            "batch_history":  bh,
        },
        "eval": {
            "target_type":             ev.target_type,
            "n_test":                  ev.n_test,
            "mae":                     ev.mae,
            "rmse":                    ev.rmse,
            "r2":                      ev.r2,
            "mape":                    getattr(ev, "mape", None),
            "auc":                     ev.auc,
            "f1":                      ev.f1,
            "accuracy":                ev.accuracy,
            "precision":               ev.precision,
            "recall":                  ev.recall,
            "confusion_matrix":        ev.confusion_matrix,
            "roc_curve":               ev.roc_curve,
            "precision_recall_curve":  ev.precision_recall_curve,
            "positive_class_rate":          ev.positive_class_rate,
            "pr_auc_baseline":              ev.pr_auc_baseline,
            "pr_auc_lift":                  ev.pr_auc_lift,
            "is_imbalanced":                ev.is_imbalanced,
            "imbalance_ratio":              ev.imbalance_ratio,
            "optimal_threshold_f1":         ev.optimal_threshold_f1,
            "optimal_f1_score":             ev.optimal_f1_score,
            "optimal_threshold_youden":     ev.optimal_threshold_youden,
            "optimal_threshold_base_rate":  ev.optimal_threshold_base_rate,
            "f1_zero_at_half":              ev.f1_zero_at_half,
            "f1_zero_recovery_threshold":   ev.f1_zero_recovery_threshold,
            "threshold_metrics":            ev.threshold_metrics,
            "coverage_10pct":          ev.coverage_10pct,
            "coverage_20pct":          ev.coverage_20pct,
            "error_percentiles":       ev.error_percentiles,
            "actuals":                 [round(float(v), 6) for v in ev.actuals],
            "predictions":             [round(float(v), 6) for v in ev.predictions],
            "errors":                  [round(float(v), 6) for v in ev.errors],
            "per_agent":               per_agent_list,
            "grade":                   ev.grade,
            "null_mae":                ev.null_mae,
            "improvement_vs_null":     ev.improvement_vs_null,
        },
        "agent_states":     agent_states,
        "trust_narrative":  trust_narrative,
    }

    # ── 15. Write outputs ──────────────────────────────────────────────
    _write_json(results_path, results)
    print(f"\n  Results written to {results_path}", flush=True)

    # ── 15b. MiroFish: Generate narrative training report ─────────────
    if cfg.get("enable_report"):
        try:
            from pipeline.report_agent import ReportAgent
            graph = getattr(orchestrator, "graph_memory", None)
            report_agent = ReportAgent(
                run_dir=str(output_dir),
                graph=graph,
                llm_client=llm_client,
            )
            report = report_agent.generate()
            print(f"  [Report] Generated: {report.title}", flush=True)
        except Exception as e:
            print(f"  [Report] Generation failed: {e}", flush=True)

    # Final progress update
    _tt = spec.target_type or "REGRESSION"
    _is_class = _tt in ("BINARY_CLASS", "MULTI_CLASS")
    _write_json(progress_path, {
        "run_id":             run_id,
        "status":             "complete",
        "current_batch":      train_result.n_batches,
        "last_mae":           round(float(train_result.final_val_mae), 6),
        "last_r2":            round(float(train_result.final_val_r2), 6),
        "target_type":        _tt,
        "convergence_metric": "AUC" if _is_class else "R²",
        "primary_metric":     "AUC"  if _is_class else "R²",
        "secondary_metric":   "1-F1" if _is_class else "MAE",
        "elapsed_s":          round(time.time() - t_start, 1),
        "batch_history":      bh,
    })
    print(f"  Progress written to {progress_path}", flush=True)

    return results


# ── CLI ───────────────────────────────────────────────────────────────

def _build_config_from_args(args) -> dict:
    """Construct a config dict from parsed CLI args."""
    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        return cfg

    # Quick-launch mode: --data + --target (+ optional overrides)
    cfg = dict(DEFAULTS)
    cfg["data_path"]  = args.data
    cfg["target_col"] = args.target
    if args.date_col:
        cfg["date_col"] = args.date_col
    if args.group_col:
        cfg["group_col"] = args.group_col
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.stop_mode:
        cfg["stop_mode"] = args.stop_mode
    if args.max_batches is not None:
        cfg["max_batches"] = args.max_batches
    if args.time_budget is not None:
        cfg["time_budget_seconds"] = args.time_budget
    if args.run_id:
        cfg["run_id"] = args.run_id
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SwarmPred generic batch pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Config-file mode
    parser.add_argument("--config", help="Path to a JSON config file (all keys from config dict).")
    # Quick-launch mode
    parser.add_argument("--data",       help="Path to input file (CSV / JSON / Parquet).")
    parser.add_argument("--target",     help="Target column name.")
    parser.add_argument("--date_col",   help="Date/time column name.")
    parser.add_argument("--group_col",  help="Group/entity column name.")
    parser.add_argument("--output_dir", help="Output directory for results.", default="./runs")
    parser.add_argument("--stop_mode",  help="convergence | time_budget | manual",
                        default="convergence")
    parser.add_argument("--max_batches", type=int, default=None,
                        help="Max batches (stop_mode=manual).")
    parser.add_argument("--time_budget", type=float, default=None,
                        help="Time budget in seconds (stop_mode=time_budget).")
    parser.add_argument("--run_id",     help="Explicit run UUID (auto-generated if omitted).")

    args = parser.parse_args()

    if not args.config and not args.data:
        parser.error("Provide either --config <path> or --data <path> --target <col>.")
    if args.data and not args.target:
        parser.error("--target is required when using --data.")

    cfg = _build_config_from_args(args)
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
