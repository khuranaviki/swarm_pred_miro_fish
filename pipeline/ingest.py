"""
pipeline/ingest.py
Loads and validates dataset from CSV, JSON, or Parquet.
Returns a clean DataFrame + column summary.

Generic encoding: object/category columns are label-encoded to integers
(rather than dropped) so any tabular dataset can be used as-is.
"""

import re
import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class IngestResult:
    df: pd.DataFrame
    n_rows: int
    n_cols: int
    col_types: dict        # col -> 'numeric' | 'categorical' | 'datetime'
    missing_pct: dict      # col -> % missing
    warnings: list[str] = field(default_factory=list)
    encoding_maps: dict = field(default_factory=dict)  # col -> {original_val: int}
    categorical_cols: List[str] = field(default_factory=list)  # cols needing LGB native categorical


def load_dataset(path, target_col: Optional[str] = None) -> IngestResult:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".json":
        df = pd.read_json(path)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported format: {suffix}. Use .csv, .json, or .parquet")

    return _validate(df, target_col=target_col)


def load_dataframe(df: pd.DataFrame, target_col: Optional[str] = None) -> IngestResult:
    return _validate(df.copy(), target_col=target_col)


def _detect_onehot_groups(df: pd.DataFrame, target_col: Optional[str] = None) -> dict:
    """
    Detect groups of binary columns that together form a one-hot encoding.
    Returns {group_name: [col1, col2, ...]} sorted by trailing number.

    Detection criteria:
      - Column values are exclusively 0 and 1
      - Column names share a common prefix + trailing integer (e.g. Soil_Type1..40)
      - ≥ 3 columns in the group
      - ≥ 90% of rows have exactly one 1 across the group
    """
    skip = {target_col} if target_col else set()
    binary_cols = [
        c for c in df.columns
        if c not in skip and set(df[c].dropna().unique()).issubset({0, 1, 0.0, 1.0})
    ]
    if not binary_cols:
        return {}

    # Group by prefix + trailing digits
    groups: dict = {}
    _pat = re.compile(r'^(.+?)(\d+)$')
    for col in binary_cols:
        m = _pat.match(col)
        if m:
            groups.setdefault(m.group(1), []).append(col)

    result = {}
    for prefix, cols in groups.items():
        if len(cols) < 3:
            continue
        cols_sorted = sorted(cols, key=lambda c: int(re.search(r'\d+$', c).group()))
        arr = df[cols_sorted].values
        if (arr.sum(axis=1) == 1).mean() >= 0.90:
            result[prefix] = cols_sorted
    return result


def _validate(df: pd.DataFrame, target_col: Optional[str] = None) -> IngestResult:
    warnings = []
    encoding_maps: dict = {}
    categorical_cols: List[str] = []

    # Drop fully empty rows
    before = len(df)
    df = df.dropna(how="all")
    if len(df) < before:
        warnings.append(f"Dropped {before - len(df)} fully empty rows")

    # Coerce numerics where possible (object cols that look numeric)
    for col in df.columns:
        if df[col].dtype == object:
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass

    # ── One-hot collapse: detect binary one-hot groups and collapse to one int ──
    # Must run before categorical encoding so the 40 binary cols are replaced
    # by one integer before they influence clustering or feature counts.
    ohe_groups = _detect_onehot_groups(df, target_col=target_col)
    for prefix, cols in ohe_groups.items():
        col_name = prefix.rstrip("_").rstrip(" ")  # e.g. "Soil_Type" not "Soil_Type_"
        arr = df[cols].values
        df[col_name] = (np.argmax(arr, axis=1) + 1).astype(float)
        df.drop(columns=cols, inplace=True)
        encoding_maps[col_name] = {f"group_{i+1}": i + 1 for i in range(len(cols))}
        categorical_cols.append(col_name)
        warnings.append(
            f"[OneHotCollapse] '{col_name}': collapsed {len(cols)} binary cols → "
            f"single int (1..{len(cols)})"
        )

    # Encode remaining object/category columns as integers (not the target)
    col_types = {}
    for col in df.columns:
        if df[col].dtype.name in ("object", "category"):
            if col == target_col:
                col_types[col] = "categorical"
                continue
            codes, uniques = pd.factorize(df[col])
            encoding_maps[col] = {str(v): int(i) for i, v in enumerate(uniques)}
            df[col] = codes.astype(float)
            col_types[col] = "categorical"
            categorical_cols.append(col)
            warnings.append(
                f"Encoded categorical column '{col}' → int ({len(uniques)} unique values)"
            )
        elif np.issubdtype(df[col].dtype, np.datetime64):
            col_types[col] = "datetime"
        else:
            col_types[col] = "numeric"

    # Keep only numeric columns now (after encoding; datetime dropped)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    dropped = [c for c in df.columns if c not in numeric_cols]
    if dropped:
        warnings.append(f"Dropped non-numeric columns: {dropped}")
    df = df[numeric_cols]
    col_types = {c: v for c, v in col_types.items() if c in numeric_cols}
    categorical_cols = [c for c in categorical_cols if c in numeric_cols]

    if len(df) < 20:
        raise ValueError(f"Dataset too small: {len(df)} rows (need at least 20)")
    if len(df.columns) < 2:
        raise ValueError("Need at least 2 columns (1 feature + 1 target)")

    # Fill missing values with column median
    missing_pct = {}
    for col in df.columns:
        pct = df[col].isna().mean()
        missing_pct[col] = round(float(pct * 100), 2)
        if pct > 0:
            df[col] = df[col].fillna(df[col].median())
            if pct > 0.3:
                warnings.append(
                    f"Column '{col}' has {pct:.0%} missing — filled with median"
                )

    # Fill col_types for any numeric cols not yet classified
    for col in df.columns:
        if col not in col_types:
            col_types[col] = "numeric"

    return IngestResult(
        df=df.reset_index(drop=True),
        n_rows=len(df),
        n_cols=len(df.columns),
        col_types=col_types,
        missing_pct=missing_pct,
        warnings=warnings,
        encoding_maps=encoding_maps,
        categorical_cols=categorical_cols,
    )
