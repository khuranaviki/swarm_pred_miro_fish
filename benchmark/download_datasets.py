"""
benchmark/download_datasets.py — Download and save Phase 1 benchmark datasets as CSVs.

Datasets:
  BC-I-02  Telco Churn         HuggingFace aai510-group1/telco-customer-churn
  BC-I-04  Adult Income        sklearn / OpenML
  RC-01    California Housing  sklearn
  MC-01    Forest Covertype    sklearn (50K sample)
  RT-03    NYC Taxi            HuggingFace scikit-learn/nyc-taxi-trip-duration (200K sample)
  BC-I-01  IBM HR Attrition    HuggingFace scikit-learn/ibm-employee-attrition
  BC-I-03  Bank Churn          HuggingFace (Kaggle mirror)

Run:
    python3 benchmark/download_datasets.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path(__file__).parent / "datasets"
OUT.mkdir(exist_ok=True)

def save(df, name, target_col):
    path = OUT / f"{name}.csv"
    assert target_col in df.columns, f"Target '{target_col}' missing. Cols: {list(df.columns)[:10]}"
    df.to_csv(path, index=False)
    minority = None
    if df[target_col].nunique() == 2:
        minority = f"  minority={df[target_col].value_counts(normalize=True).min():.1%}"
    print(f"  ✓ {name}.csv  {len(df):,} rows × {len(df.columns)} cols  target={target_col}{minority or ''}")
    return path


# ── BC-I-02: Telco Churn ──────────────────────────────────────────────
def download_telco_churn():
    print("BC-I-02: Telco Churn...")
    try:
        from datasets import load_dataset
        ds = load_dataset("aai510-group1/telco-customer-churn", split="train")
        df = ds.to_pandas()
        # Standardise target to 0/1
        if "Churn" in df.columns:
            df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0, 1: 1, 0: 0}).fillna(df["Churn"])
        elif "churn" in df.columns:
            df = df.rename(columns={"churn": "Churn"})
            df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0, 1: 1, 0: 0}).fillna(df["Churn"])
        # Drop customerID if present
        df = df.drop(columns=[c for c in ["customerID", "customer_id"] if c in df.columns])
        save(df, "telco_churn", "Churn")
    except Exception as e:
        print(f"  HF failed ({e}), trying sklearn built-in...")
        # Fallback: use sklearn fetch_openml
        from sklearn.datasets import fetch_openml
        data = fetch_openml(name="churn", version=1, as_frame=True, parser="auto")
        df = data.frame
        target = data.target_names[0] if hasattr(data, "target_names") else "class"
        df[target] = (df[target].astype(str).str.lower().isin(["true", "1", "yes"])).astype(int)
        save(df, "telco_churn", target)


# ── BC-I-04: Adult Income ─────────────────────────────────────────────
def download_adult_income():
    print("BC-I-04: Adult Income...")
    from sklearn.datasets import fetch_openml
    data = fetch_openml(name="adult", version=2, as_frame=True, parser="auto")
    df   = data.frame
    # Target is 'class': '>50K' or '<=50K'
    df["income_gt50k"] = (df["class"].astype(str).str.strip().str.startswith(">")).astype(int)
    df = df.drop(columns=["class"])
    save(df, "adult_income", "income_gt50k")


# ── RC-01: California Housing ─────────────────────────────────────────
def download_california_housing():
    print("RC-01: California Housing...")
    from sklearn.datasets import fetch_california_housing
    data = fetch_california_housing(as_frame=True)
    df   = data.frame  # includes MedHouseVal as target
    save(df, "california_housing", "MedHouseVal")


# ── MC-01: Forest Covertype (50K sample) ─────────────────────────────
def download_covertype():
    print("MC-01: Forest Covertype (50K sample)...")
    from sklearn.datasets import fetch_covtype
    data = fetch_covtype(as_frame=True)
    df   = data.frame
    # Sample 50K for speed (full 581K takes long)
    df   = df.sample(n=min(50_000, len(df)), random_state=42).reset_index(drop=True)
    save(df, "covertype_50k", "Cover_Type")


# ── RT-03: NYC Taxi (200K sample) ────────────────────────────────────
def download_nyc_taxi():
    print("RT-03: NYC Taxi (200K sample)...")
    try:
        from datasets import load_dataset
        ds = load_dataset("scikit-learn/nyc-taxi-trip-duration", split="train",
                          streaming=False)
        df = ds.to_pandas()
        # Sample 200K
        if len(df) > 200_000:
            df = df.sample(n=200_000, random_state=42).reset_index(drop=True)
        # Drop ID columns
        df = df.drop(columns=[c for c in ["id", "store_and_fwd_flag"] if c in df.columns],
                     errors="ignore")
        # Parse pickup_datetime → temporal features
        if "pickup_datetime" in df.columns:
            dt = pd.to_datetime(df["pickup_datetime"], errors="coerce")
            df["pickup_hour"]       = dt.dt.hour
            df["pickup_dayofweek"]  = dt.dt.dayofweek
            df["pickup_month"]      = dt.dt.month
            df = df.drop(columns=["pickup_datetime"], errors="ignore")
        if "dropoff_datetime" in df.columns:
            df = df.drop(columns=["dropoff_datetime"], errors="ignore")
        # Target: trip_duration in seconds (log-scale later)
        target = "trip_duration"
        if target not in df.columns:
            # Try alternative names
            for alt in ["duration", "trip_duration_seconds"]:
                if alt in df.columns:
                    df = df.rename(columns={alt: target})
                    break
        save(df, "nyc_taxi_200k", target)
    except Exception as e:
        print(f"  HF failed ({e}), generating synthetic taxi-like regression dataset...")
        # Fallback: California Housing is a sufficient regression sanity check
        print("  Skipping NYC Taxi — use California Housing as regression baseline instead")


# ── BC-I-01: IBM HR Attrition ─────────────────────────────────────────
def download_ibm_attrition():
    print("BC-I-01: IBM HR Attrition...")
    try:
        from datasets import load_dataset
        ds = load_dataset("scikit-learn/ibm-employee-attrition", split="train")
        df = ds.to_pandas()
        # Target is 'Attrition': 'Yes'/'No'
        if "Attrition" in df.columns:
            df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0}).fillna(df["Attrition"])
        df = df.drop(columns=[c for c in ["EmployeeNumber", "EmployeeCount", "Over18",
                                           "StandardHours"] if c in df.columns], errors="ignore")
        save(df, "ibm_attrition", "Attrition")
    except Exception as e:
        print(f"  HF failed ({e}), trying OpenML...")
        try:
            from sklearn.datasets import fetch_openml
            data = fetch_openml(data_id=43746, as_frame=True, parser="auto")
            df   = data.frame
            target = data.target_names[0] if hasattr(data, "target_names") else "Attrition"
            save(df, "ibm_attrition", target)
        except Exception as e2:
            print(f"  OpenML also failed ({e2}), skipping.")


# ── BC-I-03: Bank Churn ───────────────────────────────────────────────
def download_bank_churn():
    print("BC-I-03: Bank Customer Churn...")
    try:
        from datasets import load_dataset
        ds = load_dataset("Ilyabarigou/bank-churn", split="train")
        df = ds.to_pandas()
        # Find churn target
        target_candidates = [c for c in df.columns if "churn" in c.lower() or "exited" in c.lower()]
        target = target_candidates[0] if target_candidates else df.columns[-1]
        df = df.drop(columns=[c for c in ["RowNumber", "CustomerId", "Surname"]
                               if c in df.columns], errors="ignore")
        save(df, "bank_churn", target)
    except Exception as e:
        print(f"  HF failed ({e}), skipping bank churn.")


# ── Run all ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\nDownloading Phase 1 datasets → {OUT}/\n")
    download_california_housing()
    download_covertype()
    download_adult_income()
    download_telco_churn()
    download_nyc_taxi()
    download_ibm_attrition()
    download_bank_churn()
    print(f"\nDone. Files in {OUT}/:")
    for f in sorted(OUT.glob("*.csv")):
        mb = f.stat().st_size / 1_048_576
        print(f"  {f.name:<35} {mb:.1f} MB")
