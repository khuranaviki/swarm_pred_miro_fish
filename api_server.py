"""
api_server.py — SwarmPred FastAPI server.

Multi-run aware, file-upload capable REST API that drives run_generic_batched.py
as a background subprocess and exposes live status, results, and model export.

Endpoints:
    GET  /health                  — health check
    GET  /runs                    — list all run summaries
    POST /upload                  — upload a data file, get preview
    POST /run                     — start a training run (subprocess)
    GET  /status/{run_id}         — live training status from training_progress.json
    GET  /results/{run_id}        — full results.json
    GET  /evolution/{run_id}      — evolution_memory.json
    GET  /coordinator/{run_id}    — coordinator_memory.json
    GET  /orchestrator/{run_id}   — orchestrator_memory.json
    DELETE /runs/{run_id}         — delete run artifacts and kill subprocess
    GET  /export/{run_id}         — ZIP download of model export

Usage:
    uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
"""

import io
import json
import os
import shutil
import subprocess
import sys
import uuid
import zipfile
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

# ── Paths ─────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
UPLOADS_DIR = BASE_DIR / "uploads"
RUNS_DIR    = BASE_DIR / "runs"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)


# ── Run registry ──────────────────────────────────────────────────────

@dataclass
class RunInfo:
    run_id:       str
    status:       str          # "pending" | "training" | "complete" | "failed"
    filename:     str
    target_col:   str
    problem_type: Optional[str]
    started_at:   str          # ISO timestamp
    process:      Optional[subprocess.Popen] = field(default=None, repr=False)


runs: Dict[str, RunInfo] = {}


def _run_info_dict(ri: RunInfo) -> dict:
    """Serialisable summary for /runs listing."""
    return {
        "run_id":       ri.run_id,
        "status":       ri.status,
        "filename":     ri.filename,
        "target_col":   ri.target_col,
        "problem_type": ri.problem_type,
        "started_at":   ri.started_at,
    }


def _sanitize_floats(obj):
    """Recursively replace NaN/inf floats with None so JSON serialization never fails."""
    import math
    if isinstance(obj, dict):
        return {k: _sanitize_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_floats(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _refresh_run_status(ri: RunInfo) -> None:
    """
    Update RunInfo.status by checking the subprocess returncode and
    the training_progress.json written by run_generic_batched.
    """
    if ri.status in ("complete", "failed"):
        return

    run_dir = RUNS_DIR / ri.run_id

    # Check if subprocess exited
    if ri.process is not None:
        rc = ri.process.poll()
        if rc is not None:
            ri.status = "complete" if rc == 0 else "failed"
            # Try to get problem_type from results.json
            results_path = run_dir / "results.json"
            if results_path.exists():
                try:
                    data = json.loads(results_path.read_text())
                    ri.problem_type = (
                        data.get("problem_spec", {}).get("problem_type")
                    )
                except Exception:
                    pass
            return

    # No live process — check progress file
    progress_path = run_dir / "training_progress.json"
    if progress_path.exists():
        try:
            data = json.loads(progress_path.read_text())
            if data.get("status") == "complete":
                ri.status = "complete"
            elif data.get("status") in ("training", "loading"):
                ri.status = data["status"]
        except Exception:
            pass


# ── Startup: scan existing runs ────────────────────────────────────────

def _load_existing_runs() -> None:
    """On startup, scan ./runs/ and populate the in-memory registry."""
    if not RUNS_DIR.exists():
        return
    for run_dir in RUNS_DIR.iterdir():
        if not run_dir.is_dir():
            continue
        run_id = run_dir.name
        results_path  = run_dir / "results.json"
        progress_path = run_dir / "training_progress.json"
        config_path   = run_dir / "config.json"

        filename     = "unknown"
        target_col   = "unknown"
        problem_type = None
        status       = "unknown"
        started_at   = datetime.now(timezone.utc).isoformat()

        if config_path.exists():
            try:
                cfg = json.loads(config_path.read_text())
                filename     = Path(cfg.get("data_path", "unknown")).name
                target_col   = cfg.get("target_col", "unknown") or "unknown"
                started_at   = cfg.get("_started_at", started_at)
            except Exception:
                pass

        if results_path.exists():
            try:
                data = json.loads(results_path.read_text())
                status       = data.get("status", "complete")
                problem_type = data.get("problem_spec", {}).get("problem_type")
                filename     = data.get("input", {}).get("filename", filename)
                target_col   = data.get("input", {}).get("target_col", target_col) or target_col
            except Exception:
                pass
        elif progress_path.exists():
            try:
                data   = json.loads(progress_path.read_text())
                status = data.get("status", "pending")
            except Exception:
                pass
        else:
            status = "pending"

        if run_id not in runs:
            runs[run_id] = RunInfo(
                run_id       = run_id,
                status       = status,
                filename     = filename,
                target_col   = target_col,
                problem_type = problem_type,
                started_at   = started_at,
                process      = None,
            )


# ── FastAPI app ───────────────────────────────────────────────────────

app = FastAPI(title="SwarmPred API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


@app.on_event("startup")
def startup_event():
    _load_existing_runs()


# ── Pydantic models ───────────────────────────────────────────────────

from pydantic import field_validator

class RunConfig(BaseModel):
    file_id:              str
    target_col:           str
    date_col:             Optional[str]   = None
    group_col:            Optional[str]   = None
    stop_mode:            str             = "convergence"
    min_r2_gain:          float           = 0.05
    min_acceptance_rate:  float           = 0.05
    cold_rows_per_group:  Optional[int]   = None
    warm_rows_per_group:  Optional[int]   = None
    cold_batches:         int             = 3
    max_batches:          Optional[int]   = None
    convergence_window:   int             = 5
    min_batches:          int             = 10
    time_budget_seconds:  Optional[float] = None
    max_agents:           int             = 6
    corr_threshold:       float           = 0.50
    train_ratio:          float           = 0.95
    leakage_threshold:    Optional[float] = None   # drop features with |corr(feat,target)| > this
    problem_type_override: Optional[str] = None   # override auto-detected type: REGRESSION | BINARY_CLASS | MULTI_CLASS
    feature_strategy:     str             = "all_features"   # cluster | all_features | adaptive | auto
    algorithm:            str             = "lightgbm"  # lightgbm | xgboost | random_forest | extra_trees | auto
    use_smote:            str             = "auto"      # auto | true | false (auto = enable when pos_rate < 25%)

    @field_validator("use_smote", mode="before")
    @classmethod
    def _coerce_use_smote(cls, v):
        if isinstance(v, bool):
            return "true" if v else "false"
        return v
    convergence_metric:   Optional[str]   = None        # None=auto | "auc" | "r2"
    user_context:         Optional[str]   = None        # plain English description from user
    mutation_adaptive:          bool  = True
    mutation_p_hyperparam:      float = 0.40
    mutation_p_transform:       float = 0.20
    mutation_p_algorithm:       float = 0.15
    mutation_p_derived_feature: float = 0.10
    mutation_p_feature_set:     float = 0.15
    cross_batch_size:           Optional[int]  = None      # full-dataset batches for CROSS_SECTIONAL; None = auto


# ── Upload helpers ────────────────────────────────────────────────────

def _detect_col_type(series: pd.Series) -> str:
    """Return 'numeric', 'categorical', or 'binary' for a column."""
    n_unique = series.nunique()
    if pd.api.types.is_numeric_dtype(series):
        if n_unique <= 2:
            return "binary"
        return "numeric"
    if n_unique <= 20:
        return "categorical"
    return "categorical"


def _suggest_target(df: pd.DataFrame) -> Optional[str]:
    """
    Heuristically pick the best target column:
      1. Any column named 'target', 'label', 'y', 'attrition', 'churn', 'price', 'sales'.
      2. Binary numeric column with fewest unique values.
      3. Last column.
    """
    priority = {"target", "label", "y", "attrition", "churn", "price", "sales",
                "revenue", "demand", "output", "result"}
    for col in df.columns:
        if col.lower() in priority:
            return col
    # Binary numeric
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() == 2:
            return col
    return df.columns[-1] if len(df.columns) > 0 else None


# ── Endpoints ─────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"ok": True}


@app.get("/runs")
def list_runs():
    for ri in runs.values():
        _refresh_run_status(ri)
    return [_run_info_dict(ri) for ri in runs.values()]


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Accept a CSV, JSON, or Parquet file.
    Save to ./uploads/{file_id}/data.{ext}
    Return preview metadata.
    """
    original_name = file.filename or "upload"
    ext = Path(original_name).suffix.lower()
    if ext not in (".csv", ".json", ".parquet"):
        ext = ".csv"   # default assumption

    file_id    = str(uuid.uuid4())
    upload_dir = UPLOADS_DIR / file_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest_path  = upload_dir / f"data{ext}"

    content = await file.read()
    dest_path.write_bytes(content)

    # Parse for preview
    try:
        if ext == ".parquet":
            df = pd.read_parquet(dest_path)
        elif ext == ".json":
            df = pd.read_json(dest_path)
        else:
            df = pd.read_csv(dest_path)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse file: {exc}")

    col_types      = {col: _detect_col_type(df[col]) for col in df.columns}
    suggested_tgt  = _suggest_target(df)
    sample_rows    = df.head(5).fillna("").astype(str).to_dict(orient="records")

    return {
        "file_id":          file_id,
        "filename":         original_name,
        "n_rows":           len(df),
        "n_cols":           len(df.columns),
        "columns":          list(df.columns),
        "col_types":        col_types,
        "suggested_target": suggested_tgt,
        "sample_rows":      sample_rows,
    }


class HFUploadRequest(BaseModel):
    dataset_id: str          # e.g. "scikit-learn/iris" or "dair-ai/emotion"
    split:      str  = "train"
    config:     Optional[str] = None   # HF dataset config name (None = default)
    max_rows:   Optional[int] = None   # cap rows for very large datasets


@app.post("/upload_hf")
def upload_hf(req: HFUploadRequest):
    """
    Load a Hugging Face dataset by ID, save as parquet to uploads dir,
    return same preview structure as /upload.
    Requires: pip install datasets
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise HTTPException(
            status_code=501,
            detail="datasets library not installed — run: pip install datasets"
        )

    try:
        ds = load_dataset(
            req.dataset_id,
            name=req.config,
            split=req.split,
            trust_remote_code=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not load HF dataset: {exc}")

    try:
        df = ds.to_pandas()
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not convert to DataFrame: {exc}")

    if req.max_rows and len(df) > req.max_rows:
        df = df.sample(n=req.max_rows, random_state=42).reset_index(drop=True)

    # Save as parquet
    file_id    = str(uuid.uuid4())
    upload_dir = UPLOADS_DIR / file_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest_path  = upload_dir / "data.parquet"
    df.to_parquet(dest_path, index=False)

    col_types     = {col: _detect_col_type(df[col]) for col in df.columns}
    suggested_tgt = _suggest_target(df)
    sample_rows   = df.head(5).fillna("").astype(str).to_dict(orient="records")
    filename      = f"{req.dataset_id.replace('/', '__')}__{req.split}.parquet"

    return {
        "file_id":          file_id,
        "filename":         filename,
        "n_rows":           len(df),
        "n_cols":           len(df.columns),
        "columns":          list(df.columns),
        "col_types":        col_types,
        "suggested_target": suggested_tgt,
        "sample_rows":      sample_rows,
        "source":           "huggingface",
        "dataset_id":       req.dataset_id,
        "split":            req.split,
    }


@app.get("/detect/{file_id}")
def detect_problem_type(file_id: str, target_col: str):
    """
    Run problem_detector on a sample of the uploaded file and return the
    detected problem spec so the frontend can show it for confirmation.
    """
    upload_dir = UPLOADS_DIR / file_id
    if not upload_dir.exists():
        raise HTTPException(status_code=404, detail=f"file_id '{file_id}' not found.")

    data_files = list(upload_dir.glob("data.*"))
    if not data_files:
        raise HTTPException(status_code=404, detail="No data file found.")

    ext = data_files[0].suffix.lower()
    try:
        if ext == ".parquet":
            df = pd.read_parquet(data_files[0])
        elif ext == ".json":
            df = pd.read_json(data_files[0])
        else:
            df = pd.read_csv(data_files[0])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse file: {exc}")

    if target_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"target_col '{target_col}' not in file.")

    # Encode categoricals and sample for speed
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype) == "category":
            df[col] = pd.factorize(df[col])[0].astype(float)
    df = df.fillna(0)

    sample = df.head(min(10_000, len(df)))

    try:
        import sys as _sys
        _sys.path.insert(0, str(BASE_DIR))
        from pipeline.problem_detector import detect_problem
        spec = detect_problem(sample, target_col=target_col, auto_confirm=True)
        return {
            "file_id":       file_id,
            "target_col":    target_col,
            "problem_type":  spec.problem_type,
            "target_type":   spec.target_type,
            "n_classes":     spec.n_classes,
            "class_balance": round(float(spec.class_balance), 4) if spec.class_balance is not None else None,
            "temporal_col":  spec.temporal_col,
            "group_col":     spec.group_col,
            "batch_strategy": spec.batch_strategy,
            # Recommended metrics based on type
            "recommended_metrics": (
                ["AUC", "F1", "Accuracy", "Precision", "Recall"] if spec.target_type in ("BINARY_CLASS", "MULTI_CLASS")
                else ["MAE", "RMSE", "R²", "MAPE", "Coverage@10%"]
            ),
            "convergence_metric": (
                "AUC" if spec.target_type in ("BINARY_CLASS", "MULTI_CLASS") else "R²"
            ),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Detection failed: {exc}")


class StrategyRecommendRequest(BaseModel):
    file_id: str
    target_col: str
    problem_type: str
    target_type: str
    class_balance: Optional[float]
    n_rows: int
    n_cols: int
    user_context: Optional[str] = None   # plain English description from user


@app.post("/recommend_strategy")
def recommend_strategy(req: StrategyRecommendRequest):
    """
    Load the uploaded file, compute column summaries, and call gpt-4o-mini
    to analyze the dataset and recommend training strategies in plain English.
    Returns structured JSON with dataset_summary, prediction_goal, and per-strategy recommendations.
    Falls back to rule-based recommendations if OpenAI is unavailable.
    """
    upload_dir = UPLOADS_DIR / req.file_id
    if not upload_dir.exists():
        raise HTTPException(status_code=404, detail=f"file_id '{req.file_id}' not found.")

    data_files = list(upload_dir.glob("data.*"))
    if not data_files:
        raise HTTPException(status_code=404, detail="No data file found.")

    ext = data_files[0].suffix.lower()
    try:
        if ext == ".parquet":
            df = pd.read_parquet(data_files[0])
        elif ext == ".json":
            df = pd.read_json(data_files[0])
        else:
            df = pd.read_csv(data_files[0])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse file: {exc}")

    # Build compact column summary for LLM (don't send all rows)
    col_summaries = []
    for col in df.columns:
        series = df[col].dropna()
        n_unique = series.nunique()
        if col == req.target_col:
            if req.target_type == "BINARY_CLASS":
                vc = series.value_counts(normalize=True).head(3)
                col_summaries.append(f"  TARGET '{col}' [binary]: {dict(round(vc,3))}")
            else:
                col_summaries.append(f"  TARGET '{col}': mean={series.mean():.3g}, std={series.std():.3g}, range=[{series.min():.3g}, {series.max():.3g}]")
            continue
        dtype = str(series.dtype)
        if dtype in ("object", "category") or n_unique <= 20:
            top = series.value_counts().head(5).index.tolist()
            col_summaries.append(f"  '{col}' [categorical, {n_unique} vals]: top={top}")
        else:
            col_summaries.append(
                f"  '{col}' [numeric]: mean={series.mean():.3g}, std={series.std():.3g}, "
                f"range=[{series.min():.3g}, {series.max():.3g}]"
            )

    sample_rows = df.head(3).fillna("").astype(str).to_dict(orient="records")
    imbalance_ratio = round((1 - req.class_balance) / req.class_balance, 1) if req.class_balance and req.class_balance > 0 else None

    _FULL_BATCH_AUTO_THRESHOLD = 30_000

    def _rule_batch_strategy(req):
        """Rule-based batch strategy recommendation for CROSS_SECTIONAL data."""
        is_temporal = req.problem_type == "TIME_SERIES"
        if is_temporal:
            return {
                "recommended": None,
                "recommended_label": "sequential",
                "reason": (
                    f"This is a time-series dataset — batches are formed by temporal windows, "
                    f"not random sampling. Batch size is determined by the data's time structure."
                ),
            }
        n_train = int(req.n_rows * 0.95)  # approximate — actual split depends on train_ratio
        default_batch = max(200, n_train // 10)
        is_large = n_train > _FULL_BATCH_AUTO_THRESHOLD
        return {
            "recommended": n_train,
            "default": default_batch,
            "recommended_label": "full_dataset",
            "reason": (
                f"Cross-sectional rows have no temporal ordering, so slicing into "
                f"{default_batch:,}-row batches fragments feature interactions — each agent only "
                f"sees ~10% of the data per pass. Full-dataset batches ({n_train:,} rows) let "
                f"every agent learn global patterns each pass, warm-started from the prior round. "
                + (f"With {n_train:,} rows (>{_FULL_BATCH_AUTO_THRESHOLD:,}), each batch will be "
                   f"slower. Start with full-dataset and reduce if per-batch time exceeds 5 minutes."
                   if is_large else
                   f"With {n_train:,} rows, full-dataset batches complete in seconds — no downside.")
            ),
            "auto_apply": not is_large,
        }

    def _rule_based():
        is_imbalanced = req.class_balance is not None and req.class_balance < 0.20
        spw_rec = is_imbalanced and req.target_type == "BINARY_CLASS"
        smote_rec = is_imbalanced and req.class_balance < 0.10 and req.target_type == "BINARY_CLASS"
        ratio_str = f"{imbalance_ratio:.0f}:1" if imbalance_ratio else "unknown"
        n_features = req.n_cols - 1
        use_all = n_features < 15 or req.n_rows < 2000
        fs_reason = (
            f"With only {n_features} features and {req.n_rows:,} rows, splitting features into clusters "
            f"would give each agent too few signals. All agents should train on the full feature set "
            f"and differentiate through their training trajectories."
        ) if use_all else (
            f"With {n_features} features and {req.n_rows:,} rows, splitting features into correlated clusters "
            f"allows each agent to specialise in a domain (e.g., financial vs behavioral features). "
            f"The ensemble then combines these different viewpoints."
        )
        _is_class = req.target_type in ("BINARY_CLASS", "MULTI_CLASS")
        _conv_rec = "auc" if _is_class else "r2"
        _conv_reason = (
            f"Your target '{req.target_col}' is a classification problem. "
            f"AUC measures ranking quality (can the model rank at-risk cases above safe ones?) which is "
            f"meaningful even with {(req.class_balance or 0.5)*100:.0f}% class balance. "
            f"R² is a regression metric — it goes negative for classifiers and would block all hyperparameter mutations."
        ) if _is_class else (
            f"Your target '{req.target_col}' is a continuous variable. "
            f"R² (variance explained) is the natural convergence signal — training stops when R² stops improving. "
            f"AUC is only meaningful for binary classification."
        )
        return {
            "dataset_summary": f"A {req.n_rows:,}-row dataset with {n_features} features targeting '{req.target_col}'.",
            "prediction_goal": f"Predict whether '{req.target_col}' will be positive for each record.",
            "convergence_metric": {
                "recommended": _conv_rec,
                "reason": _conv_reason,
            },
            "feature_strategy": {
                "recommended": "all_features" if use_all else "cluster",
                "reason": fs_reason,
            },
            "scale_pos_weight": {
                "recommended": spw_rec,
                "reason": (
                    f"With {req.class_balance*100:.1f}% positive class ({ratio_str} imbalance), "
                    f"LightGBM will default to predicting the majority class. "
                    f"scale_pos_weight tells it a missed positive costs {ratio_str} more — essential here."
                ) if spw_rec else (
                    f"Class balance ({(req.class_balance or 0.5)*100:.0f}%) is acceptable — "
                    f"scale_pos_weight not needed."
                )
            },
            "use_smote": {
                "recommended": smote_rec,
                "reason": (
                    f"At {req.class_balance*100:.1f}% positive rate the model sees very few real positives per batch. "
                    f"SMOTE generates synthetic minority examples to supplement real data. "
                    f"Use after scale_pos_weight if AUC remains below 0.75."
                ) if smote_rec else (
                    f"With {(req.class_balance or 0.5)*100:.0f}% positive rate, SMOTE is not necessary yet — "
                    f"start with scale_pos_weight and evaluate first."
                )
            },
            "batch_strategy": _rule_batch_strategy(req),
            "overall_advice": (
                f"Focus on PR-AUC rather than ROC-AUC given the imbalance. "
                f"Use the threshold tuner after training to find the operating point that matches your business cost of missing a case vs. false alarms."
            ),
            "source": "rule_based",
        }

    try:
        from openai import OpenAI
        client = OpenAI()

        col_block = "\n".join(col_summaries[:50])  # cap at 50 cols to stay within token limit
        sample_block = json.dumps(sample_rows, indent=2)[:1500]  # cap sample size

        # Compute a quick correlation cluster quality hint for the LLM
        try:
            _numeric = df.select_dtypes(include=["number"]).drop(columns=[req.target_col], errors="ignore")
            _corr = _numeric.corr().abs()
            _off = _corr.values[~np.eye(len(_corr), dtype=bool)]
            _mean_cross_corr = float(np.nanmean(_off)) if len(_off) > 0 else 0.0
        except Exception:
            _mean_cross_corr = 0.0

        n_features = req.n_cols - 1  # exclude target
        cluster_quality_hint = (
            f"mean inter-feature correlation = {_mean_cross_corr:.2f} "
            f"({'features are naturally separable into clusters' if _mean_cross_corr < 0.35 else 'features are highly inter-correlated'})"
        )

        user_context_block = f"\nUSER'S GOAL: {req.user_context.strip()}\n" if req.user_context and req.user_context.strip() else ""
        _is_classification = req.target_type in ("BINARY_CLASS", "MULTI_CLASS")

        prompt = f"""You are a data science advisor helping a business user set up an ML training run.

DATASET: {req.n_rows:,} rows × {req.n_cols} columns ({n_features} features + 1 target)
TARGET COLUMN: '{req.target_col}'
PROBLEM TYPE: {req.problem_type} / {req.target_type}
{"CLASS BALANCE: " + f"{req.class_balance*100:.1f}% positive ({imbalance_ratio:.0f}:1 imbalance ratio)" if req.class_balance is not None else ""}
FEATURE CORRELATION: {cluster_quality_hint}{user_context_block}
COLUMN SUMMARY:
{col_block}

SAMPLE ROWS (first 3):
{sample_block}

This system uses a SWARM of ML agents. The user must choose how features are assigned to agents:

OPTION A — "cluster": Features are split into correlated groups (specialist agents).
  Pros: each agent becomes a domain expert (e.g., one agent owns financial features, another owns behavioral features).
  Best when: many features (>20), natural feature groupings exist, dataset is large (>5k rows).
  Risk: agents miss cross-cluster feature interactions.

OPTION B — "all_features": Every agent gets all features. Diversity comes from different
  training trajectories, hyperparameter mutations, and batch sampling (like a deep ensemble).
  Best when: few features (<20), small dataset (<3k rows), features are highly inter-correlated,
  or the problem needs all features to interact (e.g., spatial lat/lon + income + house_age).
  Risk: agents converge to the same solution if the dataset is large and features are many.

CONVERGENCE METRIC — controls when training stops AND whether mutations are accepted:
  "auc": training stops when AUC stops improving across batches. Mutations are accepted if AUC improves.
    Best for: classification problems. AUC measures ranking quality, stays in [0,1], never goes negative.
  "r2": training stops when R² stops improving. Mutations accepted if R² improves.
    Best for: regression/continuous targets. R² measures variance explained.
  IMPORTANT: For classification, using R² causes ALL mutations to be rejected (R² goes negative for
  probability outputs vs binary labels), making the evolution layer useless. Use AUC for classification.

BATCH STRATEGY — how training data is batched for each agent pass:
  For CROSS_SECTIONAL (non-temporal) data, two options:
  "full_dataset": Every agent trains on ALL {req.n_rows:,} rows each pass (warm-started from the prior
    pass). This lets each agent see all feature interactions and global patterns. Equivalent to epoch-based
    training. Best when: rows <30K (fast enough per batch) or cross-feature interactions matter.
  "default_slices": Data split into ~{max(200, int(req.n_rows * 0.95) // 10):,}-row batches (10% of training
    data). Each pass sees a different slice. Faster per batch but agents miss cross-row correlations.
  For TIME_SERIES data, batches are temporal windows — not configurable here.

Based on the column names, values, target variable, and user's goal, reason about:
1. What does this dataset represent? (industry, domain, what each record likely means)
2. What does predicting '{req.target_col}' mean in business terms — tailored to the user's stated goal?
3. Which convergence metric is right (auc vs r2) and why?
4. Which feature strategy is right for this dataset and why?
5. Should scale_pos_weight be enabled? (auto-balance class weights in LightGBM)
6. Should SMOTE oversampling be enabled? (generate synthetic minority-class rows)
7. Which batch strategy is better for this dataset and why?

Return ONLY valid JSON in this exact format, no markdown, no extra text:
{{
  "dataset_summary": "2-sentence plain English description of what this dataset is and what each row represents",
  "prediction_goal": "1-2 sentences explaining what predicting '{req.target_col}' means for this specific business goal and why it matters",
  "convergence_metric": {{
    "recommended": "auc" or "r2",
    "reason": "2-3 plain English sentences. Reference the target type, the user's goal, and explain the practical consequence of using the wrong metric (e.g. all mutations rejected)."
  }},
  "feature_strategy": {{
    "recommended": "cluster" or "all_features",
    "reason": "3-4 plain English sentences. Reference the specific feature names, dataset size, and inter-correlation level. Explain what would go wrong with the other option for THIS specific dataset."
  }},
  "scale_pos_weight": {{
    "recommended": true or false,
    "reason": "2-3 plain English sentences explaining why, with the actual numbers (class balance %, ratio). Explain what happens if you don't use it."
  }},
  "use_smote": {{
    "recommended": true or false,
    "reason": "2-3 plain English sentences. If recommending it, explain when to use it vs scale_pos_weight. If not, explain why scale_pos_weight alone is sufficient first."
  }},
  "batch_strategy": {{
    "recommended": "full_dataset" or "default_slices",
    "reason": "2-3 plain English sentences. Explain why this batch approach is better for THIS dataset based on its size, structure, and the feature interactions needed."
  }},
  "overall_advice": "2-3 sentences of the single most important thing to know when training this specific dataset, incorporating the user's stated goal if provided"
}}"""

        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=800,
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        result = json.loads(resp.choices[0].message.content)
        result["source"] = "llm"

        # Enrich LLM batch_strategy with computed values
        bs = result.get("batch_strategy", {})
        rb = _rule_batch_strategy(req)
        bs["recommended_value"] = rb["recommended"]       # actual row count
        bs["default_value"] = rb.get("default")
        bs["auto_apply"] = rb.get("auto_apply", False)
        result["batch_strategy"] = bs

        return result

    except Exception as e:
        result = _rule_based()
        result["error"] = str(e)
        return result


@app.get("/correlations/{file_id}")
def get_correlations(file_id: str, target_col: str):
    """
    Compute absolute Pearson correlations between every numeric feature column
    and the target column. Returns a sorted list: [{col, corr}] descending.
    Only numeric columns are included; the target itself is excluded.
    """
    upload_dir = UPLOADS_DIR / file_id
    if not upload_dir.exists():
        raise HTTPException(status_code=404, detail=f"file_id '{file_id}' not found.")

    data_files = list(upload_dir.glob("data.*"))
    if not data_files:
        raise HTTPException(status_code=404, detail="No data file found for this file_id.")

    ext = data_files[0].suffix.lower()
    try:
        if ext == ".parquet":
            df = pd.read_parquet(data_files[0])
        elif ext == ".json":
            df = pd.read_json(data_files[0])
        else:
            df = pd.read_csv(data_files[0])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse file: {exc}")

    if target_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"target_col '{target_col}' not in file.")

    # Keep only numeric cols; encode object cols numerically for correlation
    numeric_df = df.copy()
    for col in numeric_df.columns:
        if numeric_df[col].dtype == object or str(numeric_df[col].dtype) == "category":
            numeric_df[col] = pd.factorize(numeric_df[col])[0].astype(float)
    numeric_df = numeric_df.select_dtypes(include=["number"])

    if target_col not in numeric_df.columns:
        raise HTTPException(status_code=400, detail=f"target_col '{target_col}' is not numeric.")

    target = numeric_df[target_col].fillna(numeric_df[target_col].median())
    tgt_binary = target.nunique() == 2
    tgt_max = float(target.max()) if tgt_binary else None

    # Sample for speed
    sample_size = min(50_000, len(numeric_df))
    sample_idx  = list(range(0, len(numeric_df), max(1, len(numeric_df) // sample_size)))[:sample_size]
    df_s   = numeric_df.iloc[sample_idx]
    tgt_s  = target.iloc[sample_idx]

    result = []
    for col in numeric_df.columns:
        if col == target_col:
            continue
        feat = df_s[col].fillna(0)
        try:
            corr = float(feat.corr(tgt_s))
            if not (corr == corr):
                corr = 0.0
        except Exception:
            corr = 0.0

        # Conditional leakage check
        conditional_leak = False
        if tgt_binary and tgt_max is not None and feat.nunique() <= 5:
            try:
                for val in feat.unique():
                    if val == 0:
                        continue
                    mask = feat == val
                    if mask.sum() < 5:
                        continue
                    if float((tgt_s[mask] == tgt_max).mean()) >= 0.80:
                        conditional_leak = True
                        break
            except Exception:
                pass

        result.append({
            "col":              col,
            "corr":             round(abs(corr), 4),
            "conditional_leak": conditional_leak,
        })

    result.sort(key=lambda x: (x["conditional_leak"], x["corr"]), reverse=True)
    return {"file_id": file_id, "target_col": target_col, "correlations": result}


@app.post("/analyse_run/{run_id}")
def analyse_run(run_id: str):
    """
    Post-run LLM analysis: examines eval metrics, training dynamics, and evolution
    history to recommend whether to continue (with which param changes) or declare
    the run optimal. Falls back to rule-based logic if OpenAI is unavailable.
    """
    run_dir      = RUNS_DIR / run_id
    results_path = run_dir / "results.json"
    evo_path     = run_dir / "evolution_memory.json"

    if not results_path.exists():
        raise HTTPException(status_code=404, detail="Run not found or not complete yet.")

    results      = json.loads(results_path.read_text())
    ev           = results.get("eval", {})
    tr           = results.get("training", {})
    cfg          = results.get("config", {})
    ps           = results.get("problem_spec", {})
    agent_states = results.get("agent_states", {})

    # ── Evolution stats ───────────────────────────────────────────────
    n_mutations = n_accepted = 0
    algo_mutations = transform_mutations = 0
    try:
        evo = json.loads(evo_path.read_text())
        muts = evo.get("mutations", [])
        n_mutations    = len(muts)
        n_accepted     = sum(1 for m in muts if m.get("accepted"))
        algo_mutations = sum(1 for m in muts if m.get("param_name") == "algorithm")
        transform_mutations = sum(1 for m in muts if (m.get("param_name") or "").startswith("transform:"))
    except Exception:
        pass
    acceptance_rate = n_accepted / n_mutations if n_mutations else 0.0

    # ── Batch dynamics ────────────────────────────────────────────────
    bh      = tr.get("batch_history", [])
    n_batches = tr.get("n_batches", len(bh))
    r2_vals = [b.get("val_r2", 0) for b in bh]
    r2_min  = min(r2_vals) if r2_vals else 0
    r2_max  = max(r2_vals) if r2_vals else 0
    r2_final = r2_vals[-1] if r2_vals else 0
    r2_trend = "flat"
    if len(bh) >= 4:
        first_half = sum(r2_vals[:len(r2_vals)//2]) / max(1, len(r2_vals)//2)
        second_half = sum(r2_vals[len(r2_vals)//2:]) / max(1, len(r2_vals) - len(r2_vals)//2)
        if second_half > first_half + 0.01:
            r2_trend = "improving"
        elif second_half < first_half - 0.01:
            r2_trend = "declining"

    # ── Problem context ───────────────────────────────────────────────
    target_type   = ps.get("target_type", "REGRESSION")
    is_class      = target_type in ("BINARY_CLASS", "MULTI_CLASS")
    auc           = ev.get("auc")
    f1            = ev.get("f1", 0)
    r2_eval       = ev.get("r2", 0)
    grade         = ev.get("grade", "?")
    opt_thresh    = ev.get("optimal_threshold_f1")
    opt_f1        = ev.get("optimal_f1_score", 0)
    imbalance     = ev.get("imbalance_ratio")
    stopped_at_floor = n_batches <= 12   # hit the min_warmup ceiling

    # ── Rule-based fallback ───────────────────────────────────────────
    def _rule_based():
        recs    = []
        sug_cfg = {}

        if stopped_at_floor:
            recs.append({
                "param":   "max_batches",
                "current": f"{n_batches} (auto-stopped at warmup floor)",
                "suggested": "30",
                "value":   30,
                "reason":  "Training stopped at the minimum warmup gate (10 batches). "
                           "Agents had no time to evolve or differentiate. "
                           "Set max_batches=30 to allow genuine convergence."
            })
            sug_cfg["max_batches"] = 30

        if acceptance_rate < 0.05 and n_mutations > 0:
            recs.append({
                "param":   "min_r2_gain",
                "current": str(cfg.get("min_r2_gain", 0.05)),
                "suggested": "0.002",
                "value":   0.002,
                "reason":  f"0% of {n_mutations} mutations were accepted — the improvement "
                           "threshold is too strict. Relaxing it lets small directional "
                           "improvements accumulate over time."
            })
            sug_cfg["min_r2_gain"] = 0.002

        if is_class and (auc or 0) < 0.75 and cfg.get("feature_strategy") == "cluster":
            recs.append({
                "param":   "feature_strategy",
                "current": "cluster",
                "suggested": "all_features",
                "value":   "all_features",
                "reason":  "With AUC below 0.75, specialist agents may be missing critical "
                           "cross-cluster interactions. All-features mode gives every agent "
                           "the complete picture and differentiates via training trajectory."
            })
            sug_cfg["feature_strategy"] = "all_features"

        if is_class and imbalance and imbalance > 5 and not cfg.get("use_smote"):
            recs.append({
                "param":   "use_smote",
                "current": "false",
                "suggested": "true",
                "value":   True,
                "reason":  f"Class imbalance of {imbalance:.0f}:1 means agents rarely see "
                           "positive examples in each mini-batch. SMOTE supplements real "
                           "minority samples with synthetic ones to improve recall."
            })
            sug_cfg["use_smote"] = True

        verdict = "continue" if (stopped_at_floor or (acceptance_rate < 0.05 and n_mutations > 0)) else "optimal"
        headline = "Continue training — more potential available" if verdict == "continue" else "Training has converged"
        explanation = (
            f"The run completed {n_batches} batches (hit the 10-batch warmup floor) with "
            f"{'AUC ' + str(round(auc,3)) if is_class else 'R² ' + str(round(r2_eval,3))}. "
            f"With {acceptance_rate:.0%} mutation acceptance, agents didn't have enough cycles "
            f"to evolve. Applying the recommended settings should unlock further improvement."
        ) if verdict == "continue" else (
            f"{'AUC ' + str(round(auc,3)) if is_class else 'R² ' + str(round(r2_eval,3))} "
            f"with stable convergence over {n_batches} batches. "
            f"The swarm has likely found the best result achievable with the current configuration."
        )
        return {
            "verdict":        verdict,
            "headline":       headline,
            "explanation":    explanation,
            "recommendations": recs,
            "suggested_config": sug_cfg,
            "source":         "rule_based",
        }

    # ── LLM analysis ─────────────────────────────────────────────────
    try:
        from openai import OpenAI
        client = OpenAI()

        r2_history_str = "  ".join(f"B{b['batch_num']}:{b['val_r2']:.4f}" for b in bh)

        prompt = f"""You are an ML training advisor for a swarm prediction system.
Analyse this completed training run and give a clear verdict: should the user continue training (with what changes) or has the system reached its best result?

=== RUN SUMMARY ===
Problem type: {target_type}
Batches completed: {n_batches}
Convergence reason: {"Hit 10-batch warmup floor (auto-stopped too early)" if stopped_at_floor else "Genuine convergence (R² plateau + evolution saturation)"}

=== EVAL METRICS ===
{"AUC: " + str(auc) if is_class else "R²: " + str(r2_eval)}
{"F1 at 0.5: " + str(f1) + "  (F1 at optimal threshold " + str(opt_thresh) + ": " + str(round(opt_f1,3)) + ")" if is_class else ""}
{"Class imbalance: " + str(round(imbalance,1)) + ":1" if imbalance else ""}
Grade: {grade}

=== TRAINING DYNAMICS ===
Val R² per batch: {r2_history_str}
R² trend: {r2_trend}  (min={r2_min:.4f}  max={r2_max:.4f})

=== EVOLUTION ===
Total mutations tried: {n_mutations}
Accepted: {n_accepted} ({acceptance_rate:.1%})
Algorithm switch attempts: {algo_mutations}
Feature transform attempts: {transform_mutations}

=== CURRENT CONFIG ===
algorithm: {cfg.get("algorithm","lightgbm")}
feature_strategy: {cfg.get("feature_strategy","cluster")}
min_r2_gain (convergence threshold): {cfg.get("min_r2_gain",0.05)}
max_batches: {cfg.get("max_batches","None (convergence mode)")}
use_smote: {cfg.get("use_smote",False)}
max_agents: {cfg.get("max_agents",6)}

=== ACTIVE AGENT STATES ===
{json.dumps(agent_states)}

Return ONLY valid JSON, no markdown:
{{
  "verdict": "continue" or "optimal" or "diminishing_returns",
  "headline": "One short headline sentence (max 10 words)",
  "explanation": "2-3 plain English sentences explaining exactly why you gave this verdict, referencing the actual numbers above",
  "continue_reason": "If verdict=continue: 1 sentence on what specific improvement is expected. Else null.",
  "recommendations": [
    {{
      "param": "config param name (e.g. max_batches, min_r2_gain, feature_strategy, algorithm, use_smote, max_agents, corr_threshold)",
      "current": "current value as string",
      "suggested": "suggested value as string",
      "value": <suggested value as the correct type — int/float/string/bool>,
      "reason": "1-2 plain English sentences. Be specific: reference the actual metric numbers that justify this change."
    }}
  ],
  "suggested_config": {{
    "<param>": <value>
  }}
}}"""

        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=600,
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        result = json.loads(resp.choices[0].message.content)
        result["source"] = "llm"
        return result

    except Exception as e:
        result = _rule_based()
        result["error"] = str(e)
        return result


@app.post("/run")
def start_run(rc: RunConfig):
    """
    Start a training run as a background subprocess.
    Writes config.json to ./runs/{run_id}/ and launches run_generic_batched.py.
    """
    # Locate uploaded file
    upload_dir = UPLOADS_DIR / rc.file_id
    if not upload_dir.exists():
        raise HTTPException(status_code=404, detail=f"file_id '{rc.file_id}' not found.")

    # Find the actual data file
    data_files = list(upload_dir.glob("data.*"))
    if not data_files:
        raise HTTPException(status_code=404, detail="No data file found for this file_id.")
    data_path = str(data_files[0])

    run_id  = str(uuid.uuid4())
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    started_at = datetime.now(timezone.utc).isoformat()

    config = {
        "data_path":           data_path,
        "target_col":          rc.target_col,
        "date_col":            rc.date_col,
        "group_col":           rc.group_col,
        "stop_mode":           rc.stop_mode,
        "min_r2_gain":         rc.min_r2_gain,
        "min_acceptance_rate": rc.min_acceptance_rate,
        "cold_rows_per_group": rc.cold_rows_per_group,
        "warm_rows_per_group": rc.warm_rows_per_group,
        "cold_batches":        rc.cold_batches,
        "max_batches":         rc.max_batches,
        "convergence_window":  rc.convergence_window,
        "min_batches":         rc.min_batches,
        "time_budget_seconds": rc.time_budget_seconds,
        "run_id":              run_id,
        "output_dir":          str(run_dir),
        "warmstart_rounds":    100,
        "coldstart_rounds":    300,
        "max_agents":          rc.max_agents,
        "corr_threshold":      rc.corr_threshold,
        "train_ratio":         rc.train_ratio,
        "leakage_threshold":   rc.leakage_threshold,
        "problem_type_override": rc.problem_type_override,
        "feature_strategy":    rc.feature_strategy,
        "algorithm":           rc.algorithm,
        "use_smote":           rc.use_smote,
        "convergence_metric":  rc.convergence_metric,  # None = auto-detect from problem type
        "user_context":        rc.user_context,
        "mutation_adaptive":          rc.mutation_adaptive,
        "mutation_p_hyperparam":      rc.mutation_p_hyperparam,
        "mutation_p_transform":       rc.mutation_p_transform,
        "mutation_p_algorithm":       rc.mutation_p_algorithm,
        "mutation_p_derived_feature": rc.mutation_p_derived_feature,
        "mutation_p_feature_set":     rc.mutation_p_feature_set,
        "cross_batch_size":           rc.cross_batch_size,
        "advisor_sample_rows": 50_000,
        "_started_at":         started_at,
    }

    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2))

    # Launch subprocess — stdout+stderr → run_dir/run.log for debugging
    script_path = str(Path(__file__).parent / "run_generic_batched.py")
    log_path    = run_dir / "run.log"
    try:
        log_file = open(log_path, "w")
        process = subprocess.Popen(
            [sys.executable, script_path, "--config", str(config_path)],
            stdout=log_file,
            stderr=log_file,
            cwd=str(Path(__file__).parent),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to start subprocess: {exc}")

    # Register run
    filename = Path(data_path).name
    runs[run_id] = RunInfo(
        run_id       = run_id,
        status       = "pending",
        filename     = filename,
        target_col   = rc.target_col,
        problem_type = None,
        started_at   = started_at,
        process      = process,
    )

    return {"run_id": run_id, "status": "pending", "started_at": started_at}


@app.get("/status/{run_id}")
def get_status(run_id: str):
    """
    Return current training status.
    Reads training_progress.json if it exists; otherwise returns pending.
    """
    _ensure_run(run_id)
    ri = runs[run_id]
    _refresh_run_status(ri)

    run_dir       = RUNS_DIR / run_id
    progress_path = run_dir / "training_progress.json"

    if progress_path.exists():
        try:
            raw = progress_path.read_text()
            # Python json allows NaN/Infinity literals; sanitize before returning
            data = json.loads(raw.replace(": NaN", ": null").replace(":NaN", ":null")
                              .replace(": Infinity", ": null").replace(": -Infinity", ": null"))
            data["status"] = ri.status
            return _sanitize_floats(data)
        except Exception:
            pass

    return {"run_id": run_id, "status": ri.status}


def _enrich_eval_with_threshold_analysis(ev: dict) -> None:
    """
    Back-fill threshold analysis fields into an eval dict that was written before
    _compute_threshold_analysis existed. Modifies ev in-place.
    """
    import numpy as np
    actuals   = ev.get("actuals") or []
    scores    = ev.get("predictions") or []
    if not actuals or not scores:
        return
    try:
        y_arr = np.array([int(round(a)) for a in actuals], dtype=np.int8)
        s_arr = np.array(scores, dtype=np.float32)
        n = len(y_arr)
        total_pos = int(y_arr.sum())
        total_neg = n - total_pos
        if total_pos == 0 or total_neg == 0:
            return

        pos_rate = total_pos / n
        ev["positive_class_rate"]         = round(pos_rate, 6)
        ev["pr_auc_baseline"]             = round(pos_rate, 6)
        ev["optimal_threshold_base_rate"] = round(pos_rate, 4)
        ev["is_imbalanced"]               = bool(pos_rate < 0.15)
        ev["imbalance_ratio"]             = round(total_neg / total_pos, 2)

        prc = ev.get("precision_recall_curve") or {}
        pr_auc = prc.get("ap")
        if pr_auc is not None and pos_rate > 0:
            ev["pr_auc_lift"] = round(pr_auc / pos_rate, 2)

        # Vectorised 99-threshold sweep
        thresholds = [round(i / 100, 2) for i in range(1, 100)]
        t_arr = np.array(thresholds, dtype=np.float32)
        preds = (s_arr[np.newaxis, :] >= t_arr[:, np.newaxis]).astype(np.int8)
        pos_mask = y_arr == 1
        neg_mask = ~pos_mask
        tps_arr  = preds[:, pos_mask].sum(axis=1)
        fps_arr  = preds[:, neg_mask].sum(axis=1)
        fns_arr  = (~preds.astype(bool))[:, pos_mask].sum(axis=1)
        tns_arr  = (~preds.astype(bool))[:, neg_mask].sum(axis=1)
        prec_arr = np.where(tps_arr + fps_arr > 0,
                            tps_arr / np.maximum(tps_arr + fps_arr, 1), 0.0)
        rec_arr  = np.where(tps_arr + fns_arr > 0,
                            tps_arr / np.maximum(tps_arr + fns_arr, 1), 0.0)
        f1_arr   = np.where(prec_arr + rec_arr > 0,
                            2 * prec_arr * rec_arr / np.maximum(prec_arr + rec_arr, 1e-9), 0.0)
        acc_arr  = (tps_arr + tns_arr) / n

        ev["threshold_metrics"] = {
            "thresholds": thresholds,
            "tp":  tps_arr.tolist(), "fp": fps_arr.tolist(),
            "tn":  tns_arr.tolist(), "fn": fns_arr.tolist(),
            "precision": [round(float(v), 4) for v in prec_arr],
            "recall":    [round(float(v), 4) for v in rec_arr],
            "f1":        [round(float(v), 4) for v in f1_arr],
            "accuracy":  [round(float(v), 4) for v in acc_arr],
        }

        best_f1_idx    = int(np.argmax(f1_arr))
        ev["optimal_threshold_f1"] = thresholds[best_f1_idx]
        ev["optimal_f1_score"]     = round(float(f1_arr[best_f1_idx]), 4)

        spec = rec_arr + np.where(tps_arr + fps_arr > 0,
                                  tns_arr / np.maximum(tns_arr + fps_arr, 1), 0.0) - 1
        ev["optimal_threshold_youden"] = thresholds[int(np.argmax(spec))]

        f1s = ev["threshold_metrics"]["f1"]
        idx_half = thresholds.index(0.50) if 0.50 in thresholds else 49
        ev["f1_zero_at_half"] = f1s[idx_half] == 0.0
        ev["f1_zero_recovery_threshold"] = next(
            (thresholds[i] for i, v in enumerate(f1s) if v > 0), None
        )

        # Re-compute grade using AUC (old runs stored grade using regression formula)
        auc = ev.get("auc")
        tt  = ev.get("target_type", "REGRESSION")
        if tt in ("BINARY_CLASS", "MULTI_CLASS") and auc is not None:
            if auc > 0.90:   ev["grade"] = "A"
            elif auc > 0.80: ev["grade"] = "B"
            elif auc > 0.70: ev["grade"] = "C"
            elif auc > 0.60: ev["grade"] = "D"
            else:            ev["grade"] = "F"
    except Exception:
        pass   # never break the results endpoint


@app.get("/results/{run_id}")
def get_results(run_id: str):
    """Return results.json for a completed run."""
    _ensure_run(run_id)
    results_path = RUNS_DIR / run_id / "results.json"
    if not results_path.exists():
        ri = runs[run_id]
        _refresh_run_status(ri)
        raise HTTPException(
            status_code=404,
            detail=f"Results not yet available (status={ri.status}).",
        )
    try:
        raw = results_path.read_text()
        data = json.loads(raw.replace(": NaN", ": null").replace(":NaN", ":null")
                          .replace(": Infinity", ": null").replace(": -Infinity", ": null"))
        data = _sanitize_floats(data)

        # Lazy enrichment: if threshold_metrics is missing (run predates this feature),
        # compute it now from stored actuals + predictions and patch into the response.
        ev = data.get("eval") or {}
        tt = ev.get("target_type", "REGRESSION")
        if tt in ("BINARY_CLASS", "MULTI_CLASS") and ev.get("threshold_metrics") is None:
            _enrich_eval_with_threshold_analysis(ev)

        return data
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error reading results: {exc}")


@app.get("/log/{run_id}")
def get_run_log(run_id: str, tail: int = 100):
    """Return last N lines of run.log for debugging."""
    log_path = RUNS_DIR / run_id / "run.log"
    if not log_path.exists():
        raise HTTPException(status_code=404, detail="No log file found.")
    lines = log_path.read_text(errors="replace").splitlines()
    return {"run_id": run_id, "lines": lines[-tail:], "total_lines": len(lines)}


@app.get("/evolution/{run_id}")
def get_evolution(run_id: str):
    """Return evolution_memory.json."""
    _ensure_run(run_id)
    return _read_json_file(RUNS_DIR / run_id / "evolution_memory.json", run_id, "evolution_memory")


@app.get("/coordinator/{run_id}")
def get_coordinator(run_id: str):
    """Return coordinator_memory.json."""
    _ensure_run(run_id)
    return _read_json_file(RUNS_DIR / run_id / "coordinator_memory.json", run_id, "coordinator_memory")


@app.get("/orchestrator/{run_id}")
def get_orchestrator(run_id: str):
    """Return orchestrator_memory.json if written by the trainer."""
    _ensure_run(run_id)
    return _read_json_file(RUNS_DIR / run_id / "orchestrator_memory.json", run_id, "orchestrator_memory")


class ThresholdExplainRequest(BaseModel):
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    accuracy: float
    auc: Optional[float]
    target_col: str
    positive_class_rate: float
    n_total: int


@app.post("/explain_threshold/{run_id}")
def explain_threshold(run_id: str, req: ThresholdExplainRequest):
    """
    Call LLM (gpt-4o-mini) to generate a plain-English explanation of what
    the given classification threshold means for the business.
    Falls back to a rule-based explanation if OpenAI is unavailable.
    """
    def _rule_based() -> str:
        flagged = req.tp + req.fp
        pct_flagged = flagged / req.n_total * 100
        pos_pct = req.positive_class_rate * 100
        if req.recall == 0:
            return (f"At threshold {req.threshold:.2f} the model flags nobody — "
                    f"it's too conservative for a {pos_pct:.1f}% positive-class dataset. "
                    f"Lower the threshold to start catching cases.")
        if req.precision == 0:
            return (f"At threshold {req.threshold:.2f} the model flags everyone ({req.n_total:,} records) — "
                    f"too aggressive. Raise the threshold to reduce false alarms.")
        return (
            f"At threshold {req.threshold:.2f}, the model flags {flagged:,} records "
            f"({pct_flagged:.1f}% of the population). "
            f"Of those, {req.tp:,} are genuine '{req.target_col}' cases (precision {req.precision:.0%}). "
            f"It catches {req.recall:.0%} of all true positives, missing {req.fn:,} cases. "
            f"There are {req.fp:,} false alarms. "
            f"Overall AUC is {req.auc:.3f} — the model has real discriminative power; "
            f"this threshold controls how aggressively it acts on that signal."
        )

    try:
        from openai import OpenAI
        client = OpenAI()
        prompt = (
            f"You are explaining a binary classification model's decision threshold to a business stakeholder.\n\n"
            f"Target variable: '{req.target_col}' (positive class = {req.positive_class_rate*100:.1f}% of {req.n_total:,} records)\n"
            f"Overall model AUC: {req.auc:.3f}\n\n"
            f"At threshold {req.threshold:.3f}:\n"
            f"  - Flags {req.tp+req.fp:,} records as positive ({(req.tp+req.fp)/req.n_total*100:.1f}% of population)\n"
            f"  - True positives: {req.tp:,}  |  False positives (false alarms): {req.fp:,}\n"
            f"  - Missed positives: {req.fn:,}  |  True negatives: {req.tn:,}\n"
            f"  - Precision: {req.precision:.3f}  |  Recall: {req.recall:.3f}  |  F1: {req.f1:.3f}  |  Accuracy: {req.accuracy:.3f}\n\n"
            f"Write 3 sentences in plain English for a business audience:\n"
            f"1. What the model does at this threshold (how many it flags, how accurate those flags are)\n"
            f"2. What the trade-off is (precision vs recall in business terms — false alarms vs missed cases)\n"
            f"3. A concrete recommendation (whether to raise or lower the threshold based on business cost of each error type)\n"
            f"Be specific with numbers. No jargon. No markdown."
        )
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=220,
            temperature=0.3,
        )
        explanation = resp.choices[0].message.content.strip()
        return {"explanation": explanation, "source": "llm"}
    except Exception:
        return {"explanation": _rule_based(), "source": "rule_based"}


@app.delete("/runs/{run_id}")
def delete_run(run_id: str):
    """
    Kill any running subprocess, remove all run artifacts from disk,
    and remove the run from the in-memory registry.
    """
    _ensure_run(run_id)
    ri = runs[run_id]

    # Kill subprocess if still alive
    if ri.process is not None and ri.process.poll() is None:
        try:
            ri.process.terminate()
            ri.process.wait(timeout=5)
        except Exception:
            try:
                ri.process.kill()
            except Exception:
                pass

    # Remove disk artifacts
    run_dir = RUNS_DIR / run_id
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)

    del runs[run_id]
    return {"run_id": run_id, "deleted": True}


@app.get("/export/{run_id}")
def export_run(run_id: str):
    """
    Build an in-memory ZIP archive containing:
      - inference.py      (standalone prediction script)
      - requirements.txt
      - metadata.json
      - agents/{agent_id}/model.lgb  (if present)
      - agents/{agent_id}/scaler.pkl (if present)
    Returns as a streaming ZIP download.
    """
    _ensure_run(run_id)
    run_dir      = RUNS_DIR / run_id
    results_path = run_dir / "results.json"

    if not results_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Results not available yet — run may still be training.",
        )

    try:
        results = json.loads(results_path.read_text())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error reading results: {exc}")

    # Build metadata.json content
    agent_states = results.get("agent_states", {})
    feature_names: dict = {}
    orchestrator_weights: dict = {}

    # Try to extract feature names and weights from results
    for agent_entry in results.get("eval", {}).get("per_agent", []):
        aid = agent_entry.get("agent_id", "")
        # Weights: use 1/mae as a proxy if not stored explicitly
        mae = agent_entry.get("mae", 1.0) or 1.0
        orchestrator_weights[aid] = round(1.0 / (mae + 1e-9), 4)

    metadata = {
        "run_id":               run_id,
        "target_col":           results.get("input", {}).get("target_col"),
        "problem_spec":         results.get("problem_spec", {}),
        "agent_states":         agent_states,
        "feature_names":        feature_names,
        "orchestrator_weights": orchestrator_weights,
        "eval_summary": {
            "mae":   results.get("eval", {}).get("mae"),
            "r2":    results.get("eval", {}).get("r2"),
            "grade": results.get("eval", {}).get("grade"),
        },
    }

    # Build ZIP in memory
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        # metadata.json
        zf.writestr("metadata.json", json.dumps(metadata, indent=2))

        # inference.py
        zf.writestr("inference.py", _INFERENCE_SCRIPT)

        # requirements.txt
        zf.writestr("requirements.txt", _REQUIREMENTS_TXT)

        # Agent model files
        models_dir = run_dir / "models"
        if models_dir.exists():
            for agent_dir in sorted(models_dir.iterdir()):
                if not agent_dir.is_dir():
                    continue
                aid = agent_dir.name
                model_path  = agent_dir / "model.lgb"
                scaler_path = agent_dir / "scaler.pkl"
                if model_path.exists():
                    zf.write(model_path, arcname=f"agents/{aid}/model.lgb")
                if scaler_path.exists():
                    zf.write(scaler_path, arcname=f"agents/{aid}/scaler.pkl")

        # Also check flat model files saved by run_batched pattern:
        # e.g. ./runs/{run_id}/models/agent_1_batch_final/
        # Already covered by iterdir() above.

    buf.seek(0)
    zip_filename = f"swarm_export_{run_id}.zip"
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={zip_filename}"},
    )


# ── Internal helpers ──────────────────────────────────────────────────

def _ensure_run(run_id: str) -> None:
    """Raise 404 if run_id not in registry. Also checks disk for runs loaded at startup."""
    if run_id not in runs:
        # Try loading from disk one more time (race with startup)
        _load_existing_runs()
    if run_id not in runs:
        raise HTTPException(status_code=404, detail=f"run_id '{run_id}' not found.")


def _read_json_file(path: Path, run_id: str, label: str) -> dict:
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"{label} not found for run_id '{run_id}'.",
        )
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error reading {label}: {exc}")


# ── Embedded assets ───────────────────────────────────────────────────

_INFERENCE_SCRIPT = '''\
#!/usr/bin/env python3
"""
SwarmPred inference script — standalone predictor.
Usage: python inference.py --input new_data.csv --output predictions.csv
"""
import argparse, json, pickle
import numpy as np
import pandas as pd
from pathlib import Path


def load_metadata(export_dir):
    with open(Path(export_dir) / "metadata.json") as f:
        return json.load(f)


def predict(input_path, output_path=None, export_dir="."):
    try:
        import lightgbm as lgb
    except ImportError:
        raise RuntimeError("lightgbm required: pip install lightgbm")

    meta = load_metadata(export_dir)
    df = pd.read_csv(input_path) if input_path.endswith(\'.csv\') else pd.read_json(input_path)

    agent_preds = []
    weights = []
    for agent_id, state in meta["agent_states"].items():
        if state != "ACTIVE":
            continue
        agent_dir   = Path(export_dir) / "agents" / agent_id
        model_path  = agent_dir / "model.lgb"
        scaler_path = agent_dir / "scaler.pkl"
        if not model_path.exists():
            continue
        model = lgb.Booster(model_file=str(model_path))
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        feats = meta["feature_names"].get(agent_id, [])
        avail = [f for f in feats if f in df.columns]
        X = df[avail].fillna(0).values if avail else np.zeros((len(df), 1))
        X_s = scaler.transform(X)
        pred = model.predict(X_s)
        agent_preds.append(pred)
        trust = meta.get("orchestrator_weights", {}).get(agent_id, 1.0)
        weights.append(float(trust))

    if not agent_preds:
        raise RuntimeError("No active agent models found in export directory.")

    w = np.array(weights)
    w = w / w.sum()
    ensemble = sum(p * wi for p, wi in zip(agent_preds, w))

    result = pd.DataFrame({"prediction": ensemble})
    if output_path:
        result.to_csv(output_path, index=False)
        print(f"Predictions written to {output_path}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",      required=True)
    parser.add_argument("--output",     default="predictions.csv")
    parser.add_argument("--export-dir", default=".")
    args = parser.parse_args()
    predict(args.input, args.output, args.export_dir)
'''

_REQUIREMENTS_TXT = """\
lightgbm>=3.3
scikit-learn>=1.0
pandas>=1.3
numpy>=1.21
"""


# ── Dev entrypoint ────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=True)
