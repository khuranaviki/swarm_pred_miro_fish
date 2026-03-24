"""
benchmark/run_comparison.py — A/B comparison: Baseline vs MiroFish-enhanced SwarmPred.

Runs each dataset twice:
  A) Baseline: all MiroFish features OFF (identical to original SwarmPred)
  B) MiroFish: debate, dual_env, interrogation, graph_memory, report ON

Outputs a comparison table with deltas.

Usage:
    python3 benchmark/run_comparison.py [--datasets california_housing,adult_income] [--max-batches 20]
"""

import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path

DATASETS_DIR = Path(__file__).parent / "datasets"
RESULTS_DIR  = Path(__file__).parent / "results"

# Dataset configs: (csv_name, target_col, primary_metric, expect_type)
DATASET_CONFIGS = {
    "california_housing": {
        "csv": "california_housing.csv",
        "target": "MedHouseVal",
        "metric": "r2",
        "type": "REGRESSION",
    },
    "adult_income": {
        "csv": "adult_income.csv",
        "target": "income_gt50k",
        "metric": "auc",
        "type": "BINARY_CLASS",
    },
    "telco_churn": {
        "csv": "telco_churn.csv",
        "target": "Churn",
        "metric": "auc",
        "type": "BINARY_CLASS",
        # Post-outcome columns: only known AFTER the customer churns
        "drop_columns": [
            "Churn Category", "Churn Reason", "Churn Score",
            "Customer Status", "CLTV", "Satisfaction Score",
        ],
    },
    "covertype": {
        "csv": "covertype_50k.csv",
        "target": "Cover_Type",
        "metric": "accuracy",
        "type": "MULTI_CLASS",
    },
}

# Previous SwarmPred results (from benchmark_phase2_rerun)
PREVIOUS_BASELINES = {
    "california_housing": {"r2": 0.8379, "mae": 0.3315, "grade": "C"},
    "adult_income":       {"auc": 0.9071, "f1": 0.7016, "accuracy": 0.8088, "grade": "A"},
    "telco_churn":        {"auc": 0.976,  "f1": 0.9286, "accuracy": 0.9623, "grade": "A"},
}


def run_one(dataset_name: str, mirofish: bool, max_batches: int = 20) -> dict:
    """Run a single benchmark and return results dict."""
    from run_generic_batched import run_pipeline

    cfg_info = DATASET_CONFIGS[dataset_name]
    csv_path = str(DATASETS_DIR / cfg_info["csv"])

    mode = "mirofish" if mirofish else "baseline"
    out_dir = str(RESULTS_DIR / f"{dataset_name}_{mode}")

    config = {
        "data_path":        csv_path,
        "target_col":       cfg_info["target"],
        "output_dir":       out_dir,
        "stop_mode":        "manual",
        "max_batches":      max_batches,
        "max_agents":       6,
        "algorithm":        "lightgbm",
        "feature_strategy": "cluster_overlap" if mirofish else "cluster",
        "train_ratio":      0.80,
        "leakage_threshold": 0.90,
        "cross_batch_size":  5000,  # cap batch size for speed
        "coldstart_rounds":  200,
        "warmstart_rounds":  80,
        # MiroFish features
        "enable_debate":        mirofish,
        "enable_dual_env":      mirofish,
        "enable_interrogation": mirofish,
        "interrogation_interval": 3,
        "enable_report":        mirofish,
        "graph_memory":         mirofish,
        # Explicit column drops (post-outcome leakage identified by domain knowledge)
        "drop_columns":         cfg_info.get("drop_columns", []),
    }

    print(f"\n{'='*70}")
    print(f"  BENCHMARK: {dataset_name} ({mode.upper()})")
    print(f"  max_batches={max_batches}, mirofish={mirofish}")
    print(f"{'='*70}\n")

    t0 = time.time()
    try:
        results = run_pipeline(config)
        elapsed = time.time() - t0
        results["_elapsed_s"] = round(elapsed, 1)
        results["_mode"] = mode
        results["_dataset"] = dataset_name

        # Save results
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(out_dir) / "benchmark_results.json", "w") as f:
            json.dump(results, f, indent=2, default=str)

        return results
    except Exception as e:
        elapsed = time.time() - t0
        print(f"\n  *** FAILED: {e} ***\n")
        import traceback
        traceback.print_exc()
        return {
            "_mode": mode,
            "_dataset": dataset_name,
            "_elapsed_s": round(elapsed, 1),
            "_error": str(e),
        }


def extract_metrics(results: dict) -> dict:
    """Extract key metrics from results."""
    if "_error" in results:
        return {"error": results["_error"]}
    ev = results.get("eval", {})
    return {
        "r2":       ev.get("r2"),
        "mae":      ev.get("mae"),
        "auc":      ev.get("auc"),
        "f1":       ev.get("f1"),
        "accuracy": ev.get("accuracy"),
        "grade":    ev.get("grade"),
        "n_batches": results.get("training", {}).get("n_batches"),
        "elapsed":  results.get("_elapsed_s"),
    }


def print_comparison(all_results: dict):
    """Print a comparison table."""
    print(f"\n\n{'='*90}")
    print(f"  COMPARISON: Baseline vs MiroFish")
    print(f"{'='*90}")

    header = f"{'Dataset':<22} {'Metric':<8} {'Prev':<8} {'Base':<8} {'Miro':<8} {'Delta':<8} {'vs_Prev':<8} {'Time_B':<7} {'Time_M':<7}"
    print(f"\n{header}")
    print("-" * 90)

    for ds_name, cfg in DATASET_CONFIGS.items():
        base_key = f"{ds_name}_baseline"
        miro_key = f"{ds_name}_mirofish"

        if base_key not in all_results or miro_key not in all_results:
            continue

        base = extract_metrics(all_results[base_key])
        miro = extract_metrics(all_results[miro_key])

        if "error" in base or "error" in miro:
            print(f"  {ds_name:<20} ERROR: base={base.get('error','ok')} miro={miro.get('error','ok')}")
            continue

        metric = cfg["metric"]
        base_val = base.get(metric)
        miro_val = miro.get(metric)
        prev_baseline = PREVIOUS_BASELINES.get(ds_name, {}).get(metric)

        delta = None
        if base_val is not None and miro_val is not None:
            delta = miro_val - base_val

        vs_prev = None
        if miro_val is not None and prev_baseline is not None:
            vs_prev = miro_val - prev_baseline

        def fmt(v):
            return f"{v:.4f}" if v is not None else "  —   "

        def fmt_delta(v):
            if v is None:
                return "  —   "
            sign = "+" if v >= 0 else ""
            return f"{sign}{v:.4f}"

        def fmt_t(v):
            return f"{v:.0f}s" if v is not None else " — "

        print(
            f"  {ds_name:<20} {metric:<8} {fmt(prev_baseline):<8} {fmt(base_val):<8} "
            f"{fmt(miro_val):<8} {fmt_delta(delta):<8} {fmt_delta(vs_prev):<8} "
            f"{fmt_t(base.get('elapsed')):<7} {fmt_t(miro.get('elapsed')):<7}"
        )

        # Also show grade
        print(
            f"  {'':20} {'grade':<8} "
            f"{PREVIOUS_BASELINES.get(ds_name,{}).get('grade','—'):<8} "
            f"{base.get('grade','—'):<8} {miro.get('grade','—'):<8}"
        )
        print()

    print("-" * 90)
    print("  Prev = best result from original SwarmPred benchmark_phase2_rerun")
    print("  Base = this repo, MiroFish OFF   |   Miro = this repo, MiroFish ON")
    print("  Delta = Miro - Base   |   vs_Prev = Miro - Prev")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=None,
                    help="Comma-separated dataset names (default: all)")
    ap.add_argument("--max-batches", type=int, default=20,
                    help="Max batches per run (default: 20)")
    ap.add_argument("--skip-baseline", action="store_true",
                    help="Skip baseline runs (only run MiroFish)")
    args = ap.parse_args()

    if args.datasets:
        datasets = [d.strip() for d in args.datasets.split(",")]
    else:
        datasets = list(DATASET_CONFIGS.keys())

    # Validate
    for d in datasets:
        if d not in DATASET_CONFIGS:
            print(f"Unknown dataset: {d}. Available: {list(DATASET_CONFIGS.keys())}")
            sys.exit(1)
        csv = DATASETS_DIR / DATASET_CONFIGS[d]["csv"]
        if not csv.exists():
            print(f"Dataset file not found: {csv}")
            print("Run: python3 benchmark/download_datasets.py")
            sys.exit(1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {}

    for ds in datasets:
        # Baseline
        if not args.skip_baseline:
            results = run_one(ds, mirofish=False, max_batches=args.max_batches)
            all_results[f"{ds}_baseline"] = results

        # MiroFish
        results = run_one(ds, mirofish=True, max_batches=args.max_batches)
        all_results[f"{ds}_mirofish"] = results

    # Save all results
    summary_path = RESULTS_DIR / "comparison_summary.json"
    summary = {}
    for key, res in all_results.items():
        summary[key] = extract_metrics(res)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print_comparison(all_results)
    print(f"\n  Full results: {summary_path}")


if __name__ == "__main__":
    main()
