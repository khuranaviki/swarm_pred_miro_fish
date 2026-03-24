"""
benchmark/lgb_baseline.py — Run a single LightGBM model on any CSV dataset.

Returns AUC (classification) or R² (regression) for both default and
50-iter Optuna-tuned configurations.

Usage:
    python3 lgb_baseline.py --input datasets/telco_churn.csv --target Churn
    python3 lgb_baseline.py --input datasets/california_housing.csv --target MedHouseVal --task regression
"""

import argparse, json, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, r2_score, mean_absolute_error, accuracy_score, f1_score


def load_and_prep(path, target_col):
    df = pd.read_csv(path)
    assert target_col in df.columns, f"Target '{target_col}' not in {list(df.columns)[:10]}"

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Encode categoricals
    for col in X.select_dtypes(include=["object", "category"]).columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    # Detect task
    n_unique = y.nunique()
    if n_unique == 2:
        task = "binary"
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y.astype(str)), name=target_col)
    elif 2 < n_unique <= 20 and y.dtype in (int, "int64", "int32", "object"):
        task = "multiclass"
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y.astype(str)), name=target_col)
    else:
        task = "regression"

    return X, y, task


def run_lgb(X_tr, y_tr, X_val, y_val, params, task, n_classes=None):
    p = dict(params)
    if task == "binary":
        p.update({"objective": "binary", "metric": "auc", "verbose": -1})
        if y_tr.sum() > 0 and (len(y_tr) - y_tr.sum()) > y_tr.sum():
            p["scale_pos_weight"] = (len(y_tr) - y_tr.sum()) / y_tr.sum()
    elif task == "multiclass":
        p.update({"objective": "multiclass", "metric": "multi_logloss",
                  "num_class": n_classes, "verbose": -1})
    else:
        p.update({"objective": "regression", "metric": "rmse", "verbose": -1})

    ds_tr  = lgb.Dataset(X_tr, label=y_tr)
    ds_val = lgb.Dataset(X_val, label=y_val, reference=ds_tr)
    model  = lgb.train(p, ds_tr, num_boost_round=300,
                       valid_sets=[ds_val],
                       callbacks=[lgb.early_stopping(30, verbose=False),
                                  lgb.log_evaluation(-1)])

    preds = model.predict(X_val)
    if task == "binary":
        metric = float(roc_auc_score(y_val, preds))
        name   = "auc"
    elif task == "multiclass":
        pred_cls = np.argmax(preds, axis=1)
        metric   = float(accuracy_score(y_val, pred_cls))
        name     = "accuracy"
    else:
        metric = float(r2_score(y_val, preds))
        name   = "r2"
    return metric, name, model


def tune_lgb(X_tr, y_tr, X_val, y_val, task, n_classes, n_trials=50):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            "learning_rate":   trial.suggest_float("lr", 0.01, 0.3, log=True),
            "num_leaves":      trial.suggest_int("num_leaves", 20, 300),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":       trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda":      trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        }
        m, _, _ = run_lgb(X_tr, y_tr, X_val, y_val, params, task, n_classes)
        return m

    direction = "maximize"
    study = optuna.create_study(direction=direction)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_metric, name, _ = run_lgb(X_tr, y_tr, X_val, y_val,
                                    study.best_params, task, n_classes)
    return float(best_metric), name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",   required=True)
    ap.add_argument("--target",  required=True)
    ap.add_argument("--tune",    action="store_true", help="Also run Optuna tuning (50 trials)")
    ap.add_argument("--out",     default=None, help="Write JSON result to file")
    args = ap.parse_args()

    X, y, task = load_and_prep(args.input, args.target)
    n_classes  = int(y.nunique()) if task == "multiclass" else None

    # Random stratified split for cross-sectional; sequential for time-series
    # Use random split by default (correct for most benchmark datasets)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=(y if task in ("binary", "multiclass") else None)
    )

    print(f"\nLGB Baseline: {args.input} | target={args.target} | task={task}")
    print(f"  Train: {len(X_tr)} rows  Val: {len(X_val)} rows")

    t0 = time.time()
    default_params = {"learning_rate": 0.05, "num_leaves": 63, "verbose": -1}
    default_metric, metric_name, _ = run_lgb(X_tr, y_tr, X_val, y_val,
                                              default_params, task, n_classes)
    t_default = time.time() - t0
    print(f"  LGB-default  {metric_name}={default_metric:.4f}  ({t_default:.1f}s)")

    tuned_metric = None
    if args.tune:
        t1 = time.time()
        tuned_metric, _ = tune_lgb(X_tr, y_tr, X_val, y_val, task, n_classes)
        t_tuned = time.time() - t1
        print(f"  LGB-tuned    {metric_name}={tuned_metric:.4f}  ({t_tuned:.1f}s)")

    result = {
        "input":         args.input,
        "target":        args.target,
        "task":          task,
        "metric_name":   metric_name,
        "lgb_default":   round(default_metric, 4),
        "lgb_tuned":     round(tuned_metric, 4) if tuned_metric else None,
        "n_train":       len(X_tr),
        "n_val":         len(X_val),
        "n_features":    X.shape[1],
    }
    print(f"\n{json.dumps(result, indent=2)}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"  Saved → {args.out}")


if __name__ == "__main__":
    main()
