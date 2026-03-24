"""
pipeline/evaluator.py
Runs evaluation on the test set and computes all metrics.

Regression metrics (all problem types):
  MAE, RMSE, R², MAPE, Coverage@10%/20%, error percentiles,
  per-agent breakdown, grade, null_mae, improvement_vs_null

Classification metrics (BINARY_CLASS / MULTI_CLASS only):
  AUC, F1, accuracy, precision, recall, confusion_matrix, roc_curve,
  precision_recall_curve (binary only)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

from .orchestrator import Orchestrator, SwarmPrediction
from .agents import SwarmAgent


# ── Metrics dataclasses ───────────────────────────────────────────────

@dataclass
class AgentEvalResult:
    agent_id: str
    cluster_type: str
    mae: float
    rmse: float
    r2: float
    mape: float
    color: str


@dataclass
class EvalResult:
    # Regression metrics (always present)
    n_test: int
    mae: float
    rmse: float
    r2: float
    mape: float
    coverage_10pct: float
    coverage_20pct: float
    error_percentiles: dict       # P25, P50, P75, P90, P95
    actuals: list
    predictions: list
    errors: list
    per_agent: list               # list[AgentEvalResult]
    grade: str
    null_mae: float               # std(y_test) — naive baseline
    improvement_vs_null: float    # how much better than guessing mean

    # Classification metrics (None unless BINARY_CLASS / MULTI_CLASS)
    target_type: str = "REGRESSION"
    auc: Optional[float] = None
    f1: Optional[float] = None
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    confusion_matrix: Optional[list] = None
    roc_curve: Optional[dict] = None              # {fpr, tpr} (binary, 100 pts)
    precision_recall_curve: Optional[dict] = None  # {precision, recall, ap}

    # ── Classification interpretation fields (populated for BINARY_CLASS/MULTI_CLASS) ──
    positive_class_rate: Optional[float] = None      # proportion of actuals that are 1
    pr_auc_baseline: Optional[float] = None          # random classifier PR-AUC = positive_class_rate
    pr_auc_lift: Optional[float] = None              # pr_auc / pr_auc_baseline
    is_imbalanced: Optional[bool] = None             # True if positive_class_rate < 0.15
    imbalance_ratio: Optional[float] = None          # negatives / positives

    # ── Optimal thresholds ──
    optimal_threshold_f1: Optional[float] = None
    optimal_f1_score: Optional[float] = None         # F1 at optimal_threshold_f1
    optimal_threshold_youden: Optional[float] = None
    optimal_threshold_base_rate: Optional[float] = None  # = positive_class_rate

    # ── Pre-computed threshold sweep (99 points, 0.01→0.99) ──
    threshold_metrics: Optional[dict] = None         # keys: thresholds, tp, fp, tn, fn, precision, recall, f1, accuracy

    # ── Convenience flags ──
    f1_zero_at_half: Optional[bool] = None           # F1==0 at threshold 0.5
    f1_zero_recovery_threshold: Optional[float] = None  # threshold where F1 first becomes > 0


def evaluate(
    orchestrator: Orchestrator,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    verbose: bool = True,
    problem_spec=None,   # optional ProblemSpec — enables classification metrics
) -> EvalResult:
    """
    Run full test set evaluation. Returns EvalResult with all metrics.
    LLM reasoning is disabled during bulk eval for speed.
    """
    predictions = []
    prob_vectors: list = []    # aggregated prob_vector per row (None for regression)
    all_agent_preds: dict = {}

    # Temporarily disable LLM for bulk eval (too slow/costly)
    original_use_llm = orchestrator.use_llm
    orchestrator.use_llm = False

    for i, (_, row) in enumerate(X_test.iterrows()):
        row_dict = row.to_dict()
        result = orchestrator.predict(row_dict)
        predictions.append(result.final_prediction)
        prob_vectors.append(result.prob_vector)

        # Collect per-agent predictions
        for ap in result.agent_predictions:
            all_agent_preds.setdefault(ap.agent_id, []).append(ap.prediction)

        if verbose and (i + 1) % 20 == 0:
            print(f"  Evaluated {i+1}/{len(X_test)} test rows...")

    orchestrator.use_llm = original_use_llm

    actuals = list(y_test)
    predictions = predictions[:len(actuals)]

    # Guard: replace any NaN/inf predictions with the mean of actuals
    _act_mean = float(np.mean([a for a in actuals if np.isfinite(a)] or [0.0]))
    predictions = [p if np.isfinite(p) else _act_mean for p in predictions]
    actuals = [a if np.isfinite(a) else _act_mean for a in actuals]

    errors = [p - a for p, a in zip(predictions, actuals)]
    abs_errors = [abs(e) for e in errors]
    n = len(actuals)

    mae  = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean([e**2 for e in errors])))

    mean_actual = float(np.mean(actuals))
    ss_tot = float(np.sum([(a - mean_actual)**2 for a in actuals]))
    ss_res = float(np.sum([e**2 for e in errors]))
    r2 = float(1.0 - ss_res / (ss_tot + 1e-9))

    mape = float(np.mean([
        abs(e) / abs(a) for e, a in zip(errors, actuals) if abs(a) > 1e-9
    ])) * 100

    c10 = float(sum(
        1 for e, a in zip(abs_errors, actuals)
        if abs(a) > 1e-9 and e / abs(a) < 0.10
    ) / n * 100)

    c20 = float(sum(
        1 for e, a in zip(abs_errors, actuals)
        if abs(a) > 1e-9 and e / abs(a) < 0.20
    ) / n * 100)

    sorted_abs = sorted(abs_errors)
    pct_map = {
        "P25": sorted_abs[max(0, int(0.25 * n) - 1)],
        "P50": sorted_abs[max(0, int(0.50 * n) - 1)],
        "P75": sorted_abs[max(0, int(0.75 * n) - 1)],
        "P90": sorted_abs[max(0, int(0.90 * n) - 1)],
        "P95": sorted_abs[max(0, int(0.95 * n) - 1)],
    }

    # Per-agent metrics
    per_agent = []
    for agent_id, agent_preds in all_agent_preds.items():
        agent_preds = agent_preds[:n]
        if len(agent_preds) < n:
            continue
        agent = orchestrator.agents.get(agent_id)
        if not agent:
            continue
        a_mae  = float(np.mean([abs(p - a) for p, a in zip(agent_preds, actuals)]))
        a_rmse = float(np.sqrt(np.mean([(p-a)**2 for p,a in zip(agent_preds,actuals)])))
        a_ss_res = float(np.sum([(p-a)**2 for p,a in zip(agent_preds,actuals)]))
        a_r2 = float(1.0 - a_ss_res / (ss_tot + 1e-9))
        a_mape = float(np.mean([
            abs(p-a)/abs(a) for p,a in zip(agent_preds,actuals) if abs(a)>1e-9
        ])) * 100
        per_agent.append(AgentEvalResult(
            agent_id=agent_id,
            cluster_type=agent.cluster.agent_type,
            mae=round(a_mae, 4),
            rmse=round(a_rmse, 4),
            r2=round(a_r2, 4),
            mape=round(a_mape, 2),
            color=agent.cluster.color,
        ))

    per_agent.sort(key=lambda x: x.mae)

    null_mae = float(np.std(actuals))
    improvement = float((null_mae - mae) / null_mae * 100) if null_mae > 0 else 0.0

    # Determine target type from problem_spec
    target_type = "REGRESSION"
    if problem_spec is not None:
        target_type = getattr(problem_spec, "target_type", "REGRESSION")

    result = EvalResult(
        n_test=n,
        mae=round(mae, 4),
        rmse=round(rmse, 4),
        r2=round(r2, 4),
        mape=round(mape, 2),
        coverage_10pct=round(c10, 1),
        coverage_20pct=round(c20, 1),
        error_percentiles={k: round(v, 4) for k, v in pct_map.items()},
        actuals=actuals,
        predictions=predictions,
        errors=errors,
        per_agent=per_agent,
        grade="?",  # set after classification metrics below
        null_mae=round(null_mae, 4),
        improvement_vs_null=round(improvement, 1),
        target_type=target_type,
    )

    # Classification metrics (additive — regression metrics kept as proxy)
    if target_type in ("BINARY_CLASS", "MULTI_CLASS"):
        _add_classification_metrics(result, actuals, predictions, prob_vectors)
        _compute_threshold_analysis(result, actuals, predictions)

    result.grade = _grade(r2, mape, auc=result.auc, target_type=target_type)

    if verbose:
        _print_results(result)

    return result


def _add_classification_metrics(
    result: EvalResult,
    actuals: list,
    preds: list,
    prob_vectors: list = None,
) -> None:
    """Compute and attach classification metrics to an EvalResult in-place.

    prob_vectors: list of per-row probability arrays from the swarm ensemble.
        For MULTI_CLASS these are (n_classes,) arrays.
        For BINARY_CLASS these are [p_neg, p_pos] arrays.
        When present they are used for AUC and ROC/PR curve computation;
        this is the correct scoring input vs. scalar class indices.
    """
    try:
        from sklearn.metrics import (
            roc_auc_score, f1_score, accuracy_score, precision_score,
            recall_score, confusion_matrix as sk_cm,
            roc_curve as sk_roc, precision_recall_curve as sk_prc,
            average_precision_score,
        )
    except ImportError:
        return

    y_true = np.array(actuals)
    y_cls  = np.array(preds)   # class index predictions (argmax)

    classes = sorted(set(int(round(v)) for v in y_true))
    is_binary = (len(classes) == 2)

    # Build probability score array for AUC/curves from prob_vectors when available.
    # - Binary: y_score_auc is 1D (probability of positive class)
    # - Multiclass: y_score_auc is 2D (n_samples × n_classes) for OvR AUC
    y_score_auc = None
    if prob_vectors and any(p is not None for p in prob_vectors):
        # Fill missing rows (None) with uniform probability
        n_cls_detected = next(len(p) for p in prob_vectors if p is not None)
        filled = []
        uniform = [1.0 / n_cls_detected] * n_cls_detected
        for pv in prob_vectors:
            filled.append(pv if pv is not None else uniform)
        prob_mat = np.array(filled, dtype=np.float64)   # (n_samples, n_cls)
        if is_binary:
            y_score_auc = prob_mat[:, 1]  # probability of positive class
        else:
            y_score_auc = prob_mat        # full probability matrix for OvR

    # Fall back to scalar predictions when no prob vectors (regression fallback)
    y_score_binary = y_score_auc if (is_binary and y_score_auc is not None) else np.array(preds)
    y_score_binary = np.where(np.isfinite(y_score_binary), y_score_binary, 0.5)

    # Threshold predictions for class-label metrics
    if is_binary:
        y_pred = (y_score_binary > 0.5).astype(int)
    else:
        # Use argmax of prob matrix when available, else round class index
        y_pred = np.argmax(y_score_auc, axis=1).astype(int) if (y_score_auc is not None and y_score_auc.ndim == 2) else np.round(y_cls).astype(int)

    try:
        result.accuracy = round(float(accuracy_score(y_true, y_pred)), 4)
    except Exception:
        pass

    try:
        avg = "binary" if is_binary else "macro"
        result.f1        = round(float(f1_score(y_true, y_pred, average=avg, zero_division=0)), 4)
        result.precision = round(float(precision_score(y_true, y_pred, average=avg, zero_division=0)), 4)
        result.recall    = round(float(recall_score(y_true, y_pred, average=avg, zero_division=0)), 4)
    except Exception:
        pass

    try:
        if is_binary:
            result.auc = round(float(roc_auc_score(y_true, y_score_binary)), 4)
        elif y_score_auc is not None and y_score_auc.ndim == 2:
            result.auc = round(float(roc_auc_score(y_true, y_score_auc, multi_class="ovr", average="macro")), 4)
        # If no prob vectors for multiclass, AUC cannot be computed from class indices
    except Exception:
        pass

    try:
        result.confusion_matrix = sk_cm(y_true, y_pred).tolist()
    except Exception:
        pass

    if is_binary:
        try:
            fpr, tpr, _ = sk_roc(y_true, y_score_binary)
            idx = np.linspace(0, len(fpr) - 1, min(100, len(fpr)), dtype=int)
            result.roc_curve = {
                "fpr": [round(float(v), 4) for v in fpr[idx]],
                "tpr": [round(float(v), 4) for v in tpr[idx]],
            }
        except Exception:
            pass

        try:
            prec_arr, rec_arr, _ = sk_prc(y_true, y_score_binary)
            ap = float(average_precision_score(y_true, y_score_binary))
            idx = np.linspace(0, len(prec_arr) - 1, min(100, len(prec_arr)), dtype=int)
            result.precision_recall_curve = {
                "precision": [round(float(v), 4) for v in prec_arr[idx]],
                "recall":    [round(float(v), 4) for v in rec_arr[idx]],
                "ap":        round(ap, 4),
            }
        except Exception:
            pass


def _compute_threshold_analysis(result: EvalResult, actuals: list, scores: list) -> None:
    """Compute full threshold sweep and optimal thresholds. Modifies result in-place."""
    y_true = [int(round(a)) for a in actuals]
    n = len(y_true)
    total_pos = sum(y_true)
    total_neg = n - total_pos
    if total_pos == 0 or total_neg == 0:
        return

    pos_rate = total_pos / n
    result.positive_class_rate = round(pos_rate, 6)
    result.pr_auc_baseline = round(pos_rate, 6)
    result.optimal_threshold_base_rate = round(pos_rate, 4)
    result.is_imbalanced = pos_rate < 0.15
    result.imbalance_ratio = round(total_neg / total_pos, 2)

    if result.auc is not None and pos_rate > 0:
        pr_auc = result.precision_recall_curve["ap"] if result.precision_recall_curve else None
        if pr_auc is not None:
            result.pr_auc_lift = round(pr_auc / pos_rate, 2)

    # Sweep 99 thresholds — fully vectorised (shape: 99 × n)
    thresholds = [round(i / 100, 2) for i in range(1, 100)]
    y_arr = np.array(y_true, dtype=np.int8)          # (n,)
    s_arr = np.array(scores,  dtype=np.float32)       # (n,)
    t_arr = np.array(thresholds, dtype=np.float32)    # (99,)

    # preds[i, j] = 1 if scores[j] >= threshold[i], shape (99, n)
    preds = (s_arr[np.newaxis, :] >= t_arr[:, np.newaxis]).astype(np.int8)

    pos = y_arr == 1   # (n,)
    neg = ~pos

    tps_arr = preds[:,  pos].sum(axis=1)   # TP per threshold
    fps_arr = preds[:,  neg].sum(axis=1)   # FP per threshold
    fns_arr = (~preds.astype(bool))[:, pos].sum(axis=1)  # FN
    tns_arr = (~preds.astype(bool))[:, neg].sum(axis=1)  # TN

    denom_p  = np.maximum(tps_arr + fps_arr, 1)
    denom_r  = np.maximum(tps_arr + fns_arr, 1)
    prec_arr = np.where(tps_arr + fps_arr > 0, tps_arr / denom_p, 0.0)
    rec_arr  = np.where(tps_arr + fns_arr > 0, tps_arr / denom_r, 0.0)
    denom_f  = np.maximum(prec_arr + rec_arr, 1e-9)
    f1_arr   = np.where(prec_arr + rec_arr > 0,
                        2 * prec_arr * rec_arr / denom_f, 0.0)
    acc_arr  = (tps_arr + tns_arr) / n

    tps        = tps_arr.tolist()
    fps        = fps_arr.tolist()
    tns        = tns_arr.tolist()
    fns        = fns_arr.tolist()
    precisions = [round(float(v), 4) for v in prec_arr]
    recalls    = [round(float(v), 4) for v in rec_arr]
    f1s        = [round(float(v), 4) for v in f1_arr]
    accuracies = [round(float(v), 4) for v in acc_arr]

    result.threshold_metrics = {
        "thresholds":  thresholds,
        "tp":          tps,  "fp": fps,  "tn": tns,  "fn": fns,
        "precision":   precisions,
        "recall":      recalls,
        "f1":          f1s,
        "accuracy":    accuracies,
    }

    # Optimal: max F1
    best_f1_idx = max(range(len(f1s)), key=lambda i: f1s[i])
    result.optimal_threshold_f1 = thresholds[best_f1_idx]
    result.optimal_f1_score = f1s[best_f1_idx]

    # Optimal: max Youden J = recall + specificity - 1
    youden_scores = [
        recalls[i] + (tns[i] / (tns[i] + fps[i]) if (tns[i] + fps[i]) > 0 else 0) - 1
        for i in range(len(thresholds))
    ]
    best_youden_idx = max(range(len(youden_scores)), key=lambda i: youden_scores[i])
    result.optimal_threshold_youden = thresholds[best_youden_idx]

    # F1=0 at 0.5 flag + recovery threshold
    idx_half = thresholds.index(0.50) if 0.50 in thresholds else 49
    result.f1_zero_at_half = f1s[idx_half] == 0.0
    result.f1_zero_recovery_threshold = None
    for i, f1 in enumerate(f1s):
        if f1 > 0:
            result.f1_zero_recovery_threshold = thresholds[i]
            break


def _grade(r2: float, mape: float, auc: float = None, target_type: str = "REGRESSION") -> str:
    if target_type in ("BINARY_CLASS", "MULTI_CLASS") and auc is not None:
        if auc > 0.90: return "A"
        if auc > 0.80: return "B"
        if auc > 0.70: return "C"
        if auc > 0.60: return "D"
        return "F"
    if r2 > 0.95 and mape < 5:  return "A"
    if r2 > 0.85 and mape < 10: return "B"
    if r2 > 0.70 and mape < 20: return "C"
    if r2 > 0.50:               return "D"
    return "F"


def _print_results(r: EvalResult) -> None:
    print(f"\n{'='*50}")
    print(f"  EVALUATION RESULTS  [Grade: {r.grade}]")
    print(f"{'='*50}")
    print(f"  Test samples:   {r.n_test}")
    print(f"  MAE:            {r.mae:.4f}")
    print(f"  RMSE:           {r.rmse:.4f}")
    print(f"  R²:             {r.r2:.4f}")
    print(f"  MAPE:           {r.mape:.2f}%")
    print(f"  Coverage@10%:   {r.coverage_10pct:.1f}%")
    print(f"  Coverage@20%:   {r.coverage_20pct:.1f}%")
    print(f"  Null MAE:       {r.null_mae:.4f}  (predict mean baseline)")
    print(f"  Improvement:    {r.improvement_vs_null:.1f}% better than null")
    if r.target_type in ("BINARY_CLASS", "MULTI_CLASS"):
        print(f"\n  Classification metrics:")
        if r.auc is not None:       print(f"    AUC:          {r.auc:.4f}")
        if r.accuracy is not None:  print(f"    Accuracy:     {r.accuracy:.4f}")
        if r.f1 is not None:        print(f"    F1:           {r.f1:.4f}")
        if r.precision is not None: print(f"    Precision:    {r.precision:.4f}")
        if r.recall is not None:    print(f"    Recall:       {r.recall:.4f}")
        if r.confusion_matrix:      print(f"    Confusion:    {r.confusion_matrix}")
    print(f"\n  Error percentiles:")
    for k, v in r.error_percentiles.items():
        print(f"    {k}: {v:.4f}")
    print(f"\n  Per-agent MAE:")
    for a in r.per_agent:
        print(f"    {a.agent_id} [{a.cluster_type}]: MAE={a.mae:.4f}  R²={a.r2:.4f}")
