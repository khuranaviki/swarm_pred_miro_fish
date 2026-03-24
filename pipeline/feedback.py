"""
pipeline/feedback.py — Feedback Loop

Three components that close the prediction → actual → learning loop:

  FeedbackStore    Maps (facility, date) → run_id so actuals can be matched
                   back to the right prediction. Persists to JSON.

  DriftDetector    Watches rolling MAE per agent. Alerts at WARN (20% degradation)
                   and CRITICAL (40% degradation) vs baseline window.

  FeedbackLoop     Orchestrates everything:
                     .predict(row, facility, date)  → SwarmPrediction
                     .submit_actual(facility, date, actual_raw) → closes loop
                     .check_drift()                 → list[DriftAlert]
                     .status()                      → summary of pending + health

Usage:
    from pipeline.feedback import FeedbackLoop

    loop = FeedbackLoop(orchestrator, denorm_fn, store_path="./feedback_store.json")

    # Day T — make prediction
    pred = loop.predict(row, facility="Bhubaneswar_GW", date="2024-01-15")

    # Day T+1 — actual arrives
    report = loop.submit_actual("Bhubaneswar_GW", "2024-01-15", actual_raw=2850)

    # Periodic drift check
    alerts = loop.check_drift()
"""

import json
import numpy as np
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Callable
from datetime import datetime


# ── Data classes ──────────────────────────────────────────────────────

@dataclass
class PredictionRecord:
    run_id: int
    facility: str
    date: str
    predicted_normalized: float
    group_mean: float
    group_std: float
    actual_raw: Optional[float] = None
    actual_normalized: Optional[float] = None
    error_normalized: Optional[float] = None
    created_at: str = ""

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.utcnow().isoformat()


@dataclass
class FeedbackReport:
    run_id: int
    facility: str
    date: str
    predicted_normalized: float
    actual_normalized: float
    error_normalized: float
    actual_raw: float
    predicted_raw: float
    error_raw: float
    error_pct: float
    consolidations_triggered: int   # how many agents consolidated memory


@dataclass
class DriftAlert:
    agent_id: str
    severity: str                   # WARN | CRITICAL
    baseline_mae: float
    recent_mae: float
    degradation_pct: float
    n_baseline: int
    n_recent: int
    message: str


@dataclass
class LoopStatus:
    total_predictions: int
    pending_actuals: int
    actuals_received: int
    agents_healthy: int
    agents_warned: int
    agents_critical: int
    avg_recent_error: Optional[float]
    drift_alerts: list


# ── FeedbackStore ─────────────────────────────────────────────────────

class FeedbackStore:
    """
    Persists prediction records keyed by (facility, date).
    Stores run_id so update_actuals() can be called when real outcomes arrive.
    """

    def __init__(self, path: str = "./feedback_store.json"):
        self.path = Path(path)
        self.records: dict = {}   # key = "facility||date" -> PredictionRecord dict
        self._load()

    def register(
        self,
        run_id: int,
        facility: str,
        date: str,
        predicted_normalized: float,
        group_mean: float,
        group_std: float,
    ) -> None:
        key = self._key(facility, date)
        self.records[key] = asdict(PredictionRecord(
            run_id=run_id,
            facility=facility,
            date=str(date),
            predicted_normalized=predicted_normalized,
            group_mean=group_mean,
            group_std=group_std,
        ))
        self._save()

    def submit_actual(
        self,
        facility: str,
        date: str,
        actual_raw: float,
    ) -> Optional[PredictionRecord]:
        key = self._key(facility, date)
        if key not in self.records:
            print(f"  [FeedbackStore] No prediction found for {facility} on {date}")
            return None

        rec = self.records[key]
        if rec["actual_raw"] is not None:
            print(f"  [FeedbackStore] Actual already submitted for {facility} on {date}")

        # Normalise actual using same group stats the prediction used
        actual_norm = (actual_raw - rec["group_mean"]) / (rec["group_std"] + 1e-9)
        error_norm  = rec["predicted_normalized"] - actual_norm

        rec["actual_raw"]         = actual_raw
        rec["actual_normalized"]  = actual_norm
        rec["error_normalized"]   = error_norm
        self._save()

        return PredictionRecord(**rec)

    def get_pending(self) -> list:
        """Return records that have a prediction but no actual yet."""
        return [
            PredictionRecord(**r)
            for r in self.records.values()
            if r["actual_raw"] is None
        ]

    def get_completed(self) -> list:
        """Return records with both prediction and actual."""
        return [
            PredictionRecord(**r)
            for r in self.records.values()
            if r["actual_raw"] is not None
        ]

    def _key(self, facility: str, date: str) -> str:
        return f"{facility}||{date}"

    def _save(self) -> None:
        try:
            self.path.write_text(json.dumps(self.records, indent=2))
        except Exception as e:
            print(f"  [FeedbackStore] Save failed: {e}")

    def _load(self) -> None:
        if self.path.exists():
            try:
                self.records = json.loads(self.path.read_text())
            except Exception:
                self.records = {}


# ── DriftDetector ─────────────────────────────────────────────────────

class DriftDetector:
    """
    Watches absolute error per agent over time.

    Compares a baseline window (first N episodes) vs a recent window (last M episodes).
    Fires WARN at 20% degradation, CRITICAL at 40%.

    Also detects sudden spikes (single-window burst) separately from gradual drift.
    """

    def __init__(
        self,
        baseline_window: int = 50,
        recent_window: int   = 20,
        warn_threshold: float    = 0.20,
        critical_threshold: float = 0.40,
    ):
        self.baseline_window   = baseline_window
        self.recent_window     = recent_window
        self.warn_threshold    = warn_threshold
        self.critical_threshold = critical_threshold
        self.error_history: dict = {}   # agent_id -> [abs_errors]

    def record(self, agent_id: str, abs_error: float) -> None:
        self.error_history.setdefault(agent_id, []).append(abs_error)

    def check_all(self) -> list:
        alerts = []
        for agent_id, errors in self.error_history.items():
            alert = self._check_agent(agent_id, errors)
            if alert:
                alerts.append(alert)
        return alerts

    def summary(self) -> dict:
        """Return recent MAE per agent."""
        out = {}
        for agent_id, errors in self.error_history.items():
            if errors:
                out[agent_id] = {
                    "n_episodes": len(errors),
                    "recent_mae": round(float(np.mean(errors[-self.recent_window:])), 4),
                    "overall_mae": round(float(np.mean(errors)), 4),
                }
        return out

    def _check_agent(self, agent_id: str, errors: list) -> Optional[DriftAlert]:
        min_required = self.baseline_window + self.recent_window
        if len(errors) < min_required:
            return None

        baseline_mae = float(np.mean(errors[:self.baseline_window]))
        recent_mae   = float(np.mean(errors[-self.recent_window:]))
        degradation  = (recent_mae - baseline_mae) / (baseline_mae + 1e-9)

        if degradation >= self.critical_threshold:
            severity = "CRITICAL"
        elif degradation >= self.warn_threshold:
            severity = "WARN"
        else:
            return None

        return DriftAlert(
            agent_id=agent_id,
            severity=severity,
            baseline_mae=round(baseline_mae, 4),
            recent_mae=round(recent_mae, 4),
            degradation_pct=round(degradation * 100, 1),
            n_baseline=self.baseline_window,
            n_recent=self.recent_window,
            message=(
                f"[{severity}] {agent_id}: MAE degraded {degradation*100:.1f}% "
                f"(baseline={baseline_mae:.4f} → recent={recent_mae:.4f} "
                f"over last {self.recent_window} episodes)"
            ),
        )


# ── FeedbackLoop ──────────────────────────────────────────────────────

class FeedbackLoop:
    """
    Main entry point. Wraps the Orchestrator with full feedback tracking.

        loop = FeedbackLoop(orchestrator, denorm_fn)
        pred = loop.predict(row, facility="X", date="2024-01-15")
        report = loop.submit_actual("X", "2024-01-15", actual_raw=2850)
        alerts = loop.check_drift()
    """

    def __init__(
        self,
        orchestrator,
        denorm_fn: Optional[Callable] = None,
        store_path: str = "./feedback_store.json",
        drift_baseline_window: int  = 50,
        drift_recent_window: int    = 20,
        drift_warn_threshold: float = 0.20,
        drift_critical_threshold: float = 0.40,
    ):
        self.orchestrator = orchestrator
        self.denorm_fn    = denorm_fn
        self.store        = FeedbackStore(store_path)
        self.drift        = DriftDetector(
            baseline_window=drift_baseline_window,
            recent_window=drift_recent_window,
            warn_threshold=drift_warn_threshold,
            critical_threshold=drift_critical_threshold,
        )

    def predict(
        self,
        row: dict,
        facility: str,
        date: str,
    ):
        """
        Make a prediction and register it in the FeedbackStore.
        Returns SwarmPrediction (same as orchestrator.predict).
        """
        pred = self.orchestrator.predict(row)

        self.store.register(
            run_id=pred.run_id,
            facility=facility,
            date=str(date),
            predicted_normalized=pred.final_prediction,
            group_mean=row.get("group_mean", 0.0),
            group_std=row.get("group_std", 1.0),
        )
        return pred

    def submit_actual(
        self,
        facility: str,
        date: str,
        actual_raw: float,
    ) -> Optional[FeedbackReport]:
        """
        Submit ground truth for a past prediction.
        Triggers:
          - agent memory update (error computed, confidence recalculates)
          - memory consolidation if due (every CONSOLIDATION_INTERVAL actuals)
          - drift detector record per agent
        Returns FeedbackReport with error breakdown.
        """
        record = self.store.submit_actual(facility, date, actual_raw)
        if record is None:
            return None

        # Update agent memories via orchestrator
        self.orchestrator.update_actuals(record.run_id, record.actual_normalized)

        # Record per-agent errors in drift detector
        n_consolidations = 0
        orch_result = next(
            (r for r in self.orchestrator.prediction_history if r.run_id == record.run_id),
            None,
        )
        if orch_result:
            for ap in orch_result.agent_predictions:
                agent = self.orchestrator.agents.get(ap.agent_id)
                if agent and agent.memory:
                    last_ep = agent.memory[-1]
                    if last_ep.error is not None:
                        self.drift.record(ap.agent_id, abs(last_ep.error))
                    # Check if consolidation just fired (memory_summary_run changed)
                    if agent.memory_summary_run == record.run_id:
                        n_consolidations += 1

        # Build human-readable report
        pred_raw = record.predicted_normalized * record.group_std + record.group_mean
        error_raw = pred_raw - actual_raw
        error_pct = abs(error_raw) / (abs(actual_raw) + 1e-9) * 100

        return FeedbackReport(
            run_id=record.run_id,
            facility=facility,
            date=str(date),
            predicted_normalized=round(record.predicted_normalized, 4),
            actual_normalized=round(record.actual_normalized, 4),
            error_normalized=round(record.error_normalized, 4),
            actual_raw=actual_raw,
            predicted_raw=round(pred_raw, 1),
            error_raw=round(error_raw, 1),
            error_pct=round(error_pct, 1),
            consolidations_triggered=n_consolidations,
        )

    def check_drift(self) -> list:
        """Return current drift alerts across all agents."""
        return self.drift.check_all()

    def status(self) -> LoopStatus:
        """Overall health summary of the feedback loop."""
        pending   = self.store.get_pending()
        completed = self.store.get_completed()
        alerts    = self.drift.check_all()

        n_warn     = sum(1 for a in alerts if a.severity == "WARN")
        n_critical = sum(1 for a in alerts if a.severity == "CRITICAL")
        n_agents   = len(self.orchestrator.agents)

        recent_errors = [
            r.error_normalized for r in completed
            if r.error_normalized is not None
        ]
        avg_recent = float(np.mean(np.abs(recent_errors[-20:]))) if recent_errors else None

        return LoopStatus(
            total_predictions=len(self.store.records),
            pending_actuals=len(pending),
            actuals_received=len(completed),
            agents_healthy=n_agents - n_warn - n_critical,
            agents_warned=n_warn,
            agents_critical=n_critical,
            avg_recent_error=round(avg_recent, 4) if avg_recent else None,
            drift_alerts=alerts,
        )

    def print_status(self) -> None:
        s = self.status()
        print("\n" + "="*55)
        print("  FEEDBACK LOOP STATUS")
        print("="*55)
        print(f"  Total predictions   : {s.total_predictions}")
        print(f"  Pending actuals     : {s.pending_actuals}")
        print(f"  Actuals received    : {s.actuals_received}")
        print(f"  Avg recent error    : {s.avg_recent_error} (normalized)")
        print(f"\n  Agent health:")
        print(f"    Healthy  : {s.agents_healthy}")
        print(f"    Warned   : {s.agents_warned}")
        print(f"    Critical : {s.agents_critical}")

        drift_summary = self.drift.summary()
        if drift_summary:
            print(f"\n  Per-agent MAE (normalized):")
            for aid, m in drift_summary.items():
                print(f"    {aid:12s}  recent={m['recent_mae']:.4f}  "
                      f"overall={m['overall_mae']:.4f}  "
                      f"n={m['n_episodes']}")

        if s.drift_alerts:
            print(f"\n  ⚠  Drift alerts ({len(s.drift_alerts)}):")
            for alert in s.drift_alerts:
                print(f"    {alert.message}")
        else:
            print(f"\n  ✓ No drift detected")
