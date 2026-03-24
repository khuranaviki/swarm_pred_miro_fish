"""
pipeline/orchestrator.py

The Orchestrator is the brain of the swarm:
1. Routes each input row to the correct agent's feature slice
2. Runs the AnomalyEngine (CRPS-based, unsupervised)
3. Runs the prediction market (confidence-weighted consensus)
4. Updates agent memory with actuals when available
5. Triggers memory consolidation (semantic pattern extraction)
"""

import json
import math
import numpy as np
import pandas as pd
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from openai import OpenAI

from .clusterer import ClusterResult
from .agents import SwarmAgent, AgentPrediction, predict_with_agent, update_agent_memory
from .debate import run_debate, apply_debate_weights
from .dual_env import run_dual_env_validation, apply_robustness_penalties
from .graph_memory import SwarmKnowledgeGraph, GraphEpisode


# ── CRPS Anomaly Engine ──────────────────────────────────────────────

@dataclass
class AnomalyReport:
    ood_score: float            # 0=normal, 1=very OOD
    predicted_spread: float     # how much disagreement we expect
    actual_spread: float        # how much agents actually disagreed
    crps_score: float           # calibration quality 0..1
    influence_weight: float     # EWMA(CRPS) — how much to trust the multiplier
    confidence_multiplier: float  # what to apply to swarm conf
    role: str                   # MONITOR | FLAG | REDUCE | VETO
    alert: bool
    llm_note: Optional[str] = None  # LLM reasoning for anomalous cases


class AnomalyEngine:
    def __init__(self, ewma_alpha: float = 0.15):
        self.alpha = ewma_alpha
        self.influence_weight: float = 0.50
        self.crps_history: list = []
        self.episode_features: list = []   # for OOD reference distribution

        # Auto-calibration state
        self.spread_history: list = []          # rolling absolute spreads (no mean-norm)
        self.veto_threshold: float = 0.30       # auto-adjusts based on observed distribution
        self.ood_divisor: float = 3.0           # auto-adjusts so ~50% of seen data is "normal"
        self._calibration_interval: int = 20   # recalibrate every N predictions
        self._total_scored: int = 0

    def score(
        self,
        feature_row: dict,
        agent_predictions: list,
        baseline_spread: Optional[float] = None,
        llm_client=None,
    ) -> AnomalyReport:
        self._total_scored += 1

        # 1. OOD score via Mahalanobis-style distance from seen distribution
        ood = self._ood_score(feature_row)

        # 2. Predicted spread (how wide do we expect agents to disagree?)
        bs = baseline_spread or 0.10
        predicted_spread = 0.05 + ood * 0.35

        # 3. Actual spread — ABSOLUTE max deviation (not divided by mean).
        #    The old code divided by abs(mean_p) which explodes for z-scored targets
        #    near zero, causing VETO on every prediction with normalized targets.
        if len(agent_predictions) > 1:
            pred_arr = np.array(agent_predictions)
            mean_p = float(pred_arr.mean())
            actual_spread = float(np.max(np.abs(pred_arr - mean_p)))
        else:
            mean_p = float(agent_predictions[0]) if agent_predictions else 0.0
            actual_spread = 0.0

        # Track spread history for auto-calibration
        self.spread_history.append(actual_spread)
        if len(self.spread_history) > 200:
            self.spread_history = self.spread_history[-200:]

        # 4. CRPS score
        crps = self._crps_score(predicted_spread, actual_spread)
        self.crps_history.append(crps)
        self.influence_weight = self.influence_weight * (1 - self.alpha) + crps * self.alpha

        # 5. Confidence multiplier
        spread_ratio = predicted_spread / (bs + 1e-9)
        raw_mult = 1.0 - ood * 0.4 - max(0, spread_ratio - 1.0) * 0.3
        mult = float(np.clip(raw_mult, 0.60, 1.20))

        # 6. Role — uses auto-calibrated VETO threshold
        role = "MONITOR"
        alert = False
        if ood > 0.65:
            role = "FLAG"
            alert = True
        if mult < 0.85:
            role = "FLAG+REDUCE" if role == "FLAG" else "REDUCE"
        if actual_spread > self.veto_threshold:
            role = "VETO"

        # 7. LLM reasoning for anomalous cases (optional)
        llm_note = None
        if llm_client and role in ("FLAG", "FLAG+REDUCE", "VETO") and len(self.episode_features) >= 5:
            llm_note = self._llm_reason(feature_row, agent_predictions, ood, actual_spread, role, llm_client)

        # 8. Auto-calibrate thresholds periodically
        if self._total_scored % self._calibration_interval == 0 and len(self.spread_history) >= 20:
            self._auto_calibrate()

        # Store for future OOD reference
        self.episode_features.append(feature_row)
        if len(self.episode_features) > 200:
            self.episode_features = self.episode_features[-200:]

        return AnomalyReport(
            ood_score=round(ood, 4),
            predicted_spread=round(predicted_spread, 4),
            actual_spread=round(actual_spread, 4),
            crps_score=round(crps, 4),
            influence_weight=round(self.influence_weight, 4),
            confidence_multiplier=round(mult, 4),
            role=role,
            alert=alert,
            llm_note=llm_note,
        )

    def _auto_calibrate(self) -> None:
        """
        Adjust VETO threshold and OOD divisor based on observed distributions.

        VETO threshold: set to 90th percentile of recent absolute spreads, so only
        the top 10% most-disagreeing predictions trigger VETO.
        Clamped to [0.20, 2.0].

        OOD divisor: calibrate so that the median Mahalanobis distance among seen
        feature vectors maps to OOD score ~0.33 (clearly in-distribution).
        """
        recent = self.spread_history[-100:]
        new_veto = float(np.percentile(recent, 90))
        new_veto = float(np.clip(new_veto, 0.20, 2.0))
        self.veto_threshold = new_veto

        if len(self.episode_features) >= 10:
            keys = list(self.episode_features[0].keys())
            hist = np.array([[ep.get(k, 0.0) for k in keys] for ep in self.episode_features])
            means = hist.mean(axis=0)
            stds = hist.std(axis=0) + 1e-9
            mahals = []
            for ep in self.episode_features[-50:]:
                z = np.array([(ep.get(k, 0.0) - means[i]) / stds[i] for i, k in enumerate(keys)])
                mahals.append(float(np.sqrt(np.mean(z ** 2))))
            median_mahal = float(np.median(mahals))
            if median_mahal > 0.1:
                self.ood_divisor = float(np.clip(median_mahal / 0.33, 1.5, 8.0))

    def _llm_reason(
        self,
        feature_row: dict,
        agent_predictions: list,
        ood: float,
        actual_spread: float,
        role: str,
        llm_client,
    ) -> Optional[str]:
        """Ask LLM to explain why this input is anomalous and whether to trust the swarm."""
        try:
            top_features = sorted(feature_row.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
            feat_str = ", ".join(f"{k}={v:.3f}" for k, v in top_features)
            pred_str = ", ".join(f"{p:.3f}" for p in agent_predictions)
            prompt = (
                f"You are an anomaly reasoning agent in a prediction swarm.\n\n"
                f"Anomaly report:\n"
                f"  Role: {role}\n"
                f"  OOD score: {ood:.3f} (0=normal, 1=very out-of-distribution)\n"
                f"  Agent disagreement (spread): {actual_spread:.3f}\n"
                f"  Agent predictions: [{pred_str}]\n"
                f"  Top input features: {feat_str}\n\n"
                f"In 2 sentences: (1) Why might this input be anomalous or cause agent "
                f"disagreement? (2) Should the swarm prediction be trusted or treated with "
                f"caution, and why? Be specific to the feature values shown."
            )
            response = llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=120,
                temperature=0.2,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            return None

    def _ood_score(self, row: dict) -> float:
        if len(self.episode_features) < 5:
            return 0.20
        keys = list(row.keys())
        hist = np.array([[ep.get(k, 0.0) for k in keys] for ep in self.episode_features])
        means = hist.mean(axis=0)
        stds = hist.std(axis=0) + 1e-9
        z = np.array([(row.get(k, 0.0) - means[i]) / stds[i] for i, k in enumerate(keys)])
        mahal = float(np.sqrt(np.mean(z ** 2)))
        return float(np.clip(mahal / self.ood_divisor, 0, 1))

    @staticmethod
    def _crps_score(predicted_spread: float, actual_spread: float) -> float:
        """Gaussian CRPS approximation — fully unsupervised."""
        sigma = max(predicted_spread, 0.001)
        z = actual_spread / sigma
        # Standard normal PDF and CDF
        phi = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
        Phi = 0.5 * (1 + math.erf(z / math.sqrt(2)))
        crps_raw = sigma * (z * (2 * Phi - 1) + 2 * phi - 1 / math.sqrt(math.pi))
        return float(np.clip(1.0 - crps_raw / 0.5, 0, 1))


# ── Prediction Market ────────────────────────────────────────────────

@dataclass
class SwarmPrediction:
    final_prediction: float
    raw_swarm_confidence: float
    adjusted_confidence: float
    agent_predictions: list[AgentPrediction]
    anomaly: AnomalyReport
    converged: bool
    consensus_spread: float
    run_id: int
    prob_vector: Optional[list] = None   # confidence-weighted mean of agent prob_vectors


def run_prediction_market(
    agent_predictions: list[AgentPrediction],
    anomaly: AnomalyReport,
    convergence_threshold: float = 0.10,
) -> tuple[float, float, float, bool]:
    """
    Weighted average prediction using confidence as weight.
    Anomaly multiplier applied to final confidence.
    Returns (prediction, raw_conf, adj_conf, converged).
    """
    if not agent_predictions:
        return 0.0, 0.0, 0.0, False

    total_weight = sum(p.confidence for p in agent_predictions)
    if total_weight < 1e-9:
        total_weight = 1.0

    weighted_pred = sum(
        p.prediction * p.confidence for p in agent_predictions
    ) / total_weight

    raw_conf = float(np.mean([p.confidence for p in agent_predictions]))
    adj_conf = float(np.clip(raw_conf * anomaly.confidence_multiplier, 0, 0.99))

    # Convergence: max deviation from consensus
    spreads = [
        abs(p.prediction - weighted_pred) / (abs(weighted_pred) + 1e-9)
        for p in agent_predictions
    ]
    consensus_spread = float(max(spreads)) if spreads else 0.0
    converged = consensus_spread <= convergence_threshold and anomaly.role != "VETO"

    return float(weighted_pred), raw_conf, adj_conf, converged, consensus_spread


# ── Orchestrator Memory ───────────────────────────────────────────────

@dataclass
class BatchLesson:
    """One lesson generated by the LLM after a training batch completes."""
    batch_num:   int
    regime:      str     # e.g. "volatile.early.balanced"
    n_rows:      int
    best_agent:  str
    worst_agent: str
    val_mae:     float
    val_r2:      float
    lesson_text: str


@dataclass
class ConsensusEpisode:
    """One completed prediction cycle recorded by OrchestratorMemory."""
    run_id: int
    context_bucket: str              # e.g. "high.volatile.weekday"
    agent_predictions: dict          # {agent_id: prediction}
    consensus: float
    ood_score: float
    actual: Optional[float] = None
    closest_agent: Optional[str] = None
    error: Optional[float] = None    # consensus - actual


def _bucket_context(row: dict) -> str:
    """
    Map a feature row to a compact context label used as a trust-adjustment key.

    Dimensions:
      volume   — group_mean quartile:  low (<50) | mid (<200) | high (≥200)
      spread   — group_cv tier:        stable (<0.3) | volatile (≥0.3)
      time     — day_of_week:          weekday (0-4) | weekend (5-6)
    Yields 12 buckets total.
    """
    gm  = float(row.get("group_mean", 0))
    cv  = float(row.get("group_cv",   0))
    dow = int(row.get("day_of_week",  0))

    vol   = "low" if gm < 50 else ("mid" if gm < 200 else "high")
    spread = "volatile" if cv >= 0.3 else "stable"
    time  = "weekend" if dow >= 5 else "weekday"
    return f"{vol}.{spread}.{time}"


class OrchestratorMemory:
    """
    Persistent memory for the Orchestrator's prediction market.

    What it learns
    ──────────────
    For each context bucket (volume tier × variability × day-type) it tracks
    which agents have historically been closest to actuals.  Every
    `consolidation_interval` actuals it recomputes per-bucket trust multipliers
    (statistically) and asks an LLM to narrate the patterns.

    How predictions improve
    ───────────────────────
    Before the prediction market runs, the Orchestrator calls
    `get_trust_multipliers(bucket)` and scales each agent's confidence up or
    down (±50%, clamped).  This turns a static weighted average into a
    context-aware mixture-of-experts that adapts in production.

    Persistence
    ───────────
    Only `trust_adjustments` and `trust_narrative` are persisted to disk
    (the expensive learned knowledge).  Raw episodes are in-memory only.
    """

    def __init__(
        self,
        consolidation_interval: int = 20,
        max_episodes: int = 500,
        persist_path: Optional[str] = None,
        llm_client=None,
    ):
        self.consolidation_interval = consolidation_interval
        self.max_episodes           = max_episodes
        self.persist_path           = Path(persist_path) if persist_path else None
        self.llm_client             = llm_client

        self.episodes: list  = []
        self._actuals_received: int = 0

        # Learned trust adjustments: {bucket: {agent_id: multiplier}}
        # multiplier > 1.0 → trust more; < 1.0 → trust less
        self.trust_adjustments: dict = {}
        self.trust_narrative: str    = ""

        # Batch training lessons (accumulated across training runs)
        self.batch_lessons: list = []   # list[BatchLesson], capped at 500

        if self.persist_path and self.persist_path.exists():
            self._load()

    # ── Public API ────────────────────────────────────────────────────

    def record_prediction(
        self,
        run_id: int,
        row: dict,
        agent_predictions: dict,
        consensus: float,
        ood_score: float,
    ) -> str:
        """Record a new prediction. Returns the context bucket label."""
        bucket = _bucket_context(row)
        ep = ConsensusEpisode(
            run_id=run_id,
            context_bucket=bucket,
            agent_predictions=dict(agent_predictions),
            consensus=consensus,
            ood_score=ood_score,
        )
        self.episodes.append(ep)
        if len(self.episodes) > self.max_episodes:
            self.episodes = self.episodes[-self.max_episodes:]
        return bucket

    def record_actual(self, run_id: int, actual: float) -> None:
        """Fill in the actual value for a past prediction and trigger consolidation."""
        for ep in reversed(self.episodes):
            if ep.run_id == run_id:
                ep.actual = actual
                ep.error  = ep.consensus - actual
                if ep.agent_predictions:
                    ep.closest_agent = min(
                        ep.agent_predictions.items(),
                        key=lambda kv: abs(kv[1] - actual),
                    )[0]
                break

        self._actuals_received += 1
        if self._actuals_received % self.consolidation_interval == 0:
            self._consolidate()

    def get_trust_multipliers(self, bucket: str) -> dict:
        """Return {agent_id: multiplier} for this context bucket."""
        return self.trust_adjustments.get(bucket, {})

    def record_batch_lesson(
        self,
        batch_num: int,
        regime: str,
        n_rows: int,
        best_agent: str,
        worst_agent: str,
        val_mae: float,
        val_r2: float,
        lesson_text: str,
    ) -> None:
        """Store a training-time batch lesson for future inference context."""
        lesson = BatchLesson(
            batch_num=batch_num,
            regime=regime,
            n_rows=n_rows,
            best_agent=best_agent,
            worst_agent=worst_agent,
            val_mae=val_mae,
            val_r2=val_r2,
            lesson_text=lesson_text,
        )
        self.batch_lessons.append(lesson)
        if len(self.batch_lessons) > 500:
            self.batch_lessons = self.batch_lessons[-500:]
        self._save()

    def get_lessons_for_regime(self, regime: str, max_lessons: int = 3) -> list:
        """
        Return the most recent BatchLessons that match this regime label.
        Partial match: 'volatile' matches 'volatile.early.balanced'.
        Used at inference time to inject training context into LLM reasoning.
        """
        regime_parts = set(regime.split("."))
        matching = [
            l for l in self.batch_lessons
            if regime_parts & set(l.regime.split("."))
        ]
        return matching[-max_lessons:] if matching else []

    # ── Consolidation ─────────────────────────────────────────────────

    def _consolidate(self) -> None:
        """
        Recompute trust multipliers from completed episodes.

        For each context bucket and each agent, compute average absolute error.
        The best agent (lowest MAE) in a bucket gets multiplier 1.4;
        the worst gets 0.6; others scale linearly between.
        """
        completed = [e for e in self.episodes if e.actual is not None]
        if len(completed) < 10:
            return

        # Aggregate per bucket → per agent → list of abs errors
        bucket_agent_errors: dict = defaultdict(lambda: defaultdict(list))
        for ep in completed[-100:]:
            for aid, pred in ep.agent_predictions.items():
                bucket_agent_errors[ep.context_bucket][aid].append(
                    abs(pred - ep.actual)
                )

        new_adjustments: dict = {}
        for bucket, agent_errors in bucket_agent_errors.items():
            if len(agent_errors) < 2:
                continue
            avg_err = {
                aid: float(np.mean(errs))
                for aid, errs in agent_errors.items()
                if len(errs) >= 3          # need at least 3 data points
            }
            if len(avg_err) < 2:
                continue

            min_err = min(avg_err.values()) + 1e-9
            max_err = max(avg_err.values()) + 1e-9
            err_range = max_err - min_err + 1e-9

            multipliers = {}
            for aid, err in avg_err.items():
                # Linear scale: best → 1.4, worst → 0.6
                norm = (err - min_err) / err_range          # 0=best, 1=worst
                multipliers[aid] = round(float(1.4 - 0.8 * norm), 3)

            new_adjustments[bucket] = multipliers

        self.trust_adjustments = new_adjustments
        self._save()

        if self.llm_client:
            self._llm_narrate(completed[-50:], new_adjustments)

    def _llm_narrate(self, episodes: list, adjustments: dict) -> None:
        """Ask LLM to explain the trust adjustment patterns in plain language."""
        bucket_lines = []
        for bucket, mults in adjustments.items():
            top = sorted(mults.items(), key=lambda x: -x[1])
            top_str = ", ".join(f"{a}:{m:.2f}" for a, m in top[:3])
            bucket_lines.append(f"  {bucket}: {top_str}")

        # Closest-agent frequency
        from collections import Counter
        closest_freq = Counter(e.closest_agent for e in episodes if e.closest_agent)
        freq_str = ", ".join(f"{a}:{n}" for a, n in closest_freq.most_common(4))

        prompt = (
            "You are the memory narrator for a shipment prediction swarm.\n\n"
            f"Closest-agent frequency (last {len(episodes)} actuals): {freq_str}\n\n"
            "Learned trust multipliers by context bucket (format: vol.spread.time):\n"
            + "\n".join(bucket_lines)
            + "\n\n"
            "In 3 bullet points, explain: which agents are most reliable and in what "
            "contexts, any surprising patterns, and one actionable suggestion to improve "
            "the swarm. Be specific about bucket names and agent IDs."
        )
        try:
            resp = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.3,
            )
            self.trust_narrative = resp.choices[0].message.content.strip()
            self._save()
        except Exception:
            pass

    # ── Persistence ───────────────────────────────────────────────────

    def _save(self) -> None:
        if not self.persist_path:
            return
        try:
            data = {
                "trust_adjustments": self.trust_adjustments,
                "trust_narrative":   self.trust_narrative,
                "actuals_received":  self._actuals_received,
                "batch_lessons": [
                    {k: v for k, v in vars(l).items()}
                    for l in self.batch_lessons[-200:]   # persist last 200
                ],
            }
            self.persist_path.write_text(json.dumps(data, indent=2))
        except Exception:
            pass

    def _load(self) -> None:
        try:
            data = json.loads(self.persist_path.read_text())
            self.trust_adjustments = data.get("trust_adjustments", {})
            self.trust_narrative   = data.get("trust_narrative", "")
            self._actuals_received = data.get("actuals_received", 0)
            self.batch_lessons = [
                BatchLesson(**{
                    k: v for k, v in l.items()
                    if k in BatchLesson.__dataclass_fields__
                })
                for l in data.get("batch_lessons", [])
            ]
        except Exception:
            pass

    def summary(self) -> str:
        n_buckets = len(self.trust_adjustments)
        n_ep      = len(self.episodes)
        n_done    = sum(1 for e in self.episodes if e.actual is not None)
        return (
            f"OrchestratorMemory: {n_ep} episodes ({n_done} with actuals), "
            f"{n_buckets} context buckets calibrated, "
            f"{self._actuals_received} actuals received"
        )


# ── Orchestrator ──────────────────────────────────────────────────────

class Orchestrator:
    def __init__(
        self,
        agents: list,
        cluster_result: ClusterResult,
        convergence_threshold: float = 0.10,
        use_llm: bool = True,
        llm_client: Optional[OpenAI] = None,
        memory_path: Optional[str] = None,
        # MiroFish-inspired options
        enable_debate: bool = False,
        enable_dual_env: bool = False,
        graph_memory_path: Optional[str] = None,
    ):
        self.agents = {a.agent_id: a for a in agents}
        self.cluster_result = cluster_result
        self.convergence_threshold = convergence_threshold
        self.use_llm = use_llm
        self.llm_client = llm_client
        self.anomaly_engine = AnomalyEngine()
        self.run_counter = 0
        self.prediction_history: list = []
        self.enable_debate = enable_debate
        self.enable_dual_env = enable_dual_env

        # Persistent market memory — learns context-aware agent trust
        self.memory = OrchestratorMemory(
            consolidation_interval=20,
            max_episodes=500,
            persist_path=memory_path or "./orchestrator_memory.json",
            llm_client=llm_client if use_llm else None,
        )

        # MiroFish: NetworkX knowledge graph memory
        self.graph_memory = SwarmKnowledgeGraph(
            persist_path=graph_memory_path,
        ) if graph_memory_path else None

        # MiroFish: Stacking meta-learner — trained after each batch,
        # replaces weighted average with a learned combiner
        self.meta_learner = None          # sklearn model, set by train_meta_learner()
        self._meta_agent_order: list = [] # ordered list of agent_ids for feature alignment

        # MiroFish: Batch-level debate weights — set once per batch,
        # applied to ALL predictions in the next batch
        self.batch_debate_weights: dict = {}  # agent_id → multiplier

    def train_meta_learner(self, X_val, y_val, problem_spec=None):
        """
        Train a stacking meta-learner on validation data.
        Called by BatchTrainer after each batch.

        Collects each agent's predictions on X_val, then trains a
        heavily-regularized Ridge/LogisticRegression to learn optimal
        combination weights. Only activates if cross-validated score
        beats the simple weighted average baseline.
        """
        from sklearn.linear_model import Ridge, LogisticRegression
        from sklearn.model_selection import cross_val_score
        import pandas as pd

        active_agents = [a for a in self.agents.values() if a.cluster.is_active]
        if len(active_agents) < 2:
            return

        # Collect per-agent predictions on validation set
        agent_preds = {}
        for agent in active_agents:
            preds = []
            for _, row in X_val.iterrows():
                row_dict = row.to_dict()
                from .agents import predict_with_agent
                p = predict_with_agent(agent=agent, row=row_dict, run_id=0)
                preds.append(p.prediction)
            agent_preds[agent.agent_id] = preds

        # Build meta-feature matrix: agent predictions only (no disagreement
        # features — keep it simple to avoid overfitting with few agents)
        agent_ids = sorted(agent_preds.keys())
        meta_X = np.column_stack([agent_preds[aid] for aid in agent_ids])

        # Handle NaN/inf
        meta_X = np.nan_to_num(meta_X, nan=0.0, posinf=0.0, neginf=0.0)
        y = np.array(y_val, dtype=np.float64)

        # Need enough data for meaningful cross-validation
        if len(y) < 50:
            return

        target_type = getattr(problem_spec, "target_type", "REGRESSION") if problem_spec else "REGRESSION"

        try:
            if target_type in ("BINARY_CLASS", "MULTI_CLASS"):
                model = LogisticRegression(
                    C=0.1, max_iter=500, solver="lbfgs",
                    multi_class="auto",
                )
                scoring = "roc_auc_ovr" if target_type == "MULTI_CLASS" else "roc_auc"
            else:
                # High regularization to constrain towards simple average
                model = Ridge(alpha=10.0)
                scoring = "r2"

            # Cross-validate: only use meta-learner if it beats baseline
            n_splits = min(5, max(2, len(y) // 100))
            cv_scores = cross_val_score(model, meta_X, y if target_type == "REGRESSION" else y.astype(int),
                                        cv=n_splits, scoring=scoring)
            meta_cv = float(np.mean(cv_scores))

            # Baseline: simple mean of agent predictions
            simple_avg = np.mean(meta_X, axis=1)
            if target_type == "REGRESSION":
                ss_tot = np.sum((y - np.mean(y)) ** 2)
                ss_res = np.sum((y - simple_avg) ** 2)
                baseline_score = float(1.0 - ss_res / (ss_tot + 1e-9))
            else:
                from sklearn.metrics import roc_auc_score
                try:
                    baseline_score = float(roc_auc_score(y.astype(int), simple_avg))
                except Exception:
                    baseline_score = 0.5

            # Only use meta-learner if it beats simple average
            if meta_cv > baseline_score + 0.005:  # require 0.5% improvement
                model.fit(meta_X, y if target_type == "REGRESSION" else y.astype(int))
                self.meta_learner = model
                self._meta_agent_order = agent_ids
                self._meta_cv_score = meta_cv
                self._meta_baseline_score = baseline_score
            else:
                # Not worth it — simple average is as good or better
                self.meta_learner = None
                self._meta_cv_score = meta_cv
                self._meta_baseline_score = baseline_score
        except Exception:
            self.meta_learner = None

    def predict(self, row: dict) -> SwarmPrediction:
        self.run_counter += 1
        run_id = self.run_counter

        active_agents = [a for a in self.agents.values() if a.cluster.is_active]

        # 1. Get context bucket and trust multipliers from memory
        bucket = _bucket_context(row)
        trust  = self.memory.get_trust_multipliers(bucket)

        # 2. Each agent predicts on its feature slice
        agent_predictions = []
        for agent in active_agents:
            pred = predict_with_agent(
                agent=agent,
                row=row,
                run_id=run_id,
                use_llm=self.use_llm,
                llm_client=self.llm_client,
            )
            # Priority: coordinator weight_override (BENCHED) > memory trust multiplier
            if agent.weight_override is not None:
                pred.confidence = agent.weight_override
            elif agent.agent_id in trust:
                multiplier = trust[agent.agent_id]
                pred.confidence = float(np.clip(pred.confidence * multiplier, 0.05, 0.99))
            agent_predictions.append(pred)

        # 3. MiroFish: Apply batch-level debate weights (set once per batch,
        #    affects ALL predictions — replaces per-row 5% sampling)
        if self.batch_debate_weights:
            for pred in agent_predictions:
                if pred.agent_id in self.batch_debate_weights:
                    multiplier = self.batch_debate_weights[pred.agent_id]
                    pred.confidence = float(np.clip(
                        pred.confidence * multiplier, 0.05, 0.99
                    ))

        # 3b. MiroFish: Dual-environment robustness validation
        #     Run on ALL predictions (no sampling — it's pure model inference, no LLM)
        dual_env_report = None
        if self.enable_dual_env and len(agent_predictions) >= 2:
            dual_env_report = run_dual_env_validation(
                agents=self.agents,
                row=row,
                run_id=run_id,
            )
            if dual_env_report and dual_env_report.n_fragile > 0:
                agent_predictions = apply_robustness_penalties(
                    agent_predictions, dual_env_report
                )

        # 4. Anomaly engine
        baseline_spread = self._baseline_spread()
        anomaly = self.anomaly_engine.score(
            feature_row=row,
            agent_predictions=[p.prediction for p in agent_predictions],
            baseline_spread=baseline_spread,
            llm_client=self.llm_client if self.use_llm else None,
        )

        # 5. Prediction market (fallback: weighted average)
        final_pred, raw_conf, adj_conf, converged, spread = run_prediction_market(
            agent_predictions, anomaly, self.convergence_threshold
        )

        # 5a. MiroFish: Meta-learner override — if trained, use stacking
        #     combiner instead of weighted average. The meta-learner was trained
        #     on validation data after each batch and learns optimal agent weights.
        #     Only activates when cross-validated score beats simple average.
        meta_used = False
        if self.meta_learner is not None and self._meta_agent_order:
            try:
                pred_map = {p.agent_id: p.prediction for p in agent_predictions}
                # Build meta-feature vector in the same order as training
                agent_preds_ordered = [
                    pred_map.get(aid, 0.0) for aid in self._meta_agent_order
                ]
                meta_X = np.array([agent_preds_ordered], dtype=np.float64)
                meta_X = np.nan_to_num(meta_X, nan=0.0, posinf=0.0, neginf=0.0)

                meta_pred = self.meta_learner.predict(meta_X)[0]
                final_pred = float(meta_pred)
                meta_used = True
            except Exception:
                pass  # fall back to weighted average

        # 5b. Probability vector aggregation (MULTI_CLASS / BINARY_CLASS)
        #     Average agent probability vectors weighted by confidence.
        agg_prob_vector = None
        agents_with_probs = [p for p in agent_predictions if p.prob_vector is not None]
        if agents_with_probs:
            total_w = sum(p.confidence for p in agents_with_probs) or 1.0
            n_c = len(agents_with_probs[0].prob_vector)
            agg = np.zeros(n_c, dtype=np.float64)
            for p in agents_with_probs:
                agg += np.array(p.prob_vector) * (p.confidence / total_w)
            agg_prob_vector = agg.tolist()
            # For multiclass/binary with meta-learner, use meta_learner's predict_proba
            if self.meta_learner is not None and hasattr(self.meta_learner, 'predict_proba'):
                try:
                    pred_map = {p.agent_id: p.prediction for p in agent_predictions}
                    agent_preds_ordered = [
                        pred_map.get(aid, 0.0) for aid in self._meta_agent_order
                    ]
                    meta_X = np.array([agent_preds_ordered], dtype=np.float64)
                    meta_X = np.nan_to_num(meta_X, nan=0.0, posinf=0.0, neginf=0.0)
                    meta_proba = self.meta_learner.predict_proba(meta_X)[0]
                    agg_prob_vector = meta_proba.tolist()
                    if n_c > 2:
                        final_pred = float(int(np.argmax(meta_proba)))
                except Exception:
                    if n_c > 2:
                        final_pred = float(int(np.argmax(agg)))
            elif n_c > 2 and not meta_used:
                final_pred = float(int(np.argmax(agg)))

        result = SwarmPrediction(
            final_prediction=round(final_pred, 4),
            raw_swarm_confidence=round(raw_conf, 4),
            adjusted_confidence=round(adj_conf, 4),
            agent_predictions=agent_predictions,
            anomaly=anomaly,
            converged=converged,
            consensus_spread=round(spread, 4),
            run_id=run_id,
            prob_vector=agg_prob_vector,
        )

        # 6. Record in orchestrator memory (actual filled in via update_actuals)
        self.memory.record_prediction(
            run_id=run_id,
            row=row,
            agent_predictions={p.agent_id: p.prediction for p in agent_predictions},
            consensus=final_pred,
            ood_score=anomaly.ood_score,
        )

        # 7. MiroFish: Ingest prediction round into graph memory
        if self.graph_memory:
            bucket = _bucket_context(row)
            graph_episodes = []
            for pred in agent_predictions:
                agent = self.agents.get(pred.agent_id)
                top_feats = []
                if agent and agent.feature_names and hasattr(agent, 'model') and agent.model is not None:
                    try:
                        imp = agent.model.feature_importance(importance_type="gain")
                        for idx in np.argsort(imp)[::-1][:3]:
                            fname = agent.feature_names[idx]
                            fval = row.get(fname, 0.0)
                            top_feats.append((fname, float(fval), float(imp[idx])))
                    except Exception:
                        pass
                graph_episodes.append(GraphEpisode(
                    run_id=run_id,
                    batch_num=0,
                    agent_id=pred.agent_id,
                    cluster_type=agent.cluster.agent_type if agent else "unknown",
                    prediction=pred.prediction,
                    actual=None,
                    error=None,
                    confidence=pred.confidence,
                    context_bucket=bucket,
                    top_features=top_feats,
                    key_drivers=pred.key_drivers if hasattr(pred, 'key_drivers') else [],
                ))
            self.graph_memory.ingest_multi_agent_round(graph_episodes)

        self.prediction_history.append(result)
        return result

    def update_actuals(self, run_id: int, actual: float) -> None:
        """Feed back the ground truth for a past prediction run."""
        result = next(
            (r for r in self.prediction_history if r.run_id == run_id), None
        )
        if result is None:
            return

        for agent_pred in result.agent_predictions:
            agent = self.agents.get(agent_pred.agent_id)
            if agent:
                update_agent_memory(
                    agent, agent_pred, run_id,
                    actual=actual,
                    llm_client=self.llm_client if self.use_llm else None,
                )

        # Update consensus in agent episodes
        for r in result.agent_predictions:
            agent = self.agents.get(r.agent_id)
            if agent and agent.memory:
                latest = agent.memory[-1]
                latest.consensus = result.final_prediction

        # Feed actual into orchestrator memory for trust calibration
        self.memory.record_actual(run_id=run_id, actual=actual)

    def _baseline_spread(self) -> float:
        if len(self.prediction_history) < 3:
            return 0.10
        recent = self.prediction_history[-10:]
        return float(np.mean([r.anomaly.actual_spread for r in recent]))
