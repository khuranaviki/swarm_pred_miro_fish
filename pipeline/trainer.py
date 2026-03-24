"""
pipeline/trainer.py — Batch training loop for SwarmPred.

Drives agents through multiple data batches with warm-starting so each
LightGBM model builds on what it learned in previous batches rather than
retraining from scratch.

After every batch the trainer:
  1. Warm-starts each active agent (LightGBM init_model=previous checkpoint).
  2. Evaluates on the validation window.
  3. Asks the LLM: "What did the swarm learn this batch?" — stores the answer
     as a BatchLesson in OrchestratorMemory, keyed by data regime.
  4. Runs SwarmCoordinator to prune/restore underperforming agents.
  5. Optionally checkpoints models to disk every N batches.

Works identically for both problem types:
  TIME_SERIES      → fed by RollingWindowBatchGenerator
  CROSS_SECTIONAL  → fed by StratifiedBatchGenerator

Usage:
    from pipeline.trainer import BatchTrainer, make_trainer
    from pipeline.batch_generator import make_batch_generator

    gen     = make_batch_generator(X, y, problem_spec)
    trainer = make_trainer(orchestrator, coordinator, problem_spec, llm_client)
    result  = trainer.fit(gen)
"""

import time
import random
import numpy as np
import lightgbm as lgb
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, roc_auc_score

from .agents import SwarmAgent, save_agent, load_agent_model, apply_feature_transforms
from .evaluator import evaluate
from .batch_generator import BatchResult
from .evolution import (
    AgentHyperparams, MutationRecord, EvolutionMemory,
    propose_mutation, apply_mutation, guided_propose_mutation,
    TRIAL_ROUNDS, IMPROVEMENT_THRESHOLD,
    CoordinatorParams, CoordinatorMutationRecord,
    propose_coordinator_mutation, apply_coordinator_mutation,
    sync_coordinator_params, simulate_ensemble_r2,
    COORD_IMPROVEMENT_THRESHOLD,
    NearMissRecord,
    ALGORITHM_OPTIONS,
    DerivedFeatureRecord, _P_DERIVED, _P_FEATURE_SET,
    llm_propose_feature_set,
)
from .safe_eval import SafeExprEvaluator, _apply_derived_features, _extract_feature_deps
from .interrogation import interrogate_agents, apply_interrogation_findings
from .report_agent import ReportAgent


# ── Result types ──────────────────────────────────────────────────────

@dataclass
class BatchMetrics:
    """Per-batch summary stored in TrainingResult.batch_history."""
    batch_num:   int
    val_mae:     float
    val_r2:      float
    best_agent:  str
    worst_agent: str
    n_active:    int
    n_benched:   int
    lesson:      str


@dataclass
class TrainingResult:
    """Returned by BatchTrainer.fit()."""
    n_batches:      int
    final_val_mae:  float
    final_val_r2:   float
    batch_history:  List[BatchMetrics]
    orchestrator:   object   # Orchestrator
    coordinator:    object   # SwarmCoordinator


# ── BatchTrainer ──────────────────────────────────────────────────────

class BatchTrainer:
    """
    Batch-by-batch training loop with warm-start, memory, and coordinator.

    Parameters
    ----------
    orchestrator        — Orchestrator instance (already has agents)
    coordinator         — SwarmCoordinator instance
    problem_spec        — ProblemSpec from problem_detector
    llm_client          — OpenAI client (optional, used for batch lessons)
    save_dir            — directory for model checkpoints (None = no saving)
    warmstart_rounds    — LightGBM rounds when continuing from existing model
    coldstart_rounds    — LightGBM rounds for the very first batch
    checkpoint_interval — save models every N batches (0 = final only)
    verbose             — print per-batch progress
    enable_evolution    — evolve per-agent hyperparams via mutation trials
    evolution_path      — path to persist EvolutionMemory (None = no persist)
    """

    def __init__(
        self,
        orchestrator,
        coordinator,
        problem_spec,
        llm_client=None,
        save_dir: Optional[str] = None,
        warmstart_rounds: int = 100,
        coldstart_rounds: int = 300,
        checkpoint_interval: int = 10,
        verbose: bool = True,
        enable_evolution: bool = True,
        evolution_path: Optional[str] = None,
        stop_mode: str = "convergence",
        time_budget_seconds: Optional[float] = None,
        max_batches: Optional[int] = None,
        convergence_window: int = 5,
        min_batches: int = 10,
        min_r2_gain: float = 0.005,
        min_acceptance_rate: float = 0.05,
        progress_hook=None,   # callable(batch_metrics: BatchMetrics) — called after each batch
        algorithm: str = "lightgbm",  # lightgbm | xgboost | random_forest | extra_trees | auto
        mutation_adaptive: bool   = True,
        mutation_p_hyperparam: float = 0.40,
        mutation_p_transform: float  = 0.20,
        mutation_p_algorithm: float  = 0.15,
        mutation_p_derived_feature: float = _P_DERIVED,
        mutation_p_feature_set: float = _P_FEATURE_SET,
        categorical_cols: Optional[list] = None,
        # MiroFish-inspired options
        enable_interrogation: bool = False,
        interrogation_interval: int = 3,
        enable_report: bool = False,
    ):
        self.orchestrator        = orchestrator
        self.coordinator         = coordinator
        self.problem_spec        = problem_spec
        self.llm_client          = llm_client
        self.save_dir            = Path(save_dir) if save_dir else None
        self.warmstart_rounds    = warmstart_rounds
        self.coldstart_rounds    = coldstart_rounds
        self.checkpoint_interval = checkpoint_interval
        self.verbose             = verbose
        self.enable_evolution    = enable_evolution
        self.stop_mode           = stop_mode
        self.time_budget_seconds = time_budget_seconds
        self.max_batches         = max_batches
        self.convergence_window  = convergence_window
        self.min_batches         = min_batches
        self.min_r2_gain         = min_r2_gain
        self.min_acceptance_rate = min_acceptance_rate
        self.progress_hook       = progress_hook
        self.algorithm           = algorithm
        self.mutation_adaptive          = mutation_adaptive
        self.mutation_p_hyperparam      = mutation_p_hyperparam
        self.mutation_p_transform       = mutation_p_transform
        self.mutation_p_algorithm       = mutation_p_algorithm
        self.mutation_p_derived_feature = mutation_p_derived_feature
        self.mutation_p_feature_set     = mutation_p_feature_set
        # Columns that should use LGB native categorical splits (integer codes, no scaling)
        self._categorical_cols: set = set(categorical_cols or [])
        # MiroFish: post-error interrogation + narrative report
        self.enable_interrogation = enable_interrogation
        self.interrogation_interval = interrogation_interval
        self.enable_report = enable_report
        self._train_start: float = 0.0
        self._history: List[BatchMetrics] = []

        # Evolution — agent hyperparams + coordinator params
        self._agent_params: Dict[str, AgentHyperparams] = {}
        self._coord_params  = CoordinatorParams(
            demote_r2_threshold  = coordinator.demote_r2_threshold,
            demote_window        = coordinator.demote_window,
            restore_r2_threshold = coordinator.restore_r2_threshold,
            restore_window       = coordinator.restore_window,
            benched_weight       = coordinator.benched_weight,
        )
        self._rng = random.Random(42)
        # Best-batch tracking — checkpoint whenever val metric improves
        self._best_val_r2: float  = -float("inf")
        self._best_batch_num: int = 0
        self._evolution = EvolutionMemory(
            persist_path = evolution_path,
            llm_client   = llm_client,
        )
        # Store target info for LLM-based derived feature proposals
        self._evolution._target_info = {
            "name":    getattr(problem_spec, "target_col",  "target"),
            "type":    getattr(problem_spec, "target_type", "REGRESSION"),
            "problem": getattr(problem_spec, "problem_type", "CROSS_SECTIONAL"),
        }

        # H2O JVM — initialised lazily on first h2o_automl agent, shut down in fit()
        self._h2o_initialized: bool = False

    # ── Stopping condition ────────────────────────────────────────────

    def _should_stop(self, global_batch: int) -> Tuple[bool, str]:
        """
        Check all active stopping conditions. Returns (should_stop, reason).

        convergence: stop when BOTH R² plateau AND evolution saturation fire
        time_budget: stop when wall clock > time_budget_seconds
        manual:      stop when global_batch >= max_batches

        Hard ceilings (applied in ALL modes):
          time_budget_seconds — wall-clock hard stop
          max_batches         — batch count hard stop
        """
        h = self._history

        # Hard ceilings — apply regardless of stop_mode
        if self.time_budget_seconds and (time.time() - self._train_start) >= self.time_budget_seconds:
            elapsed = time.time() - self._train_start
            return True, f"time_budget_ceiling: {elapsed:.0f}s elapsed (budget={self.time_budget_seconds}s)"
        if self.max_batches and global_batch >= self.max_batches:
            return True, f"max_batches_ceiling: reached {self.max_batches} batches"

        if self.stop_mode == "manual":
            return False, ""

        if self.stop_mode == "time_budget":
            return False, ""

        # convergence mode — need enough history AND a minimum warm-up period.
        # At least 2× the convergence_window batches before we allow early stopping
        # so agents have enough time to differentiate (demotion window needs batches).
        _min_warmup = max(self.convergence_window * 2, self.min_batches)
        if len(h) < _min_warmup:
            return False, ""
        if len(h) < self.convergence_window:
            return False, ""

        recent = h[-self.convergence_window:]

        # Signal 1: R² plateau
        r2_vals = [b.val_r2 for b in recent]
        r2_gain = max(r2_vals) - min(r2_vals)
        plateau = r2_gain < self.min_r2_gain

        # Signal 2: Evolution saturation
        recent_agent_muts = [
            m for m in self._evolution.mutations
            if m.batch_num > (h[-self.convergence_window].batch_num if len(h) >= self.convergence_window else 0)
        ]
        if recent_agent_muts:
            acceptance_rate = sum(1 for m in recent_agent_muts if m.accepted) / len(recent_agent_muts)
            saturated = acceptance_rate < self.min_acceptance_rate
        else:
            saturated = False

        if plateau and saturated:
            return True, (
                f"convergence: R² range={r2_gain:.4f} < {self.min_r2_gain} over last "
                f"{self.convergence_window} batches, acceptance_rate={acceptance_rate:.1%}"
            )
        return False, ""

    # ── Main loop ─────────────────────────────────────────────────────

    def fit(self, batch_gen_factory) -> TrainingResult:
        """
        Run training batches until the stop condition is met.

        batch_gen_factory: callable that returns a fresh BatchGenerator.
        When a generator is exhausted, a new one is created (cycling).
        """
        self._train_start = time.time()
        self._log(f"\n{'='*60}")
        self._log(f"  BATCH TRAINING")
        self._log(f"  Problem  : {self.problem_spec.problem_type} / "
                  f"{self.problem_spec.target_type}")
        self._log(f"  Strategy : {self.problem_spec.batch_strategy}")
        self._log(f"  Stop mode : {self.stop_mode}")
        if self.stop_mode == "time_budget":
            self._log(f"  Budget    : {self.time_budget_seconds}s")
        elif self.stop_mode == "manual":
            self._log(f"  Max batches: {self.max_batches}")
        self._log(f"{'='*60}")

        agents = self.orchestrator.agents   # dict[agent_id → SwarmAgent]

        # AutoML: select best algorithm on first batch before full training
        if self.algorithm == "auto":
            self.algorithm = self._auto_select_algorithm(batch_gen_factory)
            self._log(f"  [AutoML] Training with: {self.algorithm}")

        global_batch = 0
        cycle = 0

        stop_signal = False
        while not stop_signal:
            cycle += 1
            gen = batch_gen_factory()
            total_this_cycle = len(gen)
            if cycle == 1:
                self._log(f"  Batches/cycle : {total_this_cycle}")

            for batch in gen:
                global_batch += 1
                t0 = time.time()
                self._log(f"\n[Batch {global_batch} (cycle {cycle}, local {batch.batch_num}/{len(gen)})]  "
                          f"train={len(batch.X_train)}  val={len(batch.X_val)}")

                regime = _batch_regime(batch)

                # 1. Warm-start each active agent; optionally run mutation trial
                self._current_batch = batch  # stash for transform mutation trials
                for agent in agents.values():
                    if agent.cluster.is_active:
                        base_r2, X_tr_s, X_vl_s = self._train_one(agent, batch)
                        if self.enable_evolution and base_r2 is not None:
                            # Accumulate feature importances into FeatureMemory
                            if (isinstance(agent.model, lgb.Booster)
                                    and agent.feature_names):
                                raw_imp = agent.model.feature_importance(importance_type="gain")
                                self._evolution.feature_memory.update_from_agent(
                                    agent.agent_id,
                                    agent.feature_names,
                                    raw_imp.tolist(),
                                    global_batch,
                                    base_r2,
                                )
                            self._try_mutation(
                                agent, base_r2, X_tr_s, X_vl_s,
                                batch.y_val, batch.y_train,
                                global_batch, regime,
                            )
                            # Feature-set mutation (separate from _try_mutation)
                            if self._should_try_feature_set(agent, global_batch):
                                self._try_feature_set_mutation(agent, base_r2, global_batch, regime)

                # 1b. Coordinator feature rebalance every 5 batches
                if (self.enable_evolution
                        and global_batch % 5 == 0
                        and self.llm_client):
                    self._coordinator_rebalance_features(agents, global_batch)

                # 2. Evolution playbook curation after all agents trained
                if self.enable_evolution:
                    playbook_entry = self._evolution.on_batch_end(
                        batch_num           = global_batch,
                        regime              = regime,
                        orchestrator_memory = getattr(self.orchestrator, "memory", None),
                    )
                    if playbook_entry:
                        self._log(f"  [Evolution] Playbook: {playbook_entry[:100]}")
                    mut_summary = self._evolution.batch_summary(global_batch)
                    if mut_summary:
                        self._log(mut_summary)

                # 3. Evaluate on validation window
                eval_result = evaluate(
                    self.orchestrator, batch.X_val, batch.y_val, verbose=False,
                    problem_spec=self.problem_spec,
                )

                # 4. Identify best / worst this batch
                ranked      = sorted(eval_result.per_agent, key=lambda a: a.r2, reverse=True)
                best_agent  = ranked[0].agent_id  if ranked else "n/a"
                worst_agent = ranked[-1].agent_id if ranked else "n/a"

                # 5. LLM batch lesson → OrchestratorMemory
                lesson = self._generate_lesson(batch, eval_result, best_agent, worst_agent, regime)
                if hasattr(self.orchestrator, "memory"):
                    self.orchestrator.memory.record_batch_lesson(
                        batch_num   = global_batch,
                        regime      = regime,
                        n_rows      = len(batch.X_train),
                        best_agent  = best_agent,
                        worst_agent = worst_agent,
                        val_mae     = eval_result.mae,
                        val_r2      = eval_result.r2,
                        lesson_text = lesson,
                    )

                # 6. Coordinator: prune / restore agents
                coord = self.coordinator.assess(
                    agents=agents,
                    per_agent_eval=eval_result.per_agent,
                )

                # 7. Coordinator param mutation trial
                if self.enable_evolution:
                    current_benched = {
                        aid for aid, state in self.coordinator._states.items()
                        if state == "BENCHED"
                    }
                    self._try_coordinator_mutation(
                        eval_result.per_agent, current_benched, global_batch, regime
                    )

                # 8a. MiroFish: Train stacking meta-learner on this batch's
                #     validation data — learns optimal agent combination weights.
                if (hasattr(self.orchestrator, 'train_meta_learner')
                        and getattr(self.orchestrator, 'enable_debate', False)
                        or getattr(self.orchestrator, 'enable_dual_env', False)):
                    try:
                        self.orchestrator.train_meta_learner(
                            batch.X_val, batch.y_val, self.problem_spec,
                        )
                        meta_cv = getattr(self.orchestrator, '_meta_cv_score', None)
                        meta_base = getattr(self.orchestrator, '_meta_baseline_score', None)
                        if self.orchestrator.meta_learner is not None:
                            self._log(
                                f"  [MetaLearner] ACTIVE — CV={meta_cv:.4f} vs baseline={meta_base:.4f} "
                                f"(+{(meta_cv-meta_base):.4f}), {len(self.orchestrator._meta_agent_order)} agents"
                            )
                        elif meta_cv is not None:
                            self._log(
                                f"  [MetaLearner] Skipped — CV={meta_cv:.4f} <= baseline={meta_base:.4f}"
                            )
                    except Exception as e:
                        self._log(f"  [MetaLearner] Failed: {e}")

                # 8b. MiroFish: Batch-level debate — one LLM call per batch
                #     analyzes which agents performed well/poorly, sets weights
                #     for ALL predictions in the next batch.
                if (getattr(self.orchestrator, 'enable_debate', False)
                        and self.llm_client
                        and global_batch >= 2):
                    try:
                        self._run_batch_debate(eval_result, agents, global_batch)
                    except Exception as e:
                        self._log(f"  [BatchDebate] Failed: {e}")

                # 8c. MiroFish: Post-error agent interrogation
                if (self.enable_interrogation
                        and self.llm_client
                        and global_batch % self.interrogation_interval == 0
                        and global_batch >= 3):
                    interrogation = interrogate_agents(
                        agents=agents,
                        batch_num=global_batch,
                        llm_client=self.llm_client,
                    )
                    if interrogation:
                        changes = apply_interrogation_findings(
                            agents=agents,
                            report=interrogation,
                            auto_apply_transforms=True,
                        )
                        n_tfm = sum(len(v) for v in changes["transforms_applied"].values())
                        n_conf = len(changes["confidence_adjusted"])
                        self._log(
                            f"  [Interrogation] {interrogation.agents_interrogated} agents interrogated, "
                            f"{n_tfm} transforms applied, {n_conf} confidence adjusted"
                        )

                elapsed = time.time() - t0
                _tt_log = getattr(self.problem_spec, "target_type", "REGRESSION")
                if _tt_log in ("BINARY_CLASS", "MULTI_CLASS"):
                    _fmt = lambda v: f"{v:.4f}" if v is not None else "—"
                    self._log(
                        f"  val_auc={_fmt(eval_result.auc)}"
                        f"  val_f1={_fmt(eval_result.f1)}"
                        f"  val_acc={_fmt(eval_result.accuracy)}"
                        f"  active={coord.n_active}  benched={coord.n_benched}  ({elapsed:.1f}s)"
                    )
                else:
                    self._log(
                        f"  val_mae={eval_result.mae:.4f}  val_r2={eval_result.r2:.4f}  "
                        f"active={coord.n_active}  benched={coord.n_benched}  ({elapsed:.1f}s)"
                    )
                if lesson:
                    self._log(f"  Lesson: {lesson[:120]}{'...' if len(lesson) > 120 else ''}")

                # For classification, use AUC as val_r2 so convergence is meaningful
                _tt = getattr(self.problem_spec, "target_type", "REGRESSION")
                _val_r2 = (
                    eval_result.auc if _tt in ("BINARY_CLASS", "MULTI_CLASS") and eval_result.auc is not None
                    else eval_result.r2
                )
                _val_mae = (
                    (1.0 - eval_result.f1) if _tt in ("BINARY_CLASS", "MULTI_CLASS") and eval_result.f1 is not None
                    else eval_result.mae
                )
                bm = BatchMetrics(
                    batch_num   = global_batch,
                    val_mae     = _val_mae,
                    val_r2      = _val_r2,
                    best_agent  = best_agent,
                    worst_agent = worst_agent,
                    n_active    = coord.n_active,
                    n_benched   = coord.n_benched,
                    lesson      = lesson,
                )
                self._history.append(bm)

                # 8. Best-batch checkpoint — save whenever val metric improves
                if self.save_dir and _val_r2 > self._best_val_r2:
                    self._best_val_r2    = _val_r2
                    self._best_batch_num = global_batch
                    self._checkpoint(agents, "best")
                    self._log(f"  [Checkpoint] New best at batch {global_batch}: {_val_r2:.4f} → saved")

                # Call progress hook if provided (used by API server for live status)
                if self.progress_hook is not None:
                    try:
                        self.progress_hook(bm)
                    except Exception:
                        pass

                should_stop, reason = self._should_stop(global_batch)
                if should_stop:
                    self._log(f"\n  *** STOPPING: {reason} ***")
                    stop_signal = True
                    break

            if not stop_signal:
                self._log(f"  [Cycle {cycle} complete — {global_batch} total batches, continuing...]")

        # Final checkpoint (last-batch state, for reference)
        if self.save_dir:
            self._checkpoint(agents, "final")

        # Restore best-batch checkpoint so final eval uses peak model state
        if self.save_dir:
            best_dir = self.save_dir
            self._restore_best_checkpoint(agents, best_dir)

        last = self._history[-1] if self._history else None
        best_bm = max(self._history, key=lambda b: b.val_r2) if self._history else None
        self._log(f"\n{'='*60}")
        self._log(f"  TRAINING COMPLETE — {len(self._history)} batches")
        if last:
            self._log(f"  Final  val_mae={last.val_mae:.4f}  val_r2={last.val_r2:.4f}")
        if best_bm and best_bm.batch_num != (last.batch_num if last else -1):
            self._log(f"  Best   val_r2={best_bm.val_r2:.4f} @ batch {best_bm.batch_num}  ← restored for eval")
        elif best_bm:
            self._log(f"  Best   val_r2={best_bm.val_r2:.4f} @ batch {best_bm.batch_num}")
        self._log(f"{'='*60}\n")

        # MiroFish: Report generation moved to run_generic_batched.py
        # (needs results.json which is written after training completes)

        # Save graph memory at end of training
        graph = getattr(self.orchestrator, "graph_memory", None)
        if graph:
            graph.save()

        # Shut down H2O JVM if it was started
        if self._h2o_initialized:
            try:
                import h2o
                h2o.shutdown(prompt=False)
            except Exception:
                pass
            self._h2o_initialized = False

        return TrainingResult(
            n_batches     = len(self._history),
            final_val_mae = best_bm.val_mae if best_bm else 0.0,
            final_val_r2  = best_bm.val_r2  if best_bm else 0.0,
            batch_history = list(self._history),
            orchestrator  = self.orchestrator,
            coordinator   = self.coordinator,
        )

    # ── Per-agent warm-start training ─────────────────────────────────

    def _get_hyperparams(self, agent: SwarmAgent) -> AgentHyperparams:
        """Return (or initialise) evolving hyperparams for an agent."""
        if agent.agent_id not in self._agent_params:
            self._agent_params[agent.agent_id] = AgentHyperparams()
        return self._agent_params[agent.agent_id]

    def _train_one(self, agent: SwarmAgent, batch: BatchResult):
        """Dispatch to the correct algorithm implementation.
        Uses the agent's own evolved algorithm if already trained, else the run-level default."""
        algo = agent.algorithm if agent.is_trained else self.algorithm
        if algo in ("lightgbm", "auto"):
            return self._train_one_lgb(agent, batch)
        elif algo in ("xgboost", "random_forest", "extra_trees"):
            return self._train_one_sklearn(agent, batch, algo)
        elif algo == "h2o_automl":
            return self._train_one_h2o(agent, batch)
        return self._train_one_lgb(agent, batch)

    def _train_one_lgb(self, agent: SwarmAgent, batch: BatchResult):
        """
        Train (or warm-start) one agent on this batch using LightGBM.

        Returns (base_r2, X_tr_s, X_vl_s) so the caller can run a mutation
        trial against the same scaled data.  Returns (None, None, None) if
        there are no usable features.

        Cold start (batch 1 or no prior model):
          - Fit scaler on batch data.
          - Train from scratch with coldstart_rounds.

        Warm start (subsequent batches):
          - Re-fit scaler on new batch distribution (adapts to drift).
          - Continue training from existing model (init_model=agent.model)
            with warmstart_rounds — much cheaper than cold-start.
        """
        base_feats = [f for f in agent.cluster.features if f in batch.X_train.columns]
        if not base_feats:
            return None, None, None

        X_tr = batch.X_train[base_feats].values
        X_vl = batch.X_val[base_feats].values

        # Apply derived features BEFORE single-feature transforms (adds new columns)
        feats = list(base_feats)
        if agent.derived_features:
            X_tr, feats = _apply_derived_features(X_tr, base_feats, agent.derived_features)
            X_vl, _     = _apply_derived_features(X_vl, base_feats, agent.derived_features)

        agent.feature_names = feats

        # Apply agent's learned feature transforms before scaling
        if agent.feature_transforms:
            X_tr = apply_feature_transforms(X_tr, agent.feature_transforms, feats)
            X_vl = apply_feature_transforms(X_vl, agent.feature_transforms, feats)

        is_warm  = (agent.model is not None and agent.is_trained and isinstance(agent.model, lgb.Booster))

        # Scaler: fit once on cold start, reuse on warm batches.
        # Re-fitting the scaler each warm batch causes inconsistent feature scales
        # across accumulated trees, which degrades warm-start performance.
        # Exception: re-fit if feature count changed (e.g. a derived feature was accepted).
        _scaler_stale = (agent.scaler is not None and
                         agent.scaler.n_features_in_ != X_tr.shape[1])
        if not is_warm or agent.scaler is None or _scaler_stale:
            scaler = StandardScaler()
            scaler.fit(X_tr)
            agent.scaler = scaler
        else:
            scaler = agent.scaler
        X_tr_s = scaler.transform(X_tr)
        X_vl_s = scaler.transform(X_vl)

        # Restore categorical columns to original integer codes after scaling.
        # LGB native categorical splits need non-negative integers, not z-scores.
        cat_indices = [i for i, f in enumerate(feats) if f in self._categorical_cols]
        if cat_indices:
            for idx in cat_indices:
                X_tr_s[:, idx] = X_tr[:, idx]
                X_vl_s[:, idx] = X_vl[:, idx]
        n_rounds = self.warmstart_rounds if is_warm else self.coldstart_rounds

        hp = self._get_hyperparams(agent)
        _tt = getattr(self.problem_spec, "target_type", "REGRESSION")
        _n_classes = getattr(self.problem_spec, "n_classes", 2) or 2
        if _tt == "BINARY_CLASS":
            _objective, _metric = "binary", "binary_logloss"
        elif _tt == "MULTI_CLASS":
            _objective, _metric = "multiclass", "multi_logloss"
        else:
            _objective, _metric = "regression", "mae"
        params = {
            "objective":         _objective,
            "metric":            _metric,
            "verbose":           -1,
            "n_jobs":            -1,
            "bagging_freq":      5,
            "min_child_samples": max(5, len(batch.y_train) // 20),
            **hp.to_lgb(),
        }
        if _tt == "MULTI_CLASS":
            params["num_class"] = int(_n_classes)
        if _tt == "BINARY_CLASS":
            _n_pos = int(np.sum(batch.y_train > 0.5))
            _n_neg = int(np.sum(batch.y_train <= 0.5))
            if _n_pos > 0 and _n_neg > _n_pos:
                params["scale_pos_weight"] = _n_neg / _n_pos

        # LightGBM requires multiclass labels in [0, n_classes). Re-map if needed.
        y_tr_lgb = batch.y_train
        y_vl_lgb = batch.y_val
        if _tt == "MULTI_CLASS":
            _min_label = int(min(y_tr_lgb.min(), y_vl_lgb.min()))
            if _min_label != 0:
                y_tr_lgb = y_tr_lgb - _min_label
                y_vl_lgb = y_vl_lgb - _min_label

        train_ds = lgb.Dataset(
            X_tr_s, label=y_tr_lgb,
            categorical_feature=cat_indices if cat_indices else "auto",
        )
        val_ds   = lgb.Dataset(
            X_vl_s, label=y_vl_lgb, reference=train_ds,
            categorical_feature=cat_indices if cat_indices else "auto",
        )
        cbs      = [lgb.early_stopping(20, verbose=False), lgb.log_evaluation(period=-1)]

        agent.model = lgb.train(
            params,
            train_ds,
            num_boost_round = n_rounds,
            init_model      = agent.model if is_warm else None,
            valid_sets      = [val_ds],
            callbacks       = cbs,
        )
        agent.is_trained = True
        agent.algorithm  = "lightgbm"
        preds = agent.model.predict(X_tr_s)
        # Multiclass returns (n, n_classes) — reduce to class index for metrics
        if _tt == "MULTI_CLASS" and preds.ndim == 2:
            preds_cls = np.argmax(preds, axis=1)
            agent.train_mae = float(np.mean(preds_cls != y_tr_lgb))  # error rate
        else:
            agent.train_mae = float(np.mean(np.abs(preds - batch.y_train)))

        # Compute base fitness on validation set (needed for mutation gating)
        # Binary: AUC (probabilities vs labels) — avoids negative R² that blocks all mutations
        # Multiclass: accuracy proxy
        # Regression: R²
        val_preds = agent.model.predict(X_vl_s)
        try:
            if _tt == "BINARY_CLASS":
                base_r2 = float(roc_auc_score(batch.y_val, val_preds))
            elif _tt == "MULTI_CLASS" and val_preds.ndim == 2:
                val_cls = np.argmax(val_preds, axis=1)
                base_r2 = float(np.mean(val_cls == y_vl_lgb))
            else:
                base_r2 = float(r2_score(batch.y_val, val_preds))
        except Exception:
            base_r2 = 0.0

        # Persist real gain importances back to cluster for FeatureMemory and LLM context
        if agent.feature_names:
            try:
                raw_imp = agent.model.feature_importance(importance_type="gain")
                total = raw_imp.sum() + 1e-9
                agent.cluster.feature_importance = dict(zip(agent.feature_names, raw_imp / total))
                agent.cluster.top_features = sorted(
                    agent.cluster.feature_importance.items(), key=lambda x: -x[1]
                )[:3]
            except Exception:
                pass

        return base_r2, X_tr_s, X_vl_s

    def _train_one_sklearn(self, agent: SwarmAgent, batch: BatchResult, algo: str):
        """
        Train one agent using a sklearn-compatible algorithm.
        Supports: xgboost | random_forest | extra_trees.
        No warm-start — retrains from scratch each batch.
        """
        base_feats = [f for f in agent.cluster.features if f in batch.X_train.columns]
        if not base_feats:
            return None, None, None

        X_tr = batch.X_train[base_feats].values
        X_vl = batch.X_val[base_feats].values

        # Apply derived features BEFORE single-feature transforms
        feats = list(base_feats)
        if agent.derived_features:
            X_tr, feats = _apply_derived_features(X_tr, base_feats, agent.derived_features)
            X_vl, _     = _apply_derived_features(X_vl, base_feats, agent.derived_features)

        agent.feature_names = feats

        # Apply agent's learned feature transforms before scaling
        if agent.feature_transforms:
            X_tr = apply_feature_transforms(X_tr, agent.feature_transforms, feats)
            X_vl = apply_feature_transforms(X_vl, agent.feature_transforms, feats)

        scaler    = StandardScaler()
        X_tr_s    = scaler.fit_transform(X_tr)
        X_vl_s    = scaler.transform(X_vl)
        agent.scaler = scaler

        _tt       = getattr(self.problem_spec, "target_type", "REGRESSION")
        _n_classes = getattr(self.problem_spec, "n_classes", 2) or 2
        n_est     = 100

        if algo == "random_forest":
            from sklearn.ensemble import (
                RandomForestClassifier, RandomForestRegressor,
            )
            if _tt == "REGRESSION":
                model = RandomForestRegressor(n_estimators=n_est, random_state=42, n_jobs=-1)
            else:
                model = RandomForestClassifier(n_estimators=n_est, random_state=42,
                                               n_jobs=-1, class_weight="balanced")
        elif algo == "extra_trees":
            from sklearn.ensemble import (
                ExtraTreesClassifier, ExtraTreesRegressor,
            )
            if _tt == "REGRESSION":
                model = ExtraTreesRegressor(n_estimators=n_est, random_state=42, n_jobs=-1)
            else:
                model = ExtraTreesClassifier(n_estimators=n_est, random_state=42,
                                             n_jobs=-1, class_weight="balanced")
        elif algo == "xgboost":
            try:
                import xgboost as xgb
            except ImportError:
                raise ImportError("XGBoost not installed — run: pip install xgboost")
            common = dict(n_estimators=200, learning_rate=0.05, n_jobs=-1,
                          verbosity=0, random_state=42)
            if _tt == "REGRESSION":
                model = xgb.XGBRegressor(**common)
            elif _tt == "BINARY_CLASS":
                model = xgb.XGBClassifier(**common, eval_metric="logloss")
            else:
                model = xgb.XGBClassifier(**common, num_class=int(_n_classes),
                                           objective="multi:softprob",
                                           eval_metric="mlogloss")
        else:
            return self._train_one_lgb(agent, batch)

        # Prepare labels
        y_tr = batch.y_train.copy()
        y_vl = batch.y_val.copy()
        if _tt in ("BINARY_CLASS", "MULTI_CLASS"):
            y_tr = y_tr.astype(int)
            y_vl = y_vl.astype(int)
            if _tt == "BINARY_CLASS":
                y_tr = (y_tr > 0).astype(int)
                y_vl = (y_vl > 0).astype(int)

        model.fit(X_tr_s, y_tr)
        agent.model      = model
        agent.algorithm  = algo
        agent.is_trained = True

        if _tt in ("BINARY_CLASS", "MULTI_CLASS"):
            tr_cls = model.predict(X_tr_s).astype(int)
            agent.train_mae = float(np.mean(tr_cls != y_tr))
            if _tt == "BINARY_CLASS" and hasattr(model, "predict_proba"):
                vl_proba = model.predict_proba(X_vl_s)[:, 1]
                try:
                    base_r2 = float(roc_auc_score(y_vl, vl_proba))
                except Exception:
                    base_r2 = float(np.mean(model.predict(X_vl_s).astype(int) == y_vl))
            else:
                vl_cls = model.predict(X_vl_s).astype(int)
                base_r2 = float(np.mean(vl_cls == y_vl))   # accuracy as proxy
        else:
            tr_preds = model.predict(X_tr_s)
            agent.train_mae = float(np.mean(np.abs(tr_preds - batch.y_train)))
            vl_preds = model.predict(X_vl_s)
            try:
                base_r2 = float(r2_score(batch.y_val, vl_preds))
            except Exception:
                base_r2 = 0.0

        return base_r2, X_tr_s, X_vl_s

    def _ensure_h2o(self) -> None:
        """Lazily start H2O JVM once per trainer instance."""
        if self._h2o_initialized:
            return
        try:
            import h2o
            h2o.init(nthreads=-1, verbose=False)
            h2o.no_progress()
            self._h2o_initialized = True
        except ImportError:
            raise ImportError("H2O not installed — run: pip install h2o")

    def _train_one_h2o(self, agent: SwarmAgent, batch) -> tuple:
        """
        Train one agent using H2O AutoML.
        No warm-start — H2O AutoML runs from scratch each batch.
        Stores the H2O model path string in agent.model (not an in-memory object).
        """
        import h2o
        from h2o.automl import H2OAutoML

        self._ensure_h2o()

        base_feats = [f for f in agent.cluster.features if f in batch.X_train.columns]
        if not base_feats:
            return None, None, None

        X_tr = batch.X_train[base_feats].values
        X_vl = batch.X_val[base_feats].values

        # Apply derived features BEFORE single-feature transforms
        feats = list(base_feats)
        if agent.derived_features:
            X_tr, feats = _apply_derived_features(X_tr, base_feats, agent.derived_features)
            X_vl, _     = _apply_derived_features(X_vl, base_feats, agent.derived_features)

        agent.feature_names = feats

        # Apply agent's learned feature transforms before passing to H2O
        if agent.feature_transforms:
            X_tr = apply_feature_transforms(X_tr, agent.feature_transforms, feats)
            X_vl = apply_feature_transforms(X_vl, agent.feature_transforms, feats)

        _tt = getattr(self.problem_spec, "target_type", "REGRESSION")

        # Build H2OFrames — H2O does its own normalisation internally, skip scaler
        import pandas as pd
        train_df = pd.DataFrame(X_tr, columns=feats)
        train_df["__target__"] = batch.y_train.values if hasattr(batch.y_train, "values") else batch.y_train
        val_df   = pd.DataFrame(X_vl, columns=feats)
        val_df["__target__"]   = batch.y_val.values   if hasattr(batch.y_val,   "values") else batch.y_val

        if _tt in ("BINARY_CLASS", "MULTI_CLASS"):
            train_df["__target__"] = train_df["__target__"].astype(int).astype(str)
            val_df["__target__"]   = val_df["__target__"].astype(int).astype(str)

        h2o_train = h2o.H2OFrame(train_df)
        h2o_val   = h2o.H2OFrame(val_df)

        if _tt in ("BINARY_CLASS", "MULTI_CLASS"):
            h2o_train["__target__"] = h2o_train["__target__"].asfactor()
            h2o_val["__target__"]   = h2o_val["__target__"].asfactor()

        aml = H2OAutoML(
            max_models=5,
            seed=42,
            verbosity=None,
            sort_metric="AUC" if _tt == "BINARY_CLASS" else (
                "logloss" if _tt == "MULTI_CLASS" else "RMSE"
            ),
        )
        aml.train(x=feats, y="__target__", training_frame=h2o_train, leaderboard_frame=h2o_val)

        leader = aml.leader
        agent.model     = leader
        agent.algorithm = "h2o_automl"
        agent.is_trained = True
        # H2O handles normalisation — set a passthrough scaler so predict path works
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        scaler.fit(X_tr)          # fitted but never applied — H2O uses raw features
        agent.scaler = scaler
        agent._h2o_raw_features = True   # flag for predict_with_agent

        # Compute validation metric
        preds_h2o = leader.predict(h2o_val).as_data_frame()
        if _tt == "BINARY_CLASS":
            vl_proba = preds_h2o["p1"].values if "p1" in preds_h2o.columns else preds_h2o.iloc[:, -1].values
            try:
                base_r2 = float(roc_auc_score(batch.y_val, vl_proba))
            except Exception:
                base_r2 = 0.0
        elif _tt == "MULTI_CLASS":
            vl_cls = preds_h2o["predict"].astype(int).values
            base_r2 = float(np.mean(vl_cls == batch.y_val.astype(int)))
        else:
            vl_preds = preds_h2o["predict"].values.astype(float)
            agent.train_mae = float(np.mean(np.abs(leader.predict(h2o_train).as_data_frame()["predict"].values - batch.y_train)))
            try:
                base_r2 = float(r2_score(batch.y_val, vl_preds))
            except Exception:
                base_r2 = 0.0

        # Save model path for persistence (H2O models saved to disk, not joblib)
        if self.save_dir:
            import tempfile, os
            h2o_model_dir = str(self.save_dir / agent.agent_id / "h2o_model")
            os.makedirs(h2o_model_dir, exist_ok=True)
            # Remove previous model if exists
            import shutil
            if os.path.exists(h2o_model_dir):
                shutil.rmtree(h2o_model_dir)
            os.makedirs(h2o_model_dir, exist_ok=True)
            saved_path = h2o.save_model(model=leader, path=h2o_model_dir, force=True)
            agent._h2o_model_path = saved_path

        return base_r2, X_tr, X_vl   # return raw (unscaled) for compat with _try_mutation

    def _try_mutation(
        self,
        agent: SwarmAgent,
        base_r2: float,
        X_tr_s: np.ndarray,
        X_vl_s: np.ndarray,
        y_val: np.ndarray,
        y_train: np.ndarray,
        batch_num: int,
        regime: str,
    ) -> None:
        """
        Propose a single-param mutation (hyperparam, algorithm, or transform),
        branch-train for TRIAL_ROUNDS, accept if ΔR² ≥ IMPROVEMENT_THRESHOLD.
        Records every trial (accepted or rejected) in EvolutionMemory.
        """
        hp = self._get_hyperparams(agent)

        # Only pass base feature names (not derived col names) to mutation proposal
        _agent_base_feats = [
            f for f in (agent.feature_names or list(agent.cluster.features))
            if not f.startswith("derived_")
        ]

        param, old_val, new_val = guided_propose_mutation(
            hp, agent.agent_id, agent.cluster.agent_type, self._rng, self._evolution,
            agent_algorithm=agent.algorithm,
            agent_feature_names=_agent_base_feats,
            agent_transforms=dict(agent.feature_transforms),
            mutation_adaptive=self.mutation_adaptive,
            p_hyperparam=self.mutation_p_hyperparam,
            p_transform=self.mutation_p_transform,
            p_algorithm=self.mutation_p_algorithm,
            p_derived=self.mutation_p_derived_feature,
            p_feature_set=self.mutation_p_feature_set,
            is_anchor=(agent.cluster.cluster_id == 1),
        )

        # feature_set sentinel — handled separately in _try_feature_set_mutation
        if param == "feature_set":
            return

        _tt2 = getattr(self.problem_spec, "target_type", "REGRESSION")
        _n_cls2 = getattr(self.problem_spec, "n_classes", 2) or 2

        # ── H2O guard: skip hyperparam mutations (H2O manages its own search space)
        if agent.algorithm == "h2o_automl" and param not in (None,) and \
                not param.startswith("transform:") and param != "algorithm":
            return

        # ── Algorithm mutation ─────────────────────────────────────────
        if param == "algorithm":
            new_algo = ALGORITHM_OPTIONS[int(round(new_val))]
            mutation_type = "algorithm"
            try:
                trial_model, trial_r2 = self._trial_with_algorithm(
                    new_algo, agent, X_tr_s, X_vl_s, y_train, y_val, _tt2, _n_cls2
                )
            except Exception:
                return

            delta_r2 = trial_r2 - base_r2
            accepted = delta_r2 >= IMPROVEMENT_THRESHOLD
            if accepted:
                old_algo = agent.algorithm
                agent.algorithm = new_algo
                agent.model = trial_model
                # Scaler was already set during _train_one; no change needed for algorithm switch
                self._log(
                    f"  [Evolution] ALGORITHM accepted for {agent.agent_id}: "
                    f"{old_algo} → {new_algo}  ΔR²={delta_r2:+.4f}"
                )

            rec = MutationRecord(
                batch_num     = batch_num,
                agent_id      = agent.agent_id,
                cluster_type  = agent.cluster.agent_type,
                param_name    = param,
                old_value     = float(old_val),
                new_value     = float(new_val),
                base_r2       = base_r2,
                trial_r2      = trial_r2,
                accepted      = accepted,
                regime        = regime,
                mutation_type = mutation_type,
            )
            self._evolution.record(rec)
            return

        # ── Feature transform mutation ─────────────────────────────────
        if param is not None and param.startswith("transform:"):
            _, tfm_name, feat_name = param.split(":", 2)
            mutation_type = "transform"

            # Get base feature names only (no derived col names — not in batch DataFrame)
            base_feats = [
                f for f in (agent.feature_names or list(agent.cluster.features))
                if not f.startswith("derived_")
            ]
            if not base_feats or feat_name not in base_feats:
                return

            # We need the raw (pre-transform, pre-scale) data; re-extract from batch
            try:
                batch_ref = getattr(self, "_current_batch", None)
                if batch_ref is None:
                    return
                X_tr_raw = batch_ref.X_train[base_feats].values
                X_vl_raw = batch_ref.X_val[base_feats].values
            except Exception:
                return

            # Apply existing transforms first, then add the trial transform
            trial_transforms = dict(agent.feature_transforms)
            trial_transforms[feat_name] = tfm_name

            try:
                X_tr_tfm = apply_feature_transforms(X_tr_raw, trial_transforms, base_feats)
                X_vl_tfm = apply_feature_transforms(X_vl_raw, trial_transforms, base_feats)

                # Apply derived features on top of transforms (to match base model's input shape)
                feats_tfm = list(base_feats)
                if agent.derived_features:
                    X_tr_tfm, feats_tfm = _apply_derived_features(X_tr_tfm, base_feats, agent.derived_features)
                    X_vl_tfm, _         = _apply_derived_features(X_vl_tfm, base_feats, agent.derived_features)

                trial_scaler = StandardScaler()
                X_tr_tfm_s = trial_scaler.fit_transform(X_tr_tfm)
                X_vl_tfm_s = trial_scaler.transform(X_vl_tfm)

                # Train trial model with transforms applied (LGB warm-start if available)
                if isinstance(agent.model, lgb.Booster):
                    if _tt2 == "BINARY_CLASS":
                        _obj2, _met2 = "binary", "binary_logloss"
                    elif _tt2 == "MULTI_CLASS":
                        _obj2, _met2 = "multiclass", "multi_logloss"
                    else:
                        _obj2, _met2 = "regression", "mae"
                    hp_cur = self._get_hyperparams(agent)
                    trial_params = {
                        "objective":         _obj2,
                        "metric":            _met2,
                        "verbose":           -1,
                        "n_jobs":            -1,
                        "bagging_freq":      5,
                        "min_child_samples": max(5, len(y_train) // 20),
                        **hp_cur.to_lgb(),
                    }
                    if _tt2 == "MULTI_CLASS":
                        trial_params["num_class"] = int(_n_cls2)
                    if _tt2 == "BINARY_CLASS":
                        _t_n_pos = int(np.sum(y_train > 0.5))
                        _t_n_neg = int(np.sum(y_train <= 0.5))
                        if _t_n_pos > 0 and _t_n_neg > _t_n_pos:
                            trial_params["scale_pos_weight"] = _t_n_neg / _t_n_pos

                    y_tr_lgb2 = y_train
                    y_vl_lgb2 = y_val
                    if _tt2 == "MULTI_CLASS":
                        _min2 = int(min(y_tr_lgb2.min(), y_vl_lgb2.min()))
                        if _min2 != 0:
                            y_tr_lgb2 = y_tr_lgb2 - _min2
                            y_vl_lgb2 = y_vl_lgb2 - _min2

                    train_ds = lgb.Dataset(X_tr_tfm_s, label=y_tr_lgb2)
                    val_ds   = lgb.Dataset(X_vl_tfm_s, label=y_vl_lgb2, reference=train_ds)
                    cbs      = [lgb.early_stopping(15, verbose=False), lgb.log_evaluation(period=-1)]
                    trial_model = lgb.train(
                        trial_params, train_ds,
                        num_boost_round=TRIAL_ROUNDS,
                        init_model=agent.model,
                        valid_sets=[val_ds],
                        callbacks=cbs,
                    )
                    trial_preds = trial_model.predict(X_vl_tfm_s)
                    if _tt2 == "BINARY_CLASS":
                        trial_r2 = float(roc_auc_score(y_val, trial_preds))
                    elif _tt2 == "MULTI_CLASS" and trial_preds.ndim == 2:
                        _t_cls = np.argmax(trial_preds, axis=1)
                        _y_vl_lgb2 = y_vl_lgb2
                        trial_r2 = float(np.mean(_t_cls == _y_vl_lgb2))
                    else:
                        trial_r2 = float(r2_score(y_val, trial_preds))
                else:
                    # sklearn path: retrain from scratch with transforms
                    trial_model, trial_r2 = self._trial_with_algorithm(
                        agent.algorithm, agent, X_tr_tfm_s, X_vl_tfm_s, y_train, y_val, _tt2, _n_cls2,
                        prebuilt_scaled=True,
                    )
            except Exception:
                return

            delta_r2 = trial_r2 - base_r2
            accepted = delta_r2 >= IMPROVEMENT_THRESHOLD
            if accepted:
                agent.feature_transforms[feat_name] = tfm_name
                # Update scaler on agent to the one fitted on transformed data
                agent.scaler = trial_scaler
                self._log(
                    f"  [Evolution] TRANSFORM accepted for {agent.agent_id}: "
                    f"{feat_name} → {tfm_name}  ΔR²={delta_r2:+.4f}"
                )

            rec = MutationRecord(
                batch_num     = batch_num,
                agent_id      = agent.agent_id,
                cluster_type  = agent.cluster.agent_type,
                param_name    = param,
                old_value     = float(old_val),
                new_value     = float(new_val),
                base_r2       = base_r2,
                trial_r2      = trial_r2,
                accepted      = accepted,
                regime        = regime,
                mutation_type = mutation_type,
            )
            self._evolution.record(rec)
            return

        # ── Derived feature mutation ───────────────────────────────────
        if param is not None and str(param).startswith("derived:"):
            # Only supported for LightGBM (warm-start branching required)
            if not isinstance(agent.model, lgb.Booster):
                return
            derived_expr = str(param).split(":", 1)[1]
            batch_ref    = getattr(self, "_current_batch", None)
            if batch_ref is None:
                return

            base_feats = [
                f for f in (agent.feature_names or list(agent.cluster.features))
                if not f.startswith("derived_")
            ]
            # Skip if this expression is already accepted by this agent
            if derived_expr in agent.derived_features:
                return

            try:
                ev = SafeExprEvaluator()
                ev.validate(derived_expr, set(base_feats))

                col_name = f"derived_{len(agent.derived_features)}"

                X_tr_raw = batch_ref.X_train[base_feats].values.copy().astype(float)
                X_vl_raw = batch_ref.X_val[base_feats].values.copy().astype(float)

                # Include existing derived features first
                dfmap_trial = dict(agent.derived_features)
                dfmap_trial[derived_expr] = col_name

                X_tr_aug, feats_aug = _apply_derived_features(X_tr_raw, base_feats, dfmap_trial)
                X_vl_aug, _         = _apply_derived_features(X_vl_raw, base_feats, dfmap_trial)

                # Apply existing transforms then scale
                if agent.feature_transforms:
                    X_tr_aug = apply_feature_transforms(X_tr_aug, agent.feature_transforms, feats_aug)
                    X_vl_aug = apply_feature_transforms(X_vl_aug, agent.feature_transforms, feats_aug)

                trial_scaler  = StandardScaler()
                X_tr_aug_s    = trial_scaler.fit_transform(X_tr_aug)
                X_vl_aug_s    = trial_scaler.transform(X_vl_aug)

                trial_r2 = self._eval_trial_lgb(agent, X_tr_aug_s, X_vl_aug_s, y_train, y_val)
                delta_r2 = trial_r2 - base_r2
                accepted = delta_r2 >= IMPROVEMENT_THRESHOLD

                if accepted:
                    agent.derived_features[derived_expr] = col_name
                    deps = _extract_feature_deps(derived_expr, set(base_feats))
                    self._evolution.accept_derived_feature(DerivedFeatureRecord(
                        batch_num    = batch_num,
                        agent_id     = agent.agent_id,
                        cluster_type = agent.cluster.agent_type,
                        expr         = derived_expr,
                        col_name     = col_name,
                        delta_r2     = delta_r2,
                        feature_deps = deps,
                    ))
                    self._log(
                        f"  [Evolution] DERIVED accepted for {agent.agent_id}: "
                        f"{derived_expr!r} → {col_name}  ΔR²={delta_r2:+.4f}"
                    )

                rec = MutationRecord(
                    batch_num     = batch_num,
                    agent_id      = agent.agent_id,
                    cluster_type  = agent.cluster.agent_type,
                    param_name    = f"derived:{derived_expr}",
                    old_value     = 0.0,
                    new_value     = float(accepted),
                    base_r2       = base_r2,
                    trial_r2      = trial_r2,
                    accepted      = accepted,
                    regime        = regime,
                    mutation_type = "derived_feature",
                )
                self._evolution.record(rec)
            except Exception:
                pass  # Invalid expression, missing features, or eval error — skip silently
            return

        # ── Hyperparameter mutation (LightGBM only) ────────────────────
        # Hyperparam mutation only meaningful for LightGBM
        if agent.algorithm not in ("lightgbm", "auto") and not isinstance(agent.model, lgb.Booster):
            return

        mutation_type = "hyperparam"

        # Build trial params with the mutated value
        trial_hp_dict = hp.to_lgb()
        trial_hp_dict[param] = new_val if param != "num_leaves" else int(new_val)

        if _tt2 == "BINARY_CLASS":
            _obj2, _met2 = "binary", "binary_logloss"
        elif _tt2 == "MULTI_CLASS":
            _obj2, _met2 = "multiclass", "multi_logloss"
        else:
            _obj2, _met2 = "regression", "mae"
        trial_params = {
            "objective":         _obj2,
            "metric":            _met2,
            "verbose":           -1,
            "n_jobs":            -1,
            "bagging_freq":      5,
            "min_child_samples": max(5, len(y_train) // 20),
            **trial_hp_dict,
        }
        if _tt2 == "MULTI_CLASS":
            trial_params["num_class"] = int(_n_cls2)
        if _tt2 == "BINARY_CLASS":
            _t_n_pos = int(np.sum(y_train > 0.5))
            _t_n_neg = int(np.sum(y_train <= 0.5))
            if _t_n_pos > 0 and _t_n_neg > _t_n_pos:
                trial_params["scale_pos_weight"] = _t_n_neg / _t_n_pos

        # Re-map multiclass labels to [0, n_classes) if needed
        y_tr_lgb2 = y_train
        y_vl_lgb2 = y_val
        if _tt2 == "MULTI_CLASS":
            _min2 = int(min(y_tr_lgb2.min(), y_vl_lgb2.min()))
            if _min2 != 0:
                y_tr_lgb2 = y_tr_lgb2 - _min2
                y_vl_lgb2 = y_vl_lgb2 - _min2

        train_ds = lgb.Dataset(X_tr_s, label=y_tr_lgb2)
        val_ds   = lgb.Dataset(X_vl_s, label=y_vl_lgb2, reference=train_ds)
        cbs      = [lgb.early_stopping(15, verbose=False), lgb.log_evaluation(period=-1)]

        try:
            trial_model = lgb.train(
                trial_params,
                train_ds,
                num_boost_round = TRIAL_ROUNDS,
                init_model      = agent.model,   # branch from base
                valid_sets      = [val_ds],
                callbacks       = cbs,
            )
            trial_preds = trial_model.predict(X_vl_s)
            if _tt2 == "BINARY_CLASS":
                trial_r2 = float(roc_auc_score(y_val, trial_preds))
            elif _tt2 == "MULTI_CLASS" and trial_preds.ndim == 2:
                _t_cls = np.argmax(trial_preds, axis=1)
                trial_r2 = float(np.mean(_t_cls == y_vl_lgb2))  # accuracy proxy
            else:
                trial_r2 = float(r2_score(y_val, trial_preds))
        except Exception:
            return  # silent — mutation failed to train

        delta_r2 = trial_r2 - base_r2
        accepted = delta_r2 >= IMPROVEMENT_THRESHOLD
        if accepted:
            apply_mutation(hp, param, new_val)

        if not accepted and 0 < delta_r2 < IMPROVEMENT_THRESHOLD:
            self._evolution.record_near_miss(NearMissRecord(
                batch_num    = batch_num,
                agent_id     = agent.agent_id,
                cluster_type = agent.cluster.agent_type,
                param_name   = param,
                old_value    = float(old_val),
                new_value    = float(new_val),
                delta_r2     = delta_r2,
                regime       = regime,
            ))

        rec = MutationRecord(
            batch_num     = batch_num,
            agent_id      = agent.agent_id,
            cluster_type  = agent.cluster.agent_type,
            param_name    = param,
            old_value     = float(old_val),
            new_value     = float(new_val),
            base_r2       = base_r2,
            trial_r2      = trial_r2,
            accepted      = accepted,
            regime        = regime,
            mutation_type = mutation_type,
        )
        self._evolution.record(rec)

    # ── LightGBM trial helper ─────────────────────────────────────────

    def _eval_trial_lgb(
        self,
        agent: SwarmAgent,
        X_tr_s: np.ndarray,
        X_vl_s: np.ndarray,
        y_train: np.ndarray,
        y_val: np.ndarray,
        extra_params: dict = None,
    ) -> float:
        """
        Run TRIAL_ROUNDS of LightGBM warm-started from agent.model on pre-scaled data.
        Returns fitness (R² for regression, AUC for binary, accuracy for multiclass).
        Raises on train failure (caller should catch).
        """
        _tt    = getattr(self.problem_spec, "target_type", "REGRESSION")
        _n_cls = getattr(self.problem_spec, "n_classes", 2) or 2

        if _tt == "BINARY_CLASS":
            _obj, _met = "binary", "binary_logloss"
        elif _tt == "MULTI_CLASS":
            _obj, _met = "multiclass", "multi_logloss"
        else:
            _obj, _met = "regression", "mae"

        hp = self._get_hyperparams(agent)
        trial_params = {
            "objective":         _obj,
            "metric":            _met,
            "verbose":           -1,
            "n_jobs":            -1,
            "bagging_freq":      5,
            "min_child_samples": max(5, len(y_train) // 20),
            **hp.to_lgb(),
        }
        if extra_params:
            trial_params.update(extra_params)
        if _tt == "MULTI_CLASS":
            trial_params["num_class"] = int(_n_cls)
        if _tt == "BINARY_CLASS":
            _n_pos = int(np.sum(y_train > 0.5))
            _n_neg = int(np.sum(y_train <= 0.5))
            if _n_pos > 0 and _n_neg > _n_pos:
                trial_params["scale_pos_weight"] = _n_neg / _n_pos

        y_tr_lgb = y_train
        y_vl_lgb = y_val
        if _tt == "MULTI_CLASS":
            _min = int(min(y_tr_lgb.min(), y_vl_lgb.min()))
            if _min != 0:
                y_tr_lgb = y_tr_lgb - _min
                y_vl_lgb = y_vl_lgb - _min

        train_ds = lgb.Dataset(X_tr_s, label=y_tr_lgb)
        val_ds   = lgb.Dataset(X_vl_s, label=y_vl_lgb, reference=train_ds)
        cbs      = [lgb.early_stopping(15, verbose=False), lgb.log_evaluation(period=-1)]

        trial_model = lgb.train(
            trial_params, train_ds,
            num_boost_round = TRIAL_ROUNDS,
            init_model      = agent.model,
            valid_sets      = [val_ds],
            callbacks       = cbs,
        )
        trial_preds = trial_model.predict(X_vl_s)

        if _tt == "BINARY_CLASS":
            return float(roc_auc_score(y_val, trial_preds))
        elif _tt == "MULTI_CLASS" and trial_preds.ndim == 2:
            return float(np.mean(np.argmax(trial_preds, axis=1) == y_vl_lgb))
        else:
            return float(r2_score(y_val, trial_preds))

    # ── Feature-set mutation ──────────────────────────────────────────

    def _should_try_feature_set(self, agent, batch_num: int) -> bool:
        """Gate: returns True if this agent should try a feature-set mutation this batch."""
        return (
            agent.cluster.cluster_id != 1          # anchor is immutable
            and batch_num > 5                       # need warmup + some importance data first
            and self._rng.random() < self.mutation_p_feature_set
        )

    def _cold_trial_lgb(
        self,
        agent,
        batch: "BatchResult",
        new_feats: list,
    ) -> float:
        """
        Cold-start LightGBM trial on a new feature set.
        Returns fitness (R²/AUC/accuracy). Raises on failure.
        """
        feats = [f for f in new_feats if f in batch.X_train.columns]
        if not feats:
            return 0.0

        X_tr = batch.X_train[feats].values
        X_vl = batch.X_val[feats].values

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_vl_s = scaler.transform(X_vl)

        _tt     = getattr(self.problem_spec, "target_type", "REGRESSION")
        _n_cls  = getattr(self.problem_spec, "n_classes", 2) or 2
        hp      = self._get_hyperparams(agent)

        if _tt == "BINARY_CLASS":
            _obj, _met = "binary", "binary_logloss"
        elif _tt == "MULTI_CLASS":
            _obj, _met = "multiclass", "multi_logloss"
        else:
            _obj, _met = "regression", "mae"

        params = {
            "objective":         _obj,
            "metric":            _met,
            "verbose":           -1,
            "n_jobs":            -1,
            "bagging_freq":      5,
            "min_child_samples": max(5, len(batch.y_train) // 20),
            **hp.to_lgb(),
        }
        if _tt == "MULTI_CLASS":
            params["num_class"] = int(_n_cls)

        y_tr = batch.y_train
        y_vl = batch.y_val
        if _tt == "MULTI_CLASS":
            _min = int(min(y_tr.min(), y_vl.min()))
            if _min != 0:
                y_tr = y_tr - _min
                y_vl = y_vl - _min

        train_ds = lgb.Dataset(X_tr_s, label=y_tr)
        val_ds   = lgb.Dataset(X_vl_s, label=y_vl, reference=train_ds)
        cbs      = [lgb.early_stopping(15, verbose=False), lgb.log_evaluation(period=-1)]

        trial_model = lgb.train(
            params, train_ds,
            num_boost_round=TRIAL_ROUNDS,
            init_model=None,   # cold start — feature count may differ
            valid_sets=[val_ds],
            callbacks=cbs,
        )
        trial_preds = trial_model.predict(X_vl_s)

        if _tt == "BINARY_CLASS":
            return float(roc_auc_score(batch.y_val, trial_preds))
        elif _tt == "MULTI_CLASS" and trial_preds.ndim == 2:
            return float(np.mean(np.argmax(trial_preds, axis=1) == y_vl))
        else:
            return float(r2_score(batch.y_val, trial_preds))

    def _try_feature_set_mutation(
        self,
        agent,
        base_r2: float,
        batch_num: int,
        regime: str,
    ) -> None:
        """
        Propose a new feature subset for this agent (via LLM or fallback),
        cold-trial it, and accept if ΔR² ≥ IMPROVEMENT_THRESHOLD.
        """
        if agent.cluster.cluster_id == 1:
            return  # anchor immutable
        if not isinstance(agent.model, lgb.Booster):
            return

        batch = getattr(self, "_current_batch", None)
        if batch is None:
            return

        # Determine all available features
        all_features = list(batch.X_train.columns)

        # Check for a coordinator directive first
        directive_feats = self._evolution.feature_directives.pop(agent.agent_id, None)
        if directive_feats:
            validated = [f for f in directive_feats if f in all_features]
            if len(validated) >= 2:
                new_feats = validated
                self._log(
                    f"  [Evolution] FEATURE_DIRECTIVE applied for {agent.agent_id}: "
                    f"{len(new_feats)} features (coordinator override)"
                )
            else:
                directive_feats = None  # invalid — fall through to LLM proposal

        if not directive_feats:
            # LLM or fallback proposal
            r2_trend = [h.val_r2 for h in self._history[-5:]]
            new_feats = llm_propose_feature_set(
                agent.agent_id,
                list(agent.cluster.features),
                all_features,
                self._evolution.feature_memory,
                r2_trend,
                self._evolution._target_info,
                self.llm_client,
                self._rng,
            )

        if not new_feats or set(new_feats) == set(agent.cluster.features):
            return

        try:
            trial_r2 = self._cold_trial_lgb(agent, batch, new_feats)
        except Exception:
            return

        delta_r2 = trial_r2 - base_r2
        accepted = delta_r2 >= IMPROVEMENT_THRESHOLD

        if accepted:
            old_feats = list(agent.cluster.features)
            agent.cluster.features = new_feats
            # Remove feature_transforms for features no longer in the set
            agent.feature_transforms = {
                k: v for k, v in agent.feature_transforms.items()
                if k in new_feats
            }
            # Invalidate model — feature count changed, warm-start would fail next batch
            agent.model      = None
            agent.is_trained = False
            self._log(
                f"  [Evolution] FEATURE_SET accepted for {agent.agent_id}: "
                f"{len(old_feats)} → {len(new_feats)} features  ΔR²={delta_r2:+.4f}"
            )

        rec = MutationRecord(
            batch_num     = batch_num,
            agent_id      = agent.agent_id,
            cluster_type  = agent.cluster.agent_type,
            param_name    = f"feature_set:{len(new_feats)}feats",
            old_value     = float(len(agent.cluster.features)),
            new_value     = float(len(new_feats)),
            base_r2       = base_r2,
            trial_r2      = trial_r2,
            accepted      = accepted,
            regime        = regime,
            mutation_type = "feature_set",
        )
        self._evolution.record(rec)

    def _coordinator_rebalance_features(self, agents: dict, global_batch: int) -> None:
        """
        Every 5 batches: LLM coordinator reviews stalled agents and issues
        feature directives to be consumed at next _try_feature_set_mutation call.
        """
        if not self.llm_client:
            return

        # Find stalled agents (flat R² for ≥ 5 batches)
        stalled = []
        for agent in agents.values():
            if agent.cluster.cluster_id == 1:
                continue  # never touch anchor
            if not agent.is_trained:
                continue
            # Get R² history for this agent from batch metrics
            recent_r2 = []
            for bm in self._history[-5:]:
                pass  # BatchMetrics doesn't have per-agent R² — use overall as proxy
            # Use overall val_r2 trend as proxy
            if len(self._history) >= 5:
                recent_r2s = [h.val_r2 for h in self._history[-5:]]
                r2_range = max(recent_r2s) - min(recent_r2s)
                if r2_range < 0.005:  # effectively flat
                    stalled.append(agent)

        if not stalled:
            return

        # Build coordinator prompt
        agent_info = []
        for agent in stalled:
            r2_trend = [h.val_r2 for h in self._history[-5:]]
            trend_str = ", ".join(f"{r:.3f}" for r in r2_trend)
            agent_info.append(
                f"{agent.agent_id}: features={list(agent.cluster.features)}, "
                f"R² trend=[{trend_str}]"
            )

        # Use FeatureMemory's known features as the "all features" reference
        all_features = list(self._evolution.feature_memory.stats.keys())
        fm_summary   = self._evolution.feature_memory.summary_for_llm(top_n=10)
        recent_muts  = [
            m for m in self._evolution.mutations[-20:]
            if m.accepted
        ]
        mut_lines = "\n".join(
            f"  {m.agent_id}: {m.param_name}  ΔR²={m.trial_r2 - m.base_r2:+.3f}"
            for m in recent_muts
        ) or "  (none)"

        stalled_lines = "\n".join(agent_info)

        prompt = (
            f"SwarmPred coordinator — batch {global_batch}\n"
            f"Problem: {self._evolution._target_info.get('name','target')} "
            f"({self._evolution._target_info.get('problem','CROSS_SECTIONAL')})\n\n"
            f"Stalled agents (flat R² ≥ 5 batches):\n{stalled_lines}\n\n"
            f"Feature importance memory:\n{fm_summary}\n\n"
            f"Last 20 accepted mutations:\n{mut_lines}\n\n"
            f"For each stalled agent, suggest a new feature list to try. "
            f"Agent 1 always holds all features — leave it alone.\n"
            f"Reply with JSON: {{\"agent_id\": [\"f1\",\"f2\",...], ...}}\n"
            f"Use only features from the importance memory."
        )

        try:
            resp = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=400,
                temperature=0.3,
            )
            import json as _json, re as _re
            content = resp.choices[0].message.content.strip()
            match = _re.search(r'\{.*\}', content, _re.DOTALL)
            if not match:
                return
            directives = _json.loads(match.group())
            all_known_feats = set(self._evolution.feature_memory.stats.keys())
            for aid, feats in directives.items():
                validated = [f for f in feats if f in all_known_feats] if feats else []
                if len(validated) >= 2:
                    self._evolution.feature_directives[aid] = validated
                    self._log(
                        f"  [Coordinator] Rebalancing {aid}: "
                        f"feature directive issued ({len(validated)} features)"
                    )
                    # Find agent to log rebalance
                    agent = agents.get(aid)
                    if agent:
                        self._evolution.record_feature_rebalance(
                            batch_num    = global_batch,
                            agent_id     = aid,
                            old_features = list(agent.cluster.features),
                            new_features = validated,
                            reason       = "coordinator_rebalance",
                        )
        except Exception:
            pass

    # ── Algorithm trial helper ─────────────────────────────────────────

    def _trial_with_algorithm(
        self,
        algo: str,
        agent: SwarmAgent,
        X_tr_s: np.ndarray,
        X_vl_s: np.ndarray,
        y_train: np.ndarray,
        y_val: np.ndarray,
        _tt: str,
        _n_classes: int,
        prebuilt_scaled: bool = False,
    ):
        """
        Train a trial model using `algo` on pre-scaled data.
        Returns (trial_model, trial_r2).
        Used by both algorithm and transform mutation trials.
        `prebuilt_scaled=True` means X_tr_s/X_vl_s are already scaled
        (e.g. from a transform trial).
        """
        if algo == "lightgbm":
            if _tt == "BINARY_CLASS":
                _obj, _met = "binary", "binary_logloss"
            elif _tt == "MULTI_CLASS":
                _obj, _met = "multiclass", "multi_logloss"
            else:
                _obj, _met = "regression", "mae"
            hp_cur = self._get_hyperparams(agent)
            trial_params = {
                "objective":         _obj,
                "metric":            _met,
                "verbose":           -1,
                "n_jobs":            -1,
                "bagging_freq":      5,
                "min_child_samples": max(5, len(y_train) // 20),
                **hp_cur.to_lgb(),
            }
            if _tt == "MULTI_CLASS":
                trial_params["num_class"] = int(_n_classes)
            if _tt == "BINARY_CLASS":
                _t_n_pos = int(np.sum(y_train > 0.5))
                _t_n_neg = int(np.sum(y_train <= 0.5))
                if _t_n_pos > 0 and _t_n_neg > _t_n_pos:
                    trial_params["scale_pos_weight"] = _t_n_neg / _t_n_pos

            y_tr_lgb = y_train
            y_vl_lgb = y_val
            if _tt == "MULTI_CLASS":
                _min_lbl = int(min(y_tr_lgb.min(), y_vl_lgb.min()))
                if _min_lbl != 0:
                    y_tr_lgb = y_tr_lgb - _min_lbl
                    y_vl_lgb = y_vl_lgb - _min_lbl

            train_ds = lgb.Dataset(X_tr_s, label=y_tr_lgb)
            val_ds   = lgb.Dataset(X_vl_s, label=y_vl_lgb, reference=train_ds)
            cbs      = [lgb.early_stopping(10, verbose=False), lgb.log_evaluation(period=-1)]
            trial_model = lgb.train(
                trial_params, train_ds,
                num_boost_round=TRIAL_ROUNDS,
                init_model=None,  # no warm-start — different algorithm family
                valid_sets=[val_ds],
                callbacks=cbs,
            )
            trial_preds = trial_model.predict(X_vl_s)
            if _tt == "BINARY_CLASS":
                trial_r2 = float(roc_auc_score(y_val, trial_preds))
            elif _tt == "MULTI_CLASS" and trial_preds.ndim == 2:
                _t_cls = np.argmax(trial_preds, axis=1)
                trial_r2 = float(np.mean(_t_cls == y_vl_lgb))
            else:
                trial_r2 = float(r2_score(y_val, trial_preds))
            return trial_model, trial_r2

        # sklearn algorithms
        _n_est = 100
        y_tr = y_train.copy()
        y_vl = y_val.copy()
        if _tt in ("BINARY_CLASS", "MULTI_CLASS"):
            y_tr = y_tr.astype(int)
            y_vl = y_vl.astype(int)
            if _tt == "BINARY_CLASS":
                y_tr = (y_tr > 0).astype(int)
                y_vl = (y_vl > 0).astype(int)

        if algo == "random_forest":
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            if _tt == "REGRESSION":
                trial_model = RandomForestRegressor(n_estimators=_n_est, random_state=42, n_jobs=-1)
            else:
                trial_model = RandomForestClassifier(n_estimators=_n_est, random_state=42,
                                                     n_jobs=-1, class_weight="balanced")
        elif algo == "extra_trees":
            from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
            if _tt == "REGRESSION":
                trial_model = ExtraTreesRegressor(n_estimators=_n_est, random_state=42, n_jobs=-1)
            else:
                trial_model = ExtraTreesClassifier(n_estimators=_n_est, random_state=42,
                                                   n_jobs=-1, class_weight="balanced")
        elif algo == "xgboost":
            try:
                import xgboost as xgb
            except ImportError:
                raise ImportError("XGBoost not installed — run: pip install xgboost")
            common = dict(n_estimators=TRIAL_ROUNDS * 2, learning_rate=0.05, n_jobs=-1,
                          verbosity=0, random_state=42)
            if _tt == "REGRESSION":
                trial_model = xgb.XGBRegressor(**common)
            elif _tt == "BINARY_CLASS":
                trial_model = xgb.XGBClassifier(**common, eval_metric="logloss")
            else:
                trial_model = xgb.XGBClassifier(**common, num_class=int(_n_classes),
                                                 objective="multi:softprob",
                                                 eval_metric="mlogloss")
        elif algo == "h2o_automl":
            # H2O trial: run a quick AutoML on the same batch (max_models=3 to keep cost low)
            import h2o
            from h2o.automl import H2OAutoML
            import pandas as pd
            self._ensure_h2o()
            train_df = pd.DataFrame(X_tr_s, columns=[f"f{i}" for i in range(X_tr_s.shape[1])])
            train_df["__target__"] = y_tr.astype(str) if _tt in ("BINARY_CLASS", "MULTI_CLASS") else y_tr
            val_df   = pd.DataFrame(X_vl_s, columns=[f"f{i}" for i in range(X_vl_s.shape[1])])
            val_df["__target__"]   = y_vl.astype(str) if _tt in ("BINARY_CLASS", "MULTI_CLASS") else y_vl
            h2o_tr = h2o.H2OFrame(train_df)
            h2o_vl = h2o.H2OFrame(val_df)
            if _tt in ("BINARY_CLASS", "MULTI_CLASS"):
                h2o_tr["__target__"] = h2o_tr["__target__"].asfactor()
                h2o_vl["__target__"] = h2o_vl["__target__"].asfactor()
            _feat_cols = [f"f{i}" for i in range(X_tr_s.shape[1])]
            aml = H2OAutoML(max_models=3, seed=42, verbosity=None,
                            sort_metric="AUC" if _tt == "BINARY_CLASS" else (
                                "logloss" if _tt == "MULTI_CLASS" else "RMSE"))
            aml.train(x=_feat_cols, y="__target__", training_frame=h2o_tr, leaderboard_frame=h2o_vl)
            leader = aml.leader
            preds_df = leader.predict(h2o_vl).as_data_frame()
            if _tt == "BINARY_CLASS":
                vl_proba = preds_df["p1"].values if "p1" in preds_df.columns else preds_df.iloc[:, -1].values
                try:
                    trial_r2 = float(roc_auc_score(y_vl, vl_proba))
                except Exception:
                    trial_r2 = 0.0
            elif _tt == "MULTI_CLASS":
                trial_r2 = float(np.mean(preds_df["predict"].astype(int).values == y_vl))
            else:
                vl_preds = preds_df["predict"].values.astype(float)
                try:
                    trial_r2 = float(r2_score(y_val, vl_preds))
                except Exception:
                    trial_r2 = 0.0
            return leader, trial_r2
        else:
            raise ValueError(f"Unknown algorithm: {algo}")

        trial_model.fit(X_tr_s, y_tr)

        if _tt == "BINARY_CLASS" and hasattr(trial_model, "predict_proba"):
            vl_proba = trial_model.predict_proba(X_vl_s)[:, 1]
            try:
                trial_r2 = float(roc_auc_score(y_vl, vl_proba))
            except Exception:
                trial_r2 = float(np.mean(trial_model.predict(X_vl_s).astype(int) == y_vl))
        elif _tt == "MULTI_CLASS":
            vl_cls = trial_model.predict(X_vl_s).astype(int)
            trial_r2 = float(np.mean(vl_cls == y_vl))
        else:
            vl_preds = trial_model.predict(X_vl_s)
            try:
                trial_r2 = float(r2_score(y_val, vl_preds))
            except Exception:
                trial_r2 = 0.0

        return trial_model, trial_r2

    # ── Coordinator mutation trial ─────────────────────────────────────

    def _try_coordinator_mutation(
        self,
        per_agent_eval,
        current_benched: set,
        batch_num: int,
        regime: str,
    ) -> None:
        """
        Propose a single-param mutation to CoordinatorParams.
        Evaluate retrospectively: given this batch's per-agent R²,
        which agents would be benched under the mutated thresholds?
        Accept if the simulated ensemble R² improves by COORD_IMPROVEMENT_THRESHOLD.
        Accepted mutations are synced back to the live coordinator.
        """
        cp = self._coord_params
        param, old_val, new_val = propose_coordinator_mutation(cp, self._rng)

        # Per-agent R² for simulation
        per_agent_r2 = [(a.agent_id, a.r2) for a in per_agent_eval]

        # Base ensemble R² under current benching
        base_r2 = simulate_ensemble_r2(per_agent_r2, current_benched, cp.benched_weight)

        # Simulate what benched set would look like under mutated threshold
        # Simple heuristic: agents with R² below mutated demote_r2_threshold are "demoted"
        trial_demote_thresh = (
            float(new_val) if param == "demote_r2_threshold" else cp.demote_r2_threshold
        )
        trial_bench_weight = (
            float(new_val) if param == "benched_weight" else cp.benched_weight
        )
        trial_benched = {
            a.agent_id for a in per_agent_eval
            if a.r2 < trial_demote_thresh
        }
        # Respect min_active — never bench everyone
        min_active = getattr(self.coordinator, "min_active", 2)
        if len(per_agent_eval) - len(trial_benched) < min_active:
            # Keep the best min_active agents active
            sorted_agents = sorted(per_agent_eval, key=lambda a: a.r2, reverse=True)
            keep = {a.agent_id for a in sorted_agents[:min_active]}
            trial_benched = {aid for aid in trial_benched if aid not in keep}

        trial_r2 = simulate_ensemble_r2(per_agent_r2, trial_benched, trial_bench_weight)

        accepted = (trial_r2 - base_r2) >= COORD_IMPROVEMENT_THRESHOLD
        if accepted:
            apply_coordinator_mutation(cp, param, new_val)
            sync_coordinator_params(self.coordinator, cp)

        rec = CoordinatorMutationRecord(
            batch_num  = batch_num,
            param_name = param,
            old_value  = float(old_val),
            new_value  = float(new_val),
            base_r2    = base_r2,
            trial_r2   = trial_r2,
            accepted   = accepted,
            regime     = regime,
        )
        self._evolution.record_coordinator(rec)

    def _auto_select_algorithm(self, batch_gen_factory) -> str:
        """
        AutoML: trial-train agents with each available algorithm on the first batch.
        Returns the algorithm name that achieves the best validation metric.
        """
        algos = ["lightgbm"]
        try:
            import xgboost  # noqa: F401
            algos.append("xgboost")
        except ImportError:
            pass
        algos += ["random_forest", "extra_trees"]

        self._log("\n  [AutoML] Trialling algorithms: " + ", ".join(algos))

        gen = batch_gen_factory()
        try:
            first_batch = next(iter(gen))
        except StopIteration:
            return "lightgbm"

        _tt = getattr(self.problem_spec, "target_type", "REGRESSION")

        best_algo = "lightgbm"
        best_score = -float("inf")

        for algo in algos:
            try:
                # Temporarily switch algorithm and train one agent as a probe
                saved_algo = self.algorithm
                self.algorithm = algo
                # Pick the first active agent as probe
                probe_agent = None
                for a in self.orchestrator.agents.values():
                    if a.cluster.is_active:
                        probe_agent = a
                        break
                if probe_agent is None:
                    self.algorithm = saved_algo
                    continue

                # Save & restore agent model so the trial doesn't pollute state
                saved_model     = probe_agent.model
                saved_trained   = probe_agent.is_trained
                saved_algorithm = probe_agent.algorithm

                r2, _, _ = self._train_one(probe_agent, first_batch)
                score = r2 if r2 is not None else -float("inf")
                self._log(f"  [AutoML]   {algo:18s}  val_metric={score:.4f}")

                if score > best_score:
                    best_score = score
                    best_algo  = algo

                # Restore probe agent state
                probe_agent.model     = saved_model
                probe_agent.is_trained = saved_trained
                probe_agent.algorithm  = saved_algorithm
                self.algorithm = saved_algo

            except Exception as e:
                self._log(f"  [AutoML]   {algo}: trial failed ({e})")

        self._log(f"  [AutoML] → Selected: {best_algo}  (val_metric={best_score:.4f})")
        return best_algo

    # ── LLM batch lesson ──────────────────────────────────────────────

    def _run_batch_debate(self, eval_result, agents, batch_num: int):
        """
        Run a single LLM debate call per batch. Instead of debating individual
        predictions (5% sampling), this analyzes per-agent performance on the
        entire validation set and outputs weight multipliers that apply to ALL
        predictions until the next batch.

        This is the key change that makes debate actually impact accuracy:
        one strategic decision per batch vs. thousands of micro-adjustments.
        """
        import json

        # Build per-agent performance summary
        per_agent = eval_result.per_agent
        if len(per_agent) < 2:
            return

        agent_summary = []
        for a in per_agent:
            agent = agents.get(a.agent_id)
            features = agent.feature_names if agent else []
            agent_summary.append({
                "agent_id": a.agent_id,
                "features": features[:8],
                "r2": round(a.r2, 4),
                "mae": round(a.mae, 4),
            })

        # Sort: best first
        agent_summary.sort(key=lambda x: -x["r2"])

        prompt = f"""You are optimizing a multi-agent prediction ensemble at batch {batch_num}.

Each agent specializes in different features. Here is their performance on the latest validation set:

{json.dumps(agent_summary, indent=2)}

Your job: assign a weight multiplier to each agent that maximizes ensemble accuracy.

Rules:
- Agents with higher R2 / lower MAE should get higher weights
- The best agent should get 1.2-1.5x weight boost
- The worst agent should get 0.4-0.7x weight reduction
- Agents very close in performance should get similar weights
- Be aggressive: big gaps in R2 deserve big weight differences

Respond with JSON only:
{{"weights": {{{", ".join(f'"{a["agent_id"]}": <float 0.3-1.5>' for a in agent_summary)}}}}}"""

        try:
            response = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.2,
            )
            raw = response.choices[0].message.content.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            parsed = json.loads(raw)
            weights = parsed.get("weights", {})

            # Validate and apply
            valid_weights = {}
            for aid, w in weights.items():
                if isinstance(w, (int, float)) and 0.1 <= w <= 2.0:
                    valid_weights[aid] = float(w)

            if valid_weights:
                self.orchestrator.batch_debate_weights = valid_weights
                weight_str = ", ".join(f"{k}={v:.2f}" for k, v in sorted(valid_weights.items()))
                self._log(f"  [BatchDebate] Weights: {weight_str}")
        except Exception as e:
            self._log(f"  [BatchDebate] LLM failed: {e}")

    def _generate_lesson(
        self,
        batch: BatchResult,
        eval_result,
        best_agent: str,
        worst_agent: str,
        regime: str,
    ) -> str:
        """
        Ask LLM: what did the swarm learn in this batch?

        The lesson is 1-2 sentences capturing:
          - Which agents were reliable and why
          - What data conditions (regime) drove the pattern
          - Any notable surprises vs prior batches

        Falls back to a rule-based summary if LLM is unavailable.
        """
        if not self.llm_client:
            return _rule_based_lesson(batch, eval_result, best_agent, worst_agent, regime)

        agent_lines = "\n".join(
            f"  {a.agent_id} [{a.cluster_type}]: MAE={a.mae:.4f}  R²={a.r2:.4f}"
            for a in eval_result.per_agent
        )

        # Inject prior lessons for same regime as context
        prior_lessons = ""
        if hasattr(self.orchestrator, "memory"):
            past = self.orchestrator.memory.get_lessons_for_regime(regime, max_lessons=2)
            if past:
                prior_lessons = "\nPrior lessons for this regime:\n" + "\n".join(
                    f"  Batch {l.batch_num}: {l.lesson_text}" for l in past
                )

        # Feature memory context
        fm_summary = self._evolution.feature_memory.summary_for_llm(top_n=5)

        # Anchor agent top features
        agents_dict = self.orchestrator.agents
        anchor_agent = agents_dict.get("agent_1") or next(
            (a for a in agents_dict.values() if a.cluster.cluster_id == 1), None
        )
        anchor_top_str = ""
        if anchor_agent and anchor_agent.cluster.top_features:
            anchor_top_str = "\nAnchor agent (all features) top features: " + ", ".join(
                f"{f}({w:.3f})" for f, w in anchor_agent.cluster.top_features[:3]
            )

        # Per-agent feature counts
        feat_counts = ", ".join(
            f"{a.agent_id}:{len(a.cluster.features)}"
            for a in agents_dict.values()
            if a.cluster.is_active
        )

        prompt = (
            f"Swarm training — batch {batch.batch_num}/{batch.total_batches}.\n"
            f"Problem type: {self.problem_spec.problem_type} / "
            f"{self.problem_spec.target_type}\n"
            f"Data regime: {regime}  "
            f"(volatility={batch.context.get('y_cv', 0):.3f}, "
            f"n_rows={len(batch.X_train)})\n"
            f"{prior_lessons}\n\n"
            f"Agent performance this batch:\n{agent_lines}\n"
            f"Best: {best_agent}   Worst: {worst_agent}\n"
            f"Feature counts per agent: {feat_counts}{anchor_top_str}\n"
            f"{fm_summary}\n\n"
            "In 1-2 sentences: what did the swarm learn? Focus on which agents "
            "or feature types were reliable, what data conditions drove this, "
            "and whether this matches or contradicts prior lessons for this regime. "
            "This is stored as training memory — be specific and concise."
        )
        try:
            resp = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=120,
                temperature=0.2,
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            return _rule_based_lesson(batch, eval_result, best_agent, worst_agent, regime)

    # ── Checkpointing ─────────────────────────────────────────────────

    def _checkpoint(self, agents: dict, label) -> None:
        if not self.save_dir:
            return
        for aid, agent in agents.items():
            if agent.is_trained:
                save_agent(agent, self.save_dir / f"{aid}_batch_{label}")

    def _restore_best_checkpoint(self, agents: dict, save_dir: Path) -> None:
        """Load model weights from the best-batch checkpoint into live agents."""
        restored = 0
        for aid, agent in agents.items():
            best_path = save_dir / f"{aid}_batch_best"
            if best_path.exists():
                try:
                    load_agent_model(agent, best_path)
                    restored += 1
                except Exception as e:
                    self._log(f"  [Checkpoint] Warning: could not restore {aid}: {e}")
        if restored:
            self._log(f"  [Checkpoint] Restored {restored} agents from best-batch {self._best_batch_num}"
                      f" (val_r2={self._best_val_r2:.4f})")

    # ── Logging ───────────────────────────────────────────────────────

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)


# ── Helpers ───────────────────────────────────────────────────────────

def _batch_regime(batch: BatchResult) -> str:
    """
    Derive a short regime label from batch statistics.
    Used to key BatchLessons in OrchestratorMemory so the system can
    retrieve relevant past experience at inference time.

    Format: <volatility>.<phase>.<balance>
      volatility: volatile | mid_vol | stable   (based on y_cv)
      phase:      early | mid | late             (position in training run)
      balance:    imbalanced | balanced | regression
    """
    ctx   = batch.context
    y_cv  = float(ctx.get("y_cv", 0))
    bnum  = batch.batch_num
    total = batch.total_batches
    pos   = float(ctx.get("positive_rate", 1.0))

    volatility = (
        "volatile"  if y_cv > 0.5  else
        "mid_vol"   if y_cv > 0.2  else
        "stable"
    )
    phase = (
        "early" if bnum <= total * 0.33 else
        "mid"   if bnum <= total * 0.67 else
        "late"
    )
    balance = (
        "regression"  if pos >= 1.0             else
        "imbalanced"  if pos < 0.2 or pos > 0.8 else
        "balanced"
    )
    return f"{volatility}.{phase}.{balance}"


def _rule_based_lesson(batch, eval_result, best_agent, worst_agent, regime) -> str:
    """Fallback lesson when LLM is unavailable."""
    return (
        f"Batch {batch.batch_num}: regime={regime}  "
        f"MAE={eval_result.mae:.4f}  R²={eval_result.r2:.4f}. "
        f"Best={best_agent}  Worst={worst_agent}."
    )


# ── Factory ───────────────────────────────────────────────────────────

def make_trainer(
    orchestrator,
    coordinator,
    problem_spec,
    llm_client=None,
    save_dir: Optional[str] = None,
    warmstart_rounds: int = 100,
    coldstart_rounds: int = 300,
    checkpoint_interval: int = 10,
    enable_evolution: bool = True,
    evolution_path: Optional[str] = None,
    stop_mode: str = "convergence",
    time_budget_seconds: Optional[float] = None,
    max_batches: Optional[int] = None,
    convergence_window: int = 5,
    min_batches: int = 10,
    min_r2_gain: float = 0.005,
    min_acceptance_rate: float = 0.05,
    progress_hook=None,
    algorithm: str = "lightgbm",
    mutation_adaptive: bool   = True,
    mutation_p_hyperparam: float = 0.40,
    mutation_p_transform: float  = 0.20,
    mutation_p_algorithm: float  = 0.15,
    mutation_p_derived_feature: float = _P_DERIVED,
    mutation_p_feature_set: float = _P_FEATURE_SET,
    categorical_cols: Optional[list] = None,
    # MiroFish-inspired options
    enable_interrogation: bool = False,
    interrogation_interval: int = 3,
    enable_report: bool = False,
) -> BatchTrainer:
    """
    Factory: build a BatchTrainer configured for the given ProblemSpec.

    This is the single entry point used by run_batched.py.
    """
    trainer = BatchTrainer(
        orchestrator        = orchestrator,
        coordinator         = coordinator,
        problem_spec        = problem_spec,
        llm_client          = llm_client,
        save_dir            = save_dir,
        warmstart_rounds    = warmstart_rounds,
        coldstart_rounds    = coldstart_rounds,
        checkpoint_interval = checkpoint_interval,
        enable_evolution    = enable_evolution,
        evolution_path      = evolution_path,
        stop_mode           = stop_mode,
        time_budget_seconds = time_budget_seconds,
        max_batches         = max_batches,
        convergence_window  = convergence_window,
        min_batches         = min_batches,
        min_r2_gain         = min_r2_gain,
        min_acceptance_rate = min_acceptance_rate,
        progress_hook       = progress_hook,
        algorithm           = algorithm,
        mutation_adaptive           = mutation_adaptive,
        mutation_p_hyperparam       = mutation_p_hyperparam,
        mutation_p_transform        = mutation_p_transform,
        mutation_p_algorithm        = mutation_p_algorithm,
        mutation_p_derived_feature  = mutation_p_derived_feature,
        mutation_p_feature_set      = mutation_p_feature_set,
        categorical_cols            = categorical_cols,
        enable_interrogation        = enable_interrogation,
        interrogation_interval      = interrogation_interval,
        enable_report               = enable_report,
    )
    evo_str = f"evolution ON (path={evolution_path})" if enable_evolution else "evolution OFF"
    print(f"  Trainer: algo={algorithm}, warm={warmstart_rounds} rounds/batch, "
          f"cold={coldstart_rounds} rounds (first batch), "
          f"checkpoint every {checkpoint_interval} batches, {evo_str}, "
          f"stop_mode={stop_mode}")
    return trainer
