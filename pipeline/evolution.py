"""
pipeline/evolution.py — Evolutionary hyperparameter mutation for SwarmPred.

Each active agent carries a set of mutable LightGBM hyperparameters.
After every training batch the BatchTrainer:
  1. Proposes a single-param mutation for each active agent.
  2. Branches from the just-trained model (init_model=) for TRIAL_ROUNDS.
  3. Accepts the mutation if validation R² improves by IMPROVEMENT_THRESHOLD.
  4. Records every trial (accepted or rejected) in EvolutionMemory.

Every PLAYBOOK_INTERVAL batches an LLM curator synthesises WHY recent
accepted mutations worked — distilling reusable rules ("reducing
learning_rate in volatile late-phase batches improves agent_1's R² by
consistently ~0.05").  These playbook entries are stored in
OrchestratorMemory as batch lessons so they compound across runs.

Design notes
────────────
- Only ONE param is mutated per agent per batch (keeps records interpretable).
- Mutations branch from the trained model; TRIAL_ROUNDS is small (30) so
  the cost is ~10% extra training time.
- Hyperparams are stored in the trainer (Dict[agent_id → AgentHyperparams]),
  not on the SwarmAgent, so no changes to agents.py are needed.
- The improvement gate (IMPROVEMENT_THRESHOLD=0.005) prevents noise-driven
  churn — a mutation must earn its keep.
"""

import json
import random
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Tuple, Dict


# ── Constants ─────────────────────────────────────────────────────────

TRIAL_ROUNDS          = 30      # extra LightGBM rounds for mutation trial
IMPROVEMENT_THRESHOLD = 0.005   # minimum ΔR² to accept a mutation
PLAYBOOK_INTERVAL     = 3       # curate playbook every N batches

# LightGBM hyperparameter bounds
_LR_BOUNDS  = (0.005, 0.25)     # learning_rate
_NL_BOUNDS  = (15,    127)      # num_leaves
_FF_BOUNDS  = (0.50,  1.00)     # feature_fraction
_BF_BOUNDS  = (0.50,  1.00)     # bagging_fraction

# Coordinator parameter bounds
_DEMOTE_R2_BOUNDS   = (-0.30,  0.10)   # demote_r2_threshold
_DEMOTE_WIN_BOUNDS  = (1,      5)      # demote_window
_RESTORE_R2_BOUNDS  = (0.02,   0.40)   # restore_r2_threshold
_RESTORE_WIN_BOUNDS = (1,      6)      # restore_window
_BENCH_W_BOUNDS     = (0.01,   0.20)   # benched_weight

COORD_IMPROVEMENT_THRESHOLD = 0.005    # min Δensemble-R² to accept coordinator mutation

# Algorithm options for per-agent algorithm evolution
ALGORITHM_OPTIONS = ["lightgbm", "xgboost", "random_forest", "extra_trees", "h2o_automl"]

# Feature transform options for per-agent transform evolution
# diff1: first difference (rate-of-change, great for time-series momentum)
# reciprocal: 1/(|x|+1) (compresses large values, useful for ratio features)
TRANSFORM_OPTIONS = ["log1p", "sqrt", "square", "clip_iqr", "rank", "diff1", "reciprocal"]

# Mutation type probabilities (must sum to 1.0)
_P_HYPERPARAM  = 0.40   # classic LightGBM hyperparameter change
_P_TRANSFORM   = 0.20   # try a feature transform on one feature
_P_ALGORITHM   = 0.15   # try switching algorithm entirely
_P_DERIVED     = 0.10   # LLM-proposed derived feature (new column via expression)
_P_FEATURE_SET = 0.15   # LLM-directed feature subset reassignment


# ── Hyperparameters ───────────────────────────────────────────────────

@dataclass
class AgentHyperparams:
    """Mutable LightGBM hyperparameters for one SwarmAgent."""
    learning_rate:    float = 0.050
    num_leaves:       int   = 31
    feature_fraction: float = 0.80
    bagging_fraction: float = 0.80

    def to_lgb(self) -> dict:
        return {
            "learning_rate":    self.learning_rate,
            "num_leaves":       self.num_leaves,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
        }

    def summary(self) -> str:
        return (f"lr={self.learning_rate:.4f}  "
                f"leaves={self.num_leaves}  "
                f"ff={self.feature_fraction:.2f}  "
                f"bf={self.bagging_fraction:.2f}")


def propose_mutation(
    hp: AgentHyperparams,
    rng: random.Random,
) -> Tuple[str, float, float]:
    """
    Propose a single-param perturbation.
    Does NOT modify hp in place.
    Returns (param_name, old_value, new_value).
    """
    param = rng.choice(["learning_rate", "num_leaves", "feature_fraction", "bagging_fraction"])

    if param == "learning_rate":
        old = hp.learning_rate
        new = float(np.clip(old * rng.uniform(0.70, 1.40), *_LR_BOUNDS))
        new = round(new, 4)

    elif param == "num_leaves":
        old = float(hp.num_leaves)
        delta = rng.choice([-16, -8, -4, 4, 8, 16])
        new = float(int(np.clip(hp.num_leaves + delta, *_NL_BOUNDS)))

    elif param == "feature_fraction":
        old = hp.feature_fraction
        new = float(np.clip(old + rng.uniform(-0.10, 0.10), *_FF_BOUNDS))
        new = round(new, 2)

    else:  # bagging_fraction
        old = hp.bagging_fraction
        new = float(np.clip(old + rng.uniform(-0.10, 0.10), *_BF_BOUNDS))
        new = round(new, 2)

    return param, old, new


def propose_algorithm_mutation(
    current_algo: str,
    rng: random.Random,
) -> Tuple[str, float, float, str]:
    """
    Propose switching to a different algorithm.
    Returns (param_name, old_idx, new_idx, new_algo_name).
    old_idx/new_idx encode the algorithm as its position in ALGORITHM_OPTIONS.
    """
    options = [a for a in ALGORITHM_OPTIONS if a != current_algo]
    new_algo = rng.choice(options)
    old_idx = float(ALGORITHM_OPTIONS.index(current_algo) if current_algo in ALGORITHM_OPTIONS else 0)
    new_idx = float(ALGORITHM_OPTIONS.index(new_algo))
    return "algorithm", old_idx, new_idx, new_algo


def propose_transform_mutation(
    feature_names: list,
    agent_transforms: dict,
    rng: random.Random,
) -> Tuple[str, float, float, str, str]:
    """
    Propose applying a new transform to one feature in the agent's cluster.
    Picks a feature that doesn't yet have a transform (prefers untransformed).
    Returns (param_name, old_encoded, new_encoded, feat_name, transform_name).
    param_name encodes as 'transform:{transform}:{feature}'.
    """
    if not feature_names:
        return None, None, None, None, None
    # Prefer features without transforms
    untransformed = [f for f in feature_names if f not in agent_transforms]
    pool = untransformed[:30] if untransformed else feature_names[:30]
    feat = rng.choice(pool)
    current_tfm = agent_transforms.get(feat)
    options = [t for t in TRANSFORM_OPTIONS if t != current_tfm]
    new_tfm = rng.choice(options)
    param_name = f"transform:{new_tfm}:{feat}"
    return param_name, 0.0, 1.0, feat, new_tfm


def guided_propose_mutation(
    hp: AgentHyperparams,
    agent_id: str,
    agent_type: str,
    rng: random.Random,
    evolution_memory: Optional["EvolutionMemory"] = None,
    agent_algorithm: str = "lightgbm",
    agent_feature_names: list = None,
    agent_transforms: dict = None,
    mutation_adaptive: bool = True,
    p_hyperparam: float = _P_HYPERPARAM,
    p_transform: float  = _P_TRANSFORM,
    p_algorithm: float  = _P_ALGORITHM,
    p_derived: float    = _P_DERIVED,
    p_feature_set: float = _P_FEATURE_SET,
    is_anchor: bool     = False,
) -> Tuple[str, float, float]:
    """
    Guided version of propose_mutation.
    Priority:
      0. Probabilistic mutation type selection (algorithm / transform / hyperparam / derived_feature / feature_set)
      1. Near-miss retry — amplify a previous near-miss by 20% magnitude
      2. LLM directive   — bias toward the param the curator suggested
      3. Random          — fallback to propose_mutation()
    """
    agent_feature_names = agent_feature_names or []
    agent_transforms    = agent_transforms or {}

    if evolution_memory is not None:
        mtype = evolution_memory.sample_mutation_type(
            p_hyperparam, p_transform, p_algorithm, mutation_adaptive, rng,
            p_derived=p_derived,
            p_feature_set=p_feature_set,
        )
    else:
        roll = rng.random()
        if roll < p_algorithm:
            mtype = "algorithm"
        elif roll < p_algorithm + p_transform:
            mtype = "transform"
        elif roll < p_algorithm + p_transform + p_derived:
            mtype = "derived_feature"
        elif roll < p_algorithm + p_transform + p_derived + p_feature_set:
            mtype = "feature_set"
        else:
            mtype = "hyperparam"

    # Anchor agent is immutable — never mutate its feature set
    if mtype == "feature_set" and is_anchor:
        mtype = "hyperparam"

    if mtype == "algorithm":
        param, old, new, _ = propose_algorithm_mutation(agent_algorithm, rng)
        return param, old, new

    elif mtype == "derived_feature":
        # Priority 1: cross-agent broadcast — did another agent find a compatible expression?
        if evolution_memory is not None:
            candidate = evolution_memory.get_derived_feature_candidate(
                agent_id, set(agent_feature_names)
            )
            if candidate:
                return f"derived:{candidate.expr}", 0.0, 1.0
        # Priority 2: LLM proposal
        if evolution_memory is not None and evolution_memory.llm_client is not None:
            accepted_exprs = [
                r.expr for r in evolution_memory.accepted_derived_features[-10:]
            ]
            expr = propose_derived_feature(
                agent_feature_names,
                agent_type,
                getattr(evolution_memory, "_target_info", {}),
                evolution_memory.llm_client,
                rng,
                accepted_exprs,
            )
            if expr:
                return f"derived:{expr}", 0.0, 1.0
        # Fall through: LLM unavailable or returned nothing → use hyperparam instead
        mtype = "hyperparam"

    elif mtype == "transform":
        param, old, new, _, _ = propose_transform_mutation(agent_feature_names, agent_transforms, rng)
        if param is not None:
            return param, old, new
        # fall through to hyperparam if transform proposal failed

    elif mtype == "feature_set":
        # Signal caller to run feature_set mutation via sentinel return value.
        # The actual feature list proposal happens in _try_feature_set_mutation (trainer.py)
        # which has access to all_features, FeatureMemory, and the LLM client.
        return "feature_set", 0.0, 0.0

    if evolution_memory is not None:
        # 1. Near-miss retry
        nm = evolution_memory.get_near_miss(agent_id)
        if nm is not None:
            nm.retry_count += 1
            old = getattr(hp, nm.param_name) if nm.param_name != "num_leaves" else float(hp.num_leaves)
            # Amplify the direction of the original near miss by 20%
            direction = nm.new_value - nm.old_value
            amplified = old + direction * 1.20
            # Clamp to bounds
            bounds_map = {
                "learning_rate": _LR_BOUNDS,
                "num_leaves": _NL_BOUNDS,
                "feature_fraction": _FF_BOUNDS,
                "bagging_fraction": _BF_BOUNDS,
            }
            lo, hi = bounds_map.get(nm.param_name, (-1e9, 1e9))
            new_val = float(np.clip(amplified, lo, hi))
            if nm.param_name == "num_leaves":
                new_val = float(int(round(new_val)))
            else:
                new_val = round(new_val, 4)
            return nm.param_name, old, new_val

        # 2. LLM directive — bias param selection
        directive = evolution_memory.get_mutation_directive(agent_type)
        if directive:
            params = ["learning_rate", "num_leaves", "feature_fraction", "bagging_fraction"]
            # Check if directive mentions any param name
            preferred = [p for p in params if p in directive.lower()]
            if preferred:
                # 70% chance to follow directive, 30% random
                if rng.random() < 0.70:
                    param_choice = rng.choice(preferred)
                    # Build a targeted mutation
                    if param_choice == "learning_rate":
                        old = hp.learning_rate
                        new = float(np.clip(old * rng.uniform(0.70, 1.40), *_LR_BOUNDS))
                        return param_choice, old, round(new, 4)
                    elif param_choice == "num_leaves":
                        old = float(hp.num_leaves)
                        delta = rng.choice([-16, -8, -4, 4, 8, 16])
                        new = float(int(np.clip(hp.num_leaves + delta, *_NL_BOUNDS)))
                        return param_choice, old, new
                    elif param_choice == "feature_fraction":
                        old = hp.feature_fraction
                        new = float(np.clip(old + rng.uniform(-0.10, 0.10), *_FF_BOUNDS))
                        return param_choice, old, round(new, 2)
                    else:
                        old = hp.bagging_fraction
                        new = float(np.clip(old + rng.uniform(-0.10, 0.10), *_BF_BOUNDS))
                        return param_choice, old, round(new, 2)

    # 3. Fallback: random
    return propose_mutation(hp, rng)


def apply_mutation(hp: AgentHyperparams, param: str, new_val) -> None:
    """Write an accepted mutation back to hp in place."""
    if param == "learning_rate":
        hp.learning_rate = float(new_val)
    elif param == "num_leaves":
        hp.num_leaves = int(new_val)
    elif param == "feature_fraction":
        hp.feature_fraction = float(new_val)
    elif param == "bagging_fraction":
        hp.bagging_fraction = float(new_val)


# ── Coordinator parameters ────────────────────────────────────────────

@dataclass
class CoordinatorParams:
    """
    Mutable coordinator pruning thresholds — evolved alongside agent hyperparams.

    Trial evaluation: after each batch we have per-agent R² values.
    We simulate "what ensemble R² would result if we applied these thresholds
    this batch?" using weighted per-agent R²: active agents get weight 1.0,
    benched agents get benched_weight. Accept if Δensemble-R² > threshold.
    """
    demote_r2_threshold:  float = -0.10
    demote_window:        int   = 2
    restore_r2_threshold: float = 0.10
    restore_window:       int   = 2
    benched_weight:       float = 0.05

    def summary(self) -> str:
        return (f"demote_r2={self.demote_r2_threshold:.3f}  "
                f"demote_win={self.demote_window}  "
                f"restore_r2={self.restore_r2_threshold:.3f}  "
                f"restore_win={self.restore_window}  "
                f"bench_w={self.benched_weight:.2f}")


def propose_coordinator_mutation(
    cp: CoordinatorParams,
    rng: random.Random,
) -> Tuple[str, float, float]:
    """
    Propose a single-param perturbation to coordinator thresholds.
    Does NOT modify cp in place.
    Returns (param_name, old_value, new_value).
    """
    param = rng.choice([
        "demote_r2_threshold", "demote_window",
        "restore_r2_threshold", "restore_window",
        "benched_weight",
    ])

    if param == "demote_r2_threshold":
        old = cp.demote_r2_threshold
        new = float(np.clip(old + rng.uniform(-0.05, 0.05), *_DEMOTE_R2_BOUNDS))
        new = round(new, 3)

    elif param == "demote_window":
        old = float(cp.demote_window)
        delta = rng.choice([-1, 1])
        new = float(int(np.clip(cp.demote_window + delta, *_DEMOTE_WIN_BOUNDS)))

    elif param == "restore_r2_threshold":
        old = cp.restore_r2_threshold
        new = float(np.clip(old + rng.uniform(-0.05, 0.05), *_RESTORE_R2_BOUNDS))
        new = round(new, 3)

    elif param == "restore_window":
        old = float(cp.restore_window)
        delta = rng.choice([-1, 1])
        new = float(int(np.clip(cp.restore_window + delta, *_RESTORE_WIN_BOUNDS)))

    else:  # benched_weight
        old = cp.benched_weight
        new = float(np.clip(old + rng.uniform(-0.02, 0.02), *_BENCH_W_BOUNDS))
        new = round(new, 3)

    return param, old, new


def apply_coordinator_mutation(cp: CoordinatorParams, param: str, new_val) -> None:
    """Write an accepted coordinator mutation back to cp in place."""
    if param == "demote_r2_threshold":
        cp.demote_r2_threshold = float(new_val)
    elif param == "demote_window":
        cp.demote_window = int(new_val)
    elif param == "restore_r2_threshold":
        cp.restore_r2_threshold = float(new_val)
    elif param == "restore_window":
        cp.restore_window = int(new_val)
    elif param == "benched_weight":
        cp.benched_weight = float(new_val)


def sync_coordinator_params(coordinator, cp: CoordinatorParams) -> None:
    """Push evolved CoordinatorParams back onto the live SwarmCoordinator."""
    coordinator.demote_r2_threshold  = cp.demote_r2_threshold
    coordinator.demote_window        = cp.demote_window
    coordinator.restore_r2_threshold = cp.restore_r2_threshold
    coordinator.restore_window       = cp.restore_window
    coordinator.benched_weight       = cp.benched_weight


def simulate_ensemble_r2(
    per_agent_r2: List[Tuple[str, float]],
    benched_ids: set,
    benched_weight: float,
) -> float:
    """
    Approximate ensemble R² given per-agent R² values and a set of benched agents.
    Uses a weighted mean of per-agent R²:
      active agents  → weight 1.0
      benched agents → weight benched_weight
    """
    if not per_agent_r2:
        return 0.0
    total_w, total_wr2 = 0.0, 0.0
    for aid, r2 in per_agent_r2:
        w = benched_weight if aid in benched_ids else 1.0
        total_w   += w
        total_wr2 += w * r2
    return total_wr2 / total_w if total_w > 0 else 0.0


# ── Coordinator mutation record ────────────────────────────────────────

@dataclass
class CoordinatorMutationRecord:
    batch_num:   int
    param_name:  str
    old_value:   float
    new_value:   float
    base_r2:     float     # ensemble R² under current params
    trial_r2:    float     # ensemble R² under mutated params
    accepted:    bool
    regime:      str


# ── Mutation record ───────────────────────────────────────────────────

@dataclass
class MutationRecord:
    batch_num:     int
    agent_id:      str
    cluster_type:  str
    param_name:    str
    old_value:     float
    new_value:     float
    base_r2:       float
    trial_r2:      float
    accepted:      bool
    regime:        str
    mutation_type: str = "hyperparam"  # hyperparam | algorithm | transform


@dataclass
class NearMissRecord:
    """Mutation that improved R² but fell below IMPROVEMENT_THRESHOLD — worth retrying."""
    batch_num:    int
    agent_id:     str
    cluster_type: str
    param_name:   str
    old_value:    float
    new_value:    float
    delta_r2:     float   # positive but < IMPROVEMENT_THRESHOLD
    regime:       str
    retry_count:  int = 0


@dataclass
class DerivedFeatureRecord:
    """
    A derived feature expression accepted by some agent that improved its R²/AUC.
    Stored in EvolutionMemory so other agents whose features overlap can trial it.
    """
    batch_num:    int
    agent_id:     str
    cluster_type: str
    expr:         str        # e.g. "income * rooms"
    col_name:     str        # e.g. "derived_0"
    delta_r2:     float
    feature_deps: list       # e.g. ["income", "rooms"]


@dataclass
class FeatureStats:
    """Per-feature importance tracking across all agents."""
    name: str
    usage_count: int = 0
    importance_ewma: float = 0.0   # alpha=0.3 EWA of normalized gain importance
    best_r2_when_used: float = -999.0
    last_batch_used: int = 0

    def update(self, importance: float, r2: float, batch_num: int, alpha: float = 0.3):
        self.usage_count += 1
        self.importance_ewma = alpha * importance + (1 - alpha) * self.importance_ewma
        if r2 > self.best_r2_when_used:
            self.best_r2_when_used = r2
        self.last_batch_used = batch_num


class FeatureMemory:
    """
    Tracks per-feature importance statistics across all agents and batches.
    Used by LLM prompts to reason about which features are driving performance.
    """

    def __init__(self):
        self.stats: Dict[str, FeatureStats] = {}

    def update_from_agent(
        self,
        agent_id: str,
        feature_names: list,
        importances: list,
        batch_num: int,
        agent_r2: float,
    ) -> None:
        """Record one agent's feature importances for this batch."""
        total = sum(importances) + 1e-9
        for fname, raw_imp in zip(feature_names, importances):
            norm_imp = float(raw_imp) / total
            if fname not in self.stats:
                self.stats[fname] = FeatureStats(name=fname)
            self.stats[fname].update(norm_imp, agent_r2, batch_num)

    def get_top_n(self, n: int, exclude: list = None) -> List[str]:
        """Return top-N feature names by importance_ewma (descending)."""
        excl = set(exclude or [])
        ranked = sorted(
            [s for s in self.stats.values() if s.name not in excl],
            key=lambda s: -s.importance_ewma,
        )
        return [s.name for s in ranked[:n]]

    def get_underused(self, n: int, min_usage: int = 2) -> List[str]:
        """Return N features with fewest trials (ascending usage_count)."""
        ranked = sorted(
            [s for s in self.stats.values() if s.usage_count <= min_usage],
            key=lambda s: s.usage_count,
        )
        return [s.name for s in ranked[:n]]

    def summary_for_llm(self, top_n: int = 10) -> str:
        """Compact text summary for LLM prompts."""
        if not self.stats:
            return "(no feature importance data yet)"
        top = sorted(self.stats.values(), key=lambda s: -s.importance_ewma)[:top_n]
        underused = sorted(self.stats.values(), key=lambda s: s.usage_count)[:5]
        top_str = ", ".join(f"{s.name}({s.importance_ewma:.3f})" for s in top)
        under_str = ", ".join(f"{s.name}({s.usage_count} uses)" for s in underused)
        return f"Top features by importance: {top_str}\nUnderused features (low trials): {under_str}"

    def to_dict(self) -> dict:
        return {k: vars(v) for k, v in self.stats.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureMemory":
        fm = cls()
        for k, v in d.items():
            fs = FeatureStats(**{kk: vv for kk, vv in v.items()})
            fm.stats[k] = fs
        return fm


def llm_propose_feature_set(
    agent_id: str,
    current_features: list,
    all_features: list,
    feature_memory: "FeatureMemory",
    agent_r2_trend: list,
    target_info: dict,
    llm_client,
    rng: random.Random,
) -> Optional[list]:
    """
    Ask the LLM to propose a new feature subset for this agent.

    Returns a validated list of feature names (all in all_features), or None on failure.
    Fallback (no LLM): random add/drop 1-3 features using FeatureMemory signal.
    """
    if not all_features:
        return None

    # Fallback: FeatureMemory-guided random add/drop
    if llm_client is None:
        result = list(current_features)
        top_features = feature_memory.get_top_n(5, exclude=current_features)
        underused    = feature_memory.get_underused(5)
        low_imp = [
            s.name for s in sorted(feature_memory.stats.values(), key=lambda s: s.importance_ewma)
            if s.name in current_features
        ][:3]
        add_pool = list({*top_features, *underused} - set(current_features))
        # If FeatureMemory is sparse, fall back to random sample from all_features
        if not add_pool:
            add_pool = [f for f in all_features if f not in set(current_features)]
        n_add  = rng.randint(1, min(3, max(1, len(add_pool))))
        n_drop = rng.randint(0, min(2, len(low_imp)))
        if add_pool:
            for f in rng.sample(add_pool, min(n_add, len(add_pool))):
                if f in all_features:
                    result.append(f)
        if n_drop and low_imp:
            for f in rng.sample(low_imp, min(n_drop, len(low_imp))):
                if f in result and len(result) > 2:
                    result.remove(f)
        result = [f for f in result if f in all_features]
        return result if result and set(result) != set(current_features) else None

    target_name   = target_info.get("name", "target")
    problem_type  = target_info.get("problem", "CROSS_SECTIONAL")
    metric        = "AUC" if target_info.get("type", "REGRESSION") in ("BINARY_CLASS", "MULTI_CLASS") else "R²"
    trend_str     = ", ".join(f"{r:.3f}" for r in agent_r2_trend[-5:]) if agent_r2_trend else "no data"

    prompt = (
        f"Problem: predict {target_name} ({problem_type})\n"
        f"All available features: {all_features}\n"
        f"Your current features: {current_features}\n"
        f"Feature importance memory:\n{feature_memory.summary_for_llm()}\n"
        f"Your {metric} trend (last 5 batches): [{trend_str}]\n\n"
        f"Goal: maximize {metric} as fast as possible.\n"
        f"Suggest a new feature list for this agent. You may add, remove, or completely restructure.\n"
        f"Agent 1 always holds all features — you don't need to include everything.\n"
        f"Reply with ONLY a JSON list of feature names: [\"feat_a\", \"feat_b\", ...]"
    )

    try:
        resp = llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.3,
        )
        content = resp.choices[0].message.content.strip()
        # Extract JSON list
        import re as _re
        match = _re.search(r'\[.*\]', content, _re.DOTALL)
        if not match:
            return None
        proposed = json.loads(match.group())
        if not isinstance(proposed, list):
            return None
        # Validate: all names must be in all_features
        validated = [f for f in proposed if f in all_features]
        if len(validated) < 2:
            return None
        return validated
    except Exception:
        return None


def propose_derived_feature(
    feature_names: list,
    agent_type: str,
    target_info: dict,
    llm_client,
    rng: random.Random,
    accepted_exprs: list = None,
) -> Optional[str]:
    """
    Ask the LLM to propose ONE derived feature expression for this agent.

    Returns the expression string (e.g. "log(income) * rooms") or None on any error.
    Prompt is deliberately short (~80 input tokens, 20-30 output).
    """
    if llm_client is None:
        return None

    accepted_exprs = accepted_exprs or []
    target_name = target_info.get("name", "target")
    target_type = target_info.get("type", "REGRESSION")
    feat_sample = feature_names[:12]

    already = ", ".join(accepted_exprs[-5:]) if accepted_exprs else "none"
    funcs   = "+, -, *, /, log(x), sqrt(x), abs(x), square(x)"

    prompt = (
        f"Features: {feat_sample}\n"
        f"Target: {target_name} ({target_type})\n"
        f"Agent type: {agent_type}\n"
        f"Already accepted expressions: {already}\n\n"
        f"Propose ONE new derived feature expression using only: {funcs}\n"
        f"Use only feature names from the list above.\n"
        f"Reply with ONLY the expression — no explanation, no quotes."
    )

    try:
        resp = llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=30,
            temperature=0.5,
        )
        expr = resp.choices[0].message.content.strip()
        # Basic sanity: must be non-empty and not multi-line
        expr = expr.split("\n")[0].strip()
        if not expr or len(expr) > 200:
            return None
        return expr
    except Exception:
        return None


# ── Evolution memory ──────────────────────────────────────────────────

class EvolutionMemory:
    """
    Records mutation history and curates a reusable playbook via LLM.

    Every PLAYBOOK_INTERVAL batches the LLM synthesises WHY accepted
    mutations worked, producing entries like:
      "Reducing learning_rate from 0.05 → 0.035 consistently helped
       temporal agents in volatile late-phase batches (+0.04 R²) because
       smaller steps avoid overshooting the seasonal signal."

    Playbook entries are stored both here (persisted to disk) and in
    OrchestratorMemory as batch lessons — so the next run starts with
    accumulated mutation wisdom instead of blind random search.
    """

    def __init__(
        self,
        persist_path: Optional[str] = None,
        playbook_interval: int = PLAYBOOK_INTERVAL,
        llm_client=None,
    ):
        self.persist_path      = Path(persist_path) if persist_path else None
        self.playbook_interval = playbook_interval
        self.llm_client        = llm_client

        self.mutations:   List[MutationRecord] = []
        self.coord_mutations: List[CoordinatorMutationRecord] = []
        self.playbook:    List[str] = []
        self._batches_since_playbook: int = 0
        self.near_misses: List[NearMissRecord] = []
        self.mutation_directives: dict = {}  # agent_type -> param hint from LLM
        # Derived features accepted by any agent (capped at 100, enables cross-agent broadcast)
        self.accepted_derived_features: List[DerivedFeatureRecord] = []
        # Context injected by trainer for LLM-based derived feature proposals
        self._target_info: dict = {}
        # Per-type acceptance tracking for adaptive sampling
        self.type_counts: dict = {
            "hyperparam":      {"attempts": 0, "accepted": 0},
            "transform":       {"attempts": 0, "accepted": 0},
            "algorithm":       {"attempts": 0, "accepted": 0},
            "derived_feature": {"attempts": 0, "accepted": 0},
            "feature_set":     {"attempts": 0, "accepted": 0},
        }
        # Feature importance memory (shared across all agents)
        self.feature_memory: FeatureMemory = FeatureMemory()
        # LLM coordinator feature directives: agent_id -> new feature list
        self.feature_directives: dict = {}
        # Coordinator rebalance audit trail
        self._rebalance_log: List[dict] = []

        if self.persist_path and self.persist_path.exists():
            self._load()

    # ── Public API ────────────────────────────────────────────────────

    def record(self, rec: MutationRecord) -> None:
        self.mutations.append(rec)
        mtype = getattr(rec, "mutation_type", "hyperparam")
        if mtype in self.type_counts:
            self.type_counts[mtype]["attempts"] += 1
            if rec.accepted:
                self.type_counts[mtype]["accepted"] += 1
        if len(self.mutations) > 2000:
            self.mutations = self.mutations[-2000:]
        self._save()

    def record_coordinator(self, rec: CoordinatorMutationRecord) -> None:
        self.coord_mutations.append(rec)
        if len(self.coord_mutations) > 500:
            self.coord_mutations = self.coord_mutations[-500:]
        self._save()

    def record_near_miss(self, rec: NearMissRecord) -> None:
        # Keep only last near miss per (agent_id, param_name)
        self.near_misses = [
            m for m in self.near_misses
            if not (m.agent_id == rec.agent_id and m.param_name == rec.param_name)
        ]
        self.near_misses.append(rec)
        if len(self.near_misses) > 200:
            self.near_misses = self.near_misses[-200:]

    def accept_derived_feature(self, rec: DerivedFeatureRecord) -> None:
        """Store an accepted derived feature so other agents can trial it."""
        self.accepted_derived_features.append(rec)
        if len(self.accepted_derived_features) > 100:
            self.accepted_derived_features = self.accepted_derived_features[-100:]
        self._save()

    def record_feature_rebalance(
        self,
        batch_num: int,
        agent_id: str,
        old_features: list,
        new_features: list,
        reason: str,
    ) -> None:
        """Store coordinator rebalance event for audit trail."""
        self._rebalance_log.append({
            "batch_num":    batch_num,
            "agent_id":     agent_id,
            "old_features": list(old_features),
            "new_features": list(new_features),
            "reason":       reason,
        })
        if len(self._rebalance_log) > 200:
            self._rebalance_log = self._rebalance_log[-200:]

    def get_derived_feature_candidate(
        self,
        agent_id: str,
        available_features: set,
    ) -> Optional[DerivedFeatureRecord]:
        """
        Return a derived feature expression accepted by ANOTHER agent
        whose feature_deps are all available to this agent.
        Enables lateral cross-agent communication without LLM cost.
        """
        candidates = [
            r for r in self.accepted_derived_features
            if r.agent_id != agent_id
            and all(dep in available_features for dep in r.feature_deps)
        ]
        if not candidates:
            return None
        # Pick highest delta_r2 candidate
        return max(candidates, key=lambda r: r.delta_r2)

    def get_near_miss(self, agent_id: str, max_retries: int = 3) -> Optional[NearMissRecord]:
        """Return a near miss for this agent that hasn't been retried too many times."""
        candidates = [m for m in self.near_misses
                      if m.agent_id == agent_id and m.retry_count < max_retries]
        if not candidates:
            return None
        return max(candidates, key=lambda m: m.delta_r2)

    def sample_mutation_type(
        self,
        p_hyperparam: float,
        p_transform: float,
        p_algorithm: float,
        adaptive: bool,
        rng: random.Random,
        p_derived: float = _P_DERIVED,
        p_feature_set: float = _P_FEATURE_SET,
    ) -> str:
        """
        Return "hyperparam" | "transform" | "algorithm" | "derived_feature" | "feature_set".
        adaptive=True  → Thompson Sampling using accumulated per-type acceptance counts.
        adaptive=False → Fixed probabilities.
        """
        if adaptive:
            samples = {}
            for mtype, p_prior in [
                ("hyperparam",      p_hyperparam),
                ("transform",       p_transform),
                ("algorithm",       p_algorithm),
                ("derived_feature", p_derived),
                ("feature_set",     p_feature_set),
            ]:
                counts   = self.type_counts.get(mtype, {"attempts": 0, "accepted": 0})
                alpha    = counts["accepted"] + 1
                beta_val = counts["attempts"] - counts["accepted"] + 1
                raw = rng.betavariate(alpha, beta_val)
                samples[mtype] = raw * p_prior * 3
            return max(samples, key=samples.get)
        else:
            roll = rng.random()
            if roll < p_algorithm:
                return "algorithm"
            elif roll < p_algorithm + p_transform:
                return "transform"
            elif roll < p_algorithm + p_transform + p_derived:
                return "derived_feature"
            elif roll < p_algorithm + p_transform + p_derived + p_feature_set:
                return "feature_set"
            return "hyperparam"

    def get_mutation_directive(self, agent_type: str) -> Optional[str]:
        """Return LLM-suggested param to try for this agent type (from last curation)."""
        return self.mutation_directives.get(agent_type)

    def on_batch_end(
        self,
        batch_num: int,
        regime: str,
        orchestrator_memory=None,
    ) -> Optional[str]:
        """
        Call after each batch completes.
        Triggers LLM playbook curation every playbook_interval batches.
        Stores the entry in OrchestratorMemory if provided.
        Returns the new playbook entry (or None if not curated this batch).
        """
        self._batches_since_playbook += 1
        if (self._batches_since_playbook >= self.playbook_interval
                and self.llm_client
                and self.mutations):
            entry = self._curate(batch_num, regime)
            if entry:
                self.playbook.append(entry)
                self._batches_since_playbook = 0
                self._save()

                if orchestrator_memory is not None:
                    orchestrator_memory.record_batch_lesson(
                        batch_num   = batch_num,
                        regime      = f"evolution.{regime}",
                        n_rows      = 0,
                        best_agent  = "evolution_curator",
                        worst_agent = "",
                        val_mae     = 0.0,
                        val_r2      = 0.0,
                        lesson_text = entry,
                    )
                return entry
        return None

    def batch_summary(self, batch_num: int) -> str:
        """Short text summary of agent + coordinator mutations tried in this batch."""
        lines = []

        batch_recs = [m for m in self.mutations if m.batch_num == batch_num]
        for m in batch_recs:
            sym = "✓" if m.accepted else "✗"
            lines.append(
                f"{m.agent_id}: {m.param_name} "
                f"{m.old_value:.4g}→{m.new_value:.4g} "
                f"(ΔR²={m.trial_r2 - m.base_r2:+.3f} {sym})"
            )

        coord_recs = [m for m in self.coord_mutations if m.batch_num == batch_num]
        for m in coord_recs:
            sym = "✓" if m.accepted else "✗"
            lines.append(
                f"coord: {m.param_name} "
                f"{m.old_value:.4g}→{m.new_value:.4g} "
                f"(Δens-R²={m.trial_r2 - m.base_r2:+.3f} {sym})"
            )

        return ("  Mutations: " + "  |  ".join(lines)) if lines else ""

    def get_playbook_context(self, n: int = 3) -> str:
        """Return last N playbook entries as a block for LLM injection."""
        recent = self.playbook[-n:]
        if not recent:
            return ""
        return "Prior evolution playbook:\n" + "\n".join(f"  • {e}" for e in recent)

    # ── LLM curator ──────────────────────────────────────────────────

    def _curate(self, batch_num: int, regime: str) -> Optional[str]:
        recent    = self.mutations[-50:]
        accepted  = [m for m in recent if m.accepted]
        rejected  = [m for m in recent if not m.accepted][:8]

        coord_recent   = self.coord_mutations[-20:]
        coord_accepted = [m for m in coord_recent if m.accepted]

        if not accepted and not coord_accepted:
            return None

        acc_lines = "\n".join(
            f"  {m.agent_id} [{m.cluster_type}] [{getattr(m, 'mutation_type', 'hyperparam')}]: {m.param_name} "
            f"{m.old_value:.4g}→{m.new_value:.4g}  "
            f"ΔR²={m.trial_r2 - m.base_r2:+.3f}  regime={m.regime}"
            for m in accepted
        ) or "  (none)"
        rej_lines = "\n".join(
            f"  {m.agent_id} [{getattr(m, 'mutation_type', 'hyperparam')}]: {m.param_name} "
            f"{m.old_value:.4g}→{m.new_value:.4g}  "
            f"ΔR²={m.trial_r2 - m.base_r2:+.3f}  regime={m.regime}"
            for m in rejected
        ) or "  (none)"
        coord_lines = "\n".join(
            f"  coord: {m.param_name} {m.old_value:.4g}→{m.new_value:.4g}  "
            f"Δens-R²={m.trial_r2 - m.base_r2:+.3f}  regime={m.regime}"
            for m in coord_accepted
        ) or "  (none)"

        # Include recent accepted derived features for context
        derived_lines = "\n".join(
            f"  {r.agent_id} [{r.cluster_type}]: {r.expr!r} → {r.col_name}  ΔR²={r.delta_r2:+.3f}"
            for r in self.accepted_derived_features[-5:]
        ) or "  (none)"

        prompt = (
            "You are a ML research curator for a swarm of prediction agents.\n"
            f"Current data regime: {regime}\n\n"
            "Accepted agent mutations (improved per-agent R²) — types: hyperparam | algorithm | transform | derived_feature:\n"
            f"{acc_lines}\n\n"
            f"Rejected agent mutations:\n{rej_lines}\n\n"
            f"Accepted coordinator threshold mutations (improved ensemble R²):\n{coord_lines}\n\n"
            f"Accepted derived features (new computed columns):\n{derived_lines}\n\n"
            "In 2-3 sentences: explain WHY the accepted mutations worked. "
            "Cover hyperparam changes, algorithm switches, feature transforms, and derived feature "
            "discoveries as separate mutation types if present. Cover both agent-level and coordinator-level changes. "
            "End with one line starting with 'DIRECTIVE:' listing agent_type:param pairs "
            "for what each agent type should try next, e.g. "
            "'DIRECTIVE: TEMPORAL:learning_rate, VOLUME:feature_fraction'"
        )
        try:
            resp = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=160,
                temperature=0.2,
            )
            content = resp.choices[0].message.content.strip()
            # Parse DIRECTIVE line if present
            for line in content.split("\n"):
                if line.strip().upper().startswith("DIRECTIVE:"):
                    directive_part = line.split(":", 1)[1].strip()
                    for item in directive_part.split(","):
                        item = item.strip()
                        if ":" in item:
                            atype, param = item.split(":", 1)
                            self.mutation_directives[atype.strip().upper()] = param.strip().lower()
                    break
            return content
        except Exception:
            return None

    # ── Persistence ───────────────────────────────────────────────────

    def _save(self) -> None:
        if not self.persist_path:
            return
        try:
            data = {
                "mutations":                [vars(m) for m in self.mutations[-500:]],
                "coord_mutations":          [vars(m) for m in self.coord_mutations[-200:]],
                "near_misses":              [vars(m) for m in self.near_misses[-200:]],
                "mutation_directives":      self.mutation_directives,
                "feature_directives":       self.feature_directives,
                "playbook":                 self.playbook,
                "type_counts":              self.type_counts,
                "accepted_derived_features": [vars(r) for r in self.accepted_derived_features],
                "feature_memory":           self.feature_memory.to_dict(),
            }
            self.persist_path.write_text(json.dumps(data, indent=2))
        except Exception:
            pass

    def _load(self) -> None:
        try:
            data = json.loads(self.persist_path.read_text())
            self.mutations = [
                MutationRecord(**{
                    k: v for k, v in m.items()
                    if k in MutationRecord.__dataclass_fields__
                })
                for m in data.get("mutations", [])
            ]
            self.coord_mutations = [
                CoordinatorMutationRecord(**{
                    k: v for k, v in m.items()
                    if k in CoordinatorMutationRecord.__dataclass_fields__
                })
                for m in data.get("coord_mutations", [])
            ]
            self.near_misses = [
                NearMissRecord(**{k: v for k, v in m.items() if k in NearMissRecord.__dataclass_fields__})
                for m in data.get("near_misses", [])
            ]
            self.mutation_directives = data.get("mutation_directives", {})
            self.feature_directives  = data.get("feature_directives", {})
            self.playbook = data.get("playbook", [])
            tc = data.get("type_counts", {})
            # Backfill keys for runs that predate these features
            self.type_counts = {
                "hyperparam":      tc.get("hyperparam",      {"attempts": 0, "accepted": 0}),
                "transform":       tc.get("transform",        {"attempts": 0, "accepted": 0}),
                "algorithm":       tc.get("algorithm",        {"attempts": 0, "accepted": 0}),
                "derived_feature": tc.get("derived_feature",  {"attempts": 0, "accepted": 0}),
                "feature_set":     tc.get("feature_set",      {"attempts": 0, "accepted": 0}),
            }
            self.accepted_derived_features = [
                DerivedFeatureRecord(**{
                    k: v for k, v in r.items()
                    if k in DerivedFeatureRecord.__dataclass_fields__
                })
                for r in data.get("accepted_derived_features", [])
            ]
            fm_data = data.get("feature_memory", {})
            if fm_data:
                try:
                    self.feature_memory = FeatureMemory.from_dict(fm_data)
                except Exception:
                    self.feature_memory = FeatureMemory()
        except Exception:
            pass
