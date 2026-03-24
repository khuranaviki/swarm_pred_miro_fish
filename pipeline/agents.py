"""
pipeline/agents.py

Each FeatureCluster spawns one SwarmAgent.
The agent owns:
  - A LightGBM model trained on its feature slice
  - An episodic memory of past predictions (full reasoning stored per episode)
  - A consolidated memory_summary updated every CONSOLIDATION_INTERVAL episodes
  - LLM-powered reasoning: structured JSON output with explicit llm_confidence
  - Confidence blending: 70% numerical (MAE-based) + 30% LLM self-assessment

LLM reasoning uses the OpenAI API (gpt-4o-mini for speed/cost).
Set ANTHROPIC_API_KEY in your environment before running.
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import lightgbm as lgb
from sklearn.preprocessing import StandardScaler

from openai import OpenAI

from .clusterer import FeatureCluster


# How often (in episodes with actuals) to trigger memory consolidation
CONSOLIDATION_INTERVAL = 10
# Weight of LLM self-assessed confidence vs numerical MAE-based confidence
LLM_CONFIDENCE_WEIGHT = 0.30
# Memory decay factor per batch (applied to older episodes)
MEMORY_DECAY_RATE = 0.85

# ── Agent Personas (MiroFish-inspired) ─────────────────────────────
# Each semantic cluster type gets a reasoning persona that shapes how
# the LLM reasons about predictions. This creates diversity of judgment,
# not just diversity of features.
AGENT_PERSONAS = {
    "TEMPORAL": (
        "You are a trend-following analyst. You trust recent temporal patterns "
        "and momentum. When recent lags are rising, you expect continuation. "
        "You are skeptical of sudden mean-reversion without clear catalysts."
    ),
    "VOLUME": (
        "You are a volume/activity specialist. You believe volume patterns "
        "precede price/value movements. Unusual volume is a leading signal. "
        "You give high weight to volume spikes and divergences."
    ),
    "STRUCTURAL": (
        "You are a structural analyst. You focus on stable, slow-moving features "
        "like ratios and proportions. You are conservative — you trust structural "
        "features over noisy signals and expect mean-reversion over time."
    ),
    "DEMAND": (
        "You are a demand-side analyst. You focus on features reflecting demand "
        "patterns and customer behavior. You weight recency heavily because "
        "demand shifts quickly."
    ),
    "EXTERNAL": (
        "You are a contrarian macro analyst. You weight external signals heavily "
        "and discount internal patterns when external conditions are abnormal. "
        "You expect regime shifts when external features deviate."
    ),
    "NOISE": (
        "You are a cautious analyst assigned to low-signal features. You give "
        "low confidence to your predictions and flag high uncertainty. "
        "Your main value is detecting when 'noise' features unexpectedly align."
    ),
}


# ── Data classes ─────────────────────────────────────────────────────

@dataclass
class EpisodeMemory:
    """One past prediction episode stored in agent memory."""
    run_id: int
    features_snapshot: dict[str, float]
    prediction: float
    consensus: float
    actual: Optional[float]
    error: Optional[float]
    confidence: float
    reasoning_summary: str          # full LLM reasoning (not truncated)
    llm_confidence: Optional[float] = None  # LLM self-assessed confidence
    # MiroFish-inspired temporal decay fields
    batch_num: int = 0              # which batch this episode belongs to
    is_expired: bool = False        # set True when regime changes
    decay_weight: float = 1.0       # decays over time: 1.0 → 0.5 → 0.25


@dataclass
class AgentPrediction:
    agent_id: str
    cluster_type: str
    prediction: float
    confidence: float
    feature_slice: dict[str, float]
    reasoning: str                          # LLM-generated explanation
    top_features_used: list[tuple[str, float]]   # (feature, shap-like importance)
    memory_used: int                        # how many past episodes influenced this
    llm_confidence: Optional[float] = None  # raw LLM self-assessed confidence
    uncertainty_sources: list[str] = field(default_factory=list)
    key_drivers: list[str] = field(default_factory=list)
    prob_vector: Optional[list] = None      # probability array for MULTI_CLASS / BINARY_CLASS


@dataclass
class SwarmAgent:
    agent_id: str
    cluster: FeatureCluster
    model: Optional[lgb.Booster] = None
    scaler: Optional[StandardScaler] = None
    memory: list[EpisodeMemory] = field(default_factory=list)
    train_mae: float = 0.0
    is_trained: bool = False
    feature_names: list[str] = field(default_factory=list)
    # Persisted LLM summary of patterns learned from past episodes
    memory_summary: str = ""
    memory_summary_run: int = 0     # run_id when summary was last updated
    # Coordinator-managed weight override (None = use confidence normally)
    weight_override: Optional[float] = None
    # Algorithm used to train this agent's model
    algorithm: str = "lightgbm"  # lightgbm | xgboost | random_forest | extra_trees | h2o_automl
    # Permanently-applied per-feature transforms discovered via evolution
    feature_transforms: dict = field(default_factory=dict)  # {feature_name: transform_name}
    # LLM-discovered derived feature expressions — {expr_str: col_name}
    derived_features: dict = field(default_factory=dict)


# ── Feature transform helper ──────────────────────────────────────────

def apply_feature_transforms(X_raw: np.ndarray, transforms: dict, feature_names: list) -> np.ndarray:
    """Apply per-feature transforms to raw feature matrix in-place-safe copy. Called before StandardScaler."""
    if not transforms:
        return X_raw
    X = X_raw.copy().astype(float)
    for feat, tfm in transforms.items():
        if feat not in feature_names:
            continue
        idx = feature_names.index(feat)
        col = X[:, idx]
        if tfm == "log1p":
            X[:, idx] = np.log1p(np.maximum(col, 0))
        elif tfm == "sqrt":
            X[:, idx] = np.sqrt(np.maximum(col, 0))
        elif tfm == "square":
            X[:, idx] = col ** 2
        elif tfm == "clip_iqr":
            q1, q3 = np.percentile(col, 25), np.percentile(col, 75)
            iqr = q3 - q1
            X[:, idx] = np.clip(col, q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        elif tfm == "rank":
            from scipy.stats import rankdata
            X[:, idx] = rankdata(col) / (len(col) + 1e-9)
        elif tfm == "diff1":
            # First difference: captures rate-of-change / momentum signals
            X[:, idx] = np.concatenate([[0.0], np.diff(col)])
        elif tfm == "reciprocal":
            # 1/(|x|+1): compresses large values, useful for ratio-like features
            X[:, idx] = 1.0 / (np.abs(col) + 1.0)
    return X


# ── Agent training ────────────────────────────────────────────────────

def train_agent(
    agent: SwarmAgent,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[np.ndarray] = None,
) -> SwarmAgent:
    """
    Train the LightGBM model on the agent's feature slice.
    Uses early stopping on val set if provided.
    """
    feats = agent.cluster.features
    # Only keep features that exist in training data
    feats = [f for f in feats if f in X_train.columns]
    agent.feature_names = feats

    if not feats:
        print(f"  [Agent {agent.agent_id}] No features in training data — skipping")
        return agent

    X_slice = X_train[feats].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_slice)
    agent.scaler = scaler

    params = {
        "objective":        "regression",
        "metric":           "mae",
        "learning_rate":    0.05,
        "num_leaves":       31,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq":     5,
        "min_child_samples": max(5, len(y_train) // 20),
        "verbose":          -1,
        "n_jobs":           -1,
    }

    train_data = lgb.Dataset(X_scaled, label=y_train)

    callbacks = [lgb.early_stopping(20, verbose=False), lgb.log_evaluation(period=-1)]

    if X_val is not None and y_val is not None and len(y_val) > 0:
        X_val_slice = X_val[feats].values
        X_val_scaled = scaler.transform(X_val_slice)
        val_data = lgb.Dataset(X_val_scaled, label=y_val, reference=train_data)
        model = lgb.train(
            params, train_data,
            num_boost_round=300,
            valid_sets=[val_data],
            callbacks=callbacks,
        )
    else:
        model = lgb.train(params, train_data, num_boost_round=200)

    agent.model = model
    agent.is_trained = True

    # Compute train MAE (multiclass predict returns (n, n_classes) — use error rate)
    preds = model.predict(X_scaled)
    if preds.ndim == 2:
        agent.train_mae = float(np.mean(np.argmax(preds, axis=1) != y_train))
    else:
        agent.train_mae = float(np.mean(np.abs(preds - y_train)))

    print(f"  [Agent {agent.agent_id} / {agent.cluster.agent_type}] "
          f"trained on {len(feats)} features, "
          f"MAE={agent.train_mae:.4f}")
    return agent


# ── Agent inference ──────────────────────────────────────────────────

def predict_with_agent(
    agent: SwarmAgent,
    row: dict[str, float],
    run_id: int,
    use_llm: bool = True,
    llm_client: Optional[OpenAI] = None,
) -> AgentPrediction:
    """
    Make a prediction for one row using this agent's LightGBM model.
    Then call the LLM to generate a reasoning explanation.
    """
    if not agent.is_trained or agent.model is None:
        return _fallback_prediction(agent, row, run_id)

    feats = agent.feature_names
    # Separate base features (from cluster) from derived col names
    base_feats = [f for f in feats if not f.startswith("derived_")]
    feature_slice = {f: float(row.get(f, 0.0)) for f in base_feats}
    X = np.array([[feature_slice[f] for f in base_feats]])

    # Apply derived features before single-feature transforms
    if agent.derived_features:
        from .safe_eval import _apply_derived_features
        X, feats = _apply_derived_features(X, base_feats, agent.derived_features)
    else:
        feats = list(base_feats)

    # Apply agent's learned feature transforms before scaling
    if agent.feature_transforms:
        X = apply_feature_transforms(X, agent.feature_transforms, feats)
    # H2O models bypass scaler and use H2OFrame directly
    if agent.algorithm == "h2o_automl":
        try:
            import h2o
            import pandas as pd
            row_df = pd.DataFrame(X, columns=feats)
            h2o_row = h2o.H2OFrame(row_df)
            preds_df = agent.model.predict(h2o_row).as_data_frame()
            if "p1" in preds_df.columns:
                raw_pred = float(preds_df["p1"].iloc[0])
                prob_vector = [float(preds_df["p0"].iloc[0]), raw_pred]
            else:
                raw_pred = float(preds_df["predict"].iloc[0])
                prob_vector = None
        except Exception:
            raw_pred = 0.0
            prob_vector = None
        # (skip feature importance for H2O in single-row predict path)
        return AgentPrediction(
            agent_id=agent.agent_id, cluster_type=agent.cluster.agent_type,
            raw_prediction=raw_pred, confidence=0.5, explanation="H2O AutoML prediction",
            feature_contributions={}, prob_vector=prob_vector,
        )

    X_scaled = agent.scaler.transform(X)

    # Sklearn classifiers expose predict_proba; LightGBM uses predict() only
    if hasattr(agent.model, 'predict_proba'):
        _p_proba = agent.model.predict_proba(X_scaled)   # (1, n_classes)
        prob_vector = _p_proba[0].tolist()
        if len(prob_vector) == 2:
            raw_pred = float(prob_vector[1])              # binary: prob of positive class
        else:
            raw_pred = float(int(np.argmax(prob_vector))) # multiclass: argmax
    else:
        _p = agent.model.predict(X_scaled)
        if _p.ndim == 2:
            # LightGBM multiclass returns (n, n_classes)
            prob_vector = _p[0].tolist()
            raw_pred = float(int(np.argmax(_p[0])))
        elif _p.ndim == 1 and len(_p) == 1:
            # LightGBM binary returns (n,) probabilities
            prob_vector = [1.0 - float(_p[0]), float(_p[0])]
            raw_pred = float(_p[0])
        else:
            prob_vector = None
            raw_pred = float(_p[0])

    # Feature importance from model
    if hasattr(agent.model, 'feature_importance'):
        # LightGBM native booster
        importances = agent.model.feature_importance(importance_type="gain")
    elif hasattr(agent.model, 'feature_importances_'):
        # sklearn-compatible (RF, ET, XGB sklearn API)
        importances = np.array(agent.model.feature_importances_)
    else:
        importances = np.ones(len(feats))
    total_imp = importances.sum() + 1e-9
    feat_imp = sorted(
        zip(feats, importances / total_imp),
        key=lambda x: -x[1]
    )[:3]

    # Numerical confidence: based on recent memory accuracy
    recent_mem = agent.memory[-20:] if agent.memory else []
    if len(recent_mem) >= 3:
        recent_errors = [abs(m.error) for m in recent_mem if m.error is not None]
        if recent_errors:
            target_range = np.ptp([m.prediction for m in recent_mem]) + 1e-9
            normalised_err = np.mean(recent_errors) / target_range
            numerical_confidence = max(0.30, min(0.95, 1.0 - normalised_err))
        else:
            numerical_confidence = 0.65
    else:
        numerical_confidence = 0.60

    # LLM reasoning — returns structured output including llm_confidence
    llm_confidence = None
    uncertainty_sources: list[str] = []
    key_drivers: list[str] = []

    if use_llm and llm_client is not None:
        reasoning, llm_confidence, key_drivers, uncertainty_sources = _llm_reason(
            agent, feature_slice, raw_pred, feat_imp, recent_mem, llm_client
        )
    else:
        reasoning = _rule_based_reasoning(agent, feature_slice, raw_pred, feat_imp)

    # Blend numerical and LLM confidence
    if llm_confidence is not None:
        confidence = (
            (1 - LLM_CONFIDENCE_WEIGHT) * numerical_confidence
            + LLM_CONFIDENCE_WEIGHT * llm_confidence
        )
        confidence = float(np.clip(confidence, 0.30, 0.95))
    else:
        confidence = numerical_confidence

    return AgentPrediction(
        agent_id=agent.agent_id,
        cluster_type=agent.cluster.agent_type,
        prediction=raw_pred,
        confidence=confidence,
        feature_slice=feature_slice,
        reasoning=reasoning,
        top_features_used=feat_imp,
        memory_used=len(recent_mem),
        llm_confidence=llm_confidence,
        uncertainty_sources=uncertainty_sources,
        key_drivers=key_drivers,
        prob_vector=prob_vector,
    )


# ── LLM reasoning ────────────────────────────────────────────────────

def _llm_reason(
    agent: SwarmAgent,
    feature_slice: dict[str, float],
    prediction: float,
    feat_imp: list[tuple[str, float]],
    recent_mem: list[EpisodeMemory],
    client: OpenAI,
) -> tuple[str, Optional[float], list[str], list[str]]:
    """
    Ask Claude to reason about this prediction using:
    - Current feature values and importances
    - Last 5 episode numbers + errors + their full prior reasoning
    - Consolidated memory_summary (patterns learned over many episodes)

    Returns (reasoning, llm_confidence, key_drivers, uncertainty_sources).
    Output is structured JSON for reliable parsing.
    """
    # Recent episodes: numbers + the reasoning the agent gave at that time
    if recent_mem:
        episode_context = "\n".join([
            f"  Run {m.run_id}: predicted={m.prediction:.2f}, "
            f"actual={round(m.actual, 2) if m.actual is not None else 'pending'}, "
            f"error={round(m.error, 2) if m.error is not None else 'pending'}, "
            f"confidence={m.confidence:.2f}\n"
            f"  reasoning: \"{m.reasoning_summary}\""
            for m in recent_mem[-5:]
        ])
    else:
        episode_context = "  (no prior episodes)"

    # Consolidated patterns summary
    summary_block = (
        f"Learned patterns from past episodes:\n{agent.memory_summary}"
        if agent.memory_summary
        else "No consolidated pattern summary yet."
    )

    top_feat_str = "\n".join([
        f"  {f}: value={feature_slice.get(f, 0):.4f}, importance={w:.3f}"
        for f, w in feat_imp
    ])

    # MiroFish-inspired: inject persona based on cluster type
    persona = AGENT_PERSONAS.get(agent.cluster.agent_type, "You are a general prediction agent.")

    prompt = f"""{persona}

You are agent {agent.agent_id}, a specialised prediction agent of type {agent.cluster.agent_type}.
Role: {agent.cluster.role}
Feature domain: {', '.join(agent.feature_names[:8])}{'...' if len(agent.feature_names) > 8 else ''}

{summary_block}

Recent prediction episodes (with past reasoning):
{episode_context}

Current input — top features by model importance:
{top_feat_str}

Model prediction: {prediction:.4f}

Respond with a JSON object only — no markdown, no prose outside JSON:
{{
  "reasoning": "<2-3 sentences: what drove this prediction, what past episodes tell you, and whether the current input is typical or unusual>",
  "llm_confidence": <float 0.0-1.0: your confidence this prediction is accurate>,
  "key_drivers": ["<feature>=<value> drove prediction <up/down>", ...],
  "uncertainty_sources": ["<reason confidence is not higher>", ...]
}}"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=350,
            messages=[{"role": "user", "content": prompt}]
        )
        raw = response.choices[0].message.content.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw)
        reasoning = str(parsed.get("reasoning", "")).strip()
        llm_conf = float(parsed.get("llm_confidence", 0.65))
        llm_conf = float(np.clip(llm_conf, 0.0, 1.0))
        key_drivers = [str(d) for d in parsed.get("key_drivers", [])]
        uncertainty_sources = [str(u) for u in parsed.get("uncertainty_sources", [])]
        return reasoning, llm_conf, key_drivers, uncertainty_sources
    except Exception:
        return _rule_based_reasoning(agent, feature_slice, prediction, feat_imp), None, [], []


def consolidate_memory(
    agent: SwarmAgent,
    client: OpenAI,
) -> None:
    """
    Compress the agent's episode history into a durable memory_summary.
    Called every CONSOLIDATION_INTERVAL episodes that have actuals.
    The summary captures: what input patterns led to high vs low error,
    which features were most reliable, and systematic biases observed.
    """
    episodes_with_actuals = [m for m in agent.memory if m.actual is not None]
    if len(episodes_with_actuals) < 5:
        return

    # MiroFish-inspired: separate current vs historical patterns
    # Apply temporal decay to older episodes
    if episodes_with_actuals:
        max_batch = max(m.batch_num for m in episodes_with_actuals)
        for m in episodes_with_actuals:
            age = max_batch - m.batch_num
            m.decay_weight = MEMORY_DECAY_RATE ** age
            m.is_expired = m.decay_weight < 0.25

    current_episodes = [m for m in episodes_with_actuals if not m.is_expired][-20:]
    historical_episodes = [m for m in episodes_with_actuals if m.is_expired][-10:]

    current_history = "\n".join([
        f"  Run {m.run_id} (weight={m.decay_weight:.2f}): pred={m.prediction:.2f}, "
        f"actual={m.actual:.2f}, error={m.error:.2f}, conf={m.confidence:.2f} | "
        f"{m.reasoning_summary[:120]}"
        for m in current_episodes
    ])
    historical_history = "\n".join([
        f"  Run {m.run_id} [HISTORICAL]: pred={m.prediction:.2f}, "
        f"actual={m.actual:.2f}, error={m.error:.2f}"
        for m in historical_episodes
    ]) if historical_episodes else "  (no expired patterns)"

    history = f"CURRENT REGIME PATTERNS:\n{current_history}\n\nHISTORICAL PATTERNS (may no longer apply):\n{historical_history}"

    prompt = f"""You are reviewing the prediction history of a {agent.cluster.agent_type} agent.
Role: {agent.cluster.role}
Features: {', '.join(agent.feature_names[:10])}{'...' if len(agent.feature_names) > 10 else ''}

Episode history (prediction, actual, error, reasoning):
{history}

Write a concise memory summary (5-8 bullet points) covering:
- What input conditions led to low error (reliable predictions)
- What input conditions led to high error (unreliable predictions)
- Any systematic over- or under-prediction bias
- Which features appear most and least reliable based on outcomes
- Any patterns in the reasoning that correlated with accuracy

Be specific about feature values and magnitudes. This summary will be injected into future reasoning prompts."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}]
        )
        agent.memory_summary = response.choices[0].message.content.strip()
        agent.memory_summary_run = episodes_with_actuals[-1].run_id
        print(f"  [Agent {agent.agent_id}] Memory consolidated at run {agent.memory_summary_run}")
    except Exception:
        pass  # Keep previous summary on failure


def _rule_based_reasoning(
    agent: SwarmAgent,
    feature_slice: dict[str, float],
    prediction: float,
    feat_imp: list[tuple[str, float]],
) -> str:
    """Fallback reasoning when LLM is not available."""
    if not feat_imp:
        return f"[{agent.cluster.agent_type}] Predicted {prediction:.2f} from {len(feature_slice)} features."

    top_name, top_weight = feat_imp[0]
    top_val = feature_slice.get(top_name, 0)
    direction = "upward" if top_val > 0 else "downward"

    return (
        f"[{agent.cluster.agent_type}] Dominant signal: {top_name}={top_val:.3f} "
        f"(importance={top_weight:.2f}) pulling {direction}. "
        f"Prediction: {prediction:.2f}."
    )


def _fallback_prediction(
    agent: SwarmAgent,
    row: dict[str, float],
    run_id: int,
) -> AgentPrediction:
    """Return a neutral prediction when agent isn't trained."""
    return AgentPrediction(
        agent_id=agent.agent_id,
        cluster_type=agent.cluster.agent_type,
        prediction=0.0,
        confidence=0.0,
        feature_slice={},
        reasoning=f"[{agent.cluster.agent_type}] Agent not trained yet.",
        top_features_used=[],
        memory_used=0,
    )


# ── Memory update ─────────────────────────────────────────────────────

def update_agent_memory(
    agent: SwarmAgent,
    prediction_result: AgentPrediction,
    run_id: int,
    actual: Optional[float] = None,
    llm_client: Optional[OpenAI] = None,
) -> None:
    """
    Store this prediction episode in agent memory with full reasoning.
    Triggers memory consolidation every CONSOLIDATION_INTERVAL actuals.
    """
    error = (prediction_result.prediction - actual) if actual is not None else None

    episode = EpisodeMemory(
        run_id=run_id,
        features_snapshot=prediction_result.feature_slice,
        prediction=prediction_result.prediction,
        consensus=prediction_result.prediction,  # updated by orchestrator
        actual=actual,
        error=error,
        confidence=prediction_result.confidence,
        reasoning_summary=prediction_result.reasoning,   # full text, not truncated
        llm_confidence=prediction_result.llm_confidence,
    )
    agent.memory.append(episode)

    # Keep last 100 episodes only
    if len(agent.memory) > 100:
        agent.memory = agent.memory[-100:]

    # Trigger consolidation every CONSOLIDATION_INTERVAL episodes with actuals
    if llm_client is not None and actual is not None:
        episodes_with_actuals = sum(1 for m in agent.memory if m.actual is not None)
        if episodes_with_actuals % CONSOLIDATION_INTERVAL == 0:
            consolidate_memory(agent, llm_client)


# ── Persistence ───────────────────────────────────────────────────────

def save_agent(agent: SwarmAgent, path: Path) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if agent.model:
        if isinstance(agent.model, lgb.Booster):
            agent.model.save_model(str(path / "model.lgb"))
        elif agent.algorithm == "h2o_automl":
            try:
                import h2o
                h2o_dir = str(path / "h2o_model")
                import shutil, os
                if os.path.exists(h2o_dir):
                    shutil.rmtree(h2o_dir)
                os.makedirs(h2o_dir, exist_ok=True)
                h2o.save_model(model=agent.model, path=h2o_dir, force=True)
            except Exception:
                pass   # H2O not available or model not serialisable — skip
        else:
            joblib.dump(agent.model, path / "model_sklearn.pkl")
    if agent.scaler:
        joblib.dump(agent.scaler, path / "scaler.pkl")
    meta = {
        "agent_id":             agent.agent_id,
        "cluster_type":         agent.cluster.agent_type,
        "feature_names":        agent.feature_names,
        "train_mae":            agent.train_mae,
        "is_trained":           agent.is_trained,
        "memory_size":          len(agent.memory),
        "memory_summary":       agent.memory_summary,
        "memory_summary_run":   agent.memory_summary_run,
        "algorithm":            agent.algorithm,
        "feature_transforms":   agent.feature_transforms,
        "derived_features":     agent.derived_features,
    }
    with open(path / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def load_agent_model(agent: SwarmAgent, path: Path) -> SwarmAgent:
    path = Path(path)
    model_path = path / "model.lgb"
    model_sklearn_path = path / "model_sklearn.pkl"
    scaler_path = path / "scaler.pkl"
    meta_path = path / "meta.json"
    if model_path.exists():
        agent.model = lgb.Booster(model_file=str(model_path))
        agent.is_trained = True
    elif (path / "h2o_model").exists():
        try:
            import h2o
            h2o_dir = path / "h2o_model"
            model_files = list(h2o_dir.glob("*"))
            if model_files:
                agent.model = h2o.load_model(str(model_files[0]))
                agent.is_trained = True
        except Exception:
            pass
    elif model_sklearn_path.exists():
        agent.model = joblib.load(model_sklearn_path)
        agent.is_trained = True
    if scaler_path.exists():
        agent.scaler = joblib.load(scaler_path)
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        agent.memory_summary = meta.get("memory_summary", "")
        agent.memory_summary_run = meta.get("memory_summary_run", 0)
        agent.algorithm = meta.get("algorithm", "lightgbm")
        agent.feature_transforms = meta.get("feature_transforms", {})
        agent.derived_features = meta.get("derived_features", {})
        # Restore feature_names to match the checkpoint's model/scaler dimensions
        # (evolution may have changed features after the checkpoint was saved)
        if "feature_names" in meta:
            agent.feature_names = meta["feature_names"]
    return agent
