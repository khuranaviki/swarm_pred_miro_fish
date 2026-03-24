"""
pipeline/dual_env.py — Dual-Environment Validation (MiroFish-inspired)

Inspired by MiroFish running agents on both Twitter AND Reddit simultaneously,
this module runs each agent's predictions on a perturbed validation set
alongside the normal one. Agents whose predictions diverge significantly
between environments are flagged as fragile.

Perturbation strategies:
  - Gaussian noise injection (default)
  - Feature dropout (zero out random features)
  - Bootstrap resampling of the validation set
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from .agents import SwarmAgent, predict_with_agent, AgentPrediction


@dataclass
class RobustnessScore:
    """Robustness assessment for one agent."""
    agent_id: str
    env_a_prediction: float  # normal environment
    env_b_prediction: float  # perturbed environment
    divergence: float  # absolute relative difference
    is_fragile: bool  # divergence > threshold
    confidence_penalty: float  # multiplier to apply (1.0 = no penalty)


@dataclass
class DualEnvReport:
    """Full dual-environment validation report."""
    scores: list[RobustnessScore]
    n_fragile: int
    n_robust: int
    avg_divergence: float
    confidence_penalties: dict  # {agent_id: multiplier}


def run_dual_env_validation(
    agents: dict[str, 'SwarmAgent'],
    row: dict[str, float],
    run_id: int,
    perturbation: str = "gaussian",
    noise_scale: float = 0.1,
    dropout_rate: float = 0.15,
    fragility_threshold: float = 0.15,
    use_llm: bool = False,
    llm_client=None,
) -> DualEnvReport:
    """
    Run predictions in two environments and compare.

    Args:
        agents: {agent_id: SwarmAgent}
        row: original feature row
        run_id: current run id
        perturbation: "gaussian", "dropout", or "bootstrap"
        noise_scale: std of Gaussian noise (as fraction of feature std)
        dropout_rate: fraction of features to zero out
        fragility_threshold: divergence above this = fragile
        use_llm: whether to use LLM for predictions
        llm_client: OpenAI client

    Returns:
        DualEnvReport with per-agent robustness scores
    """
    # Create perturbed row
    perturbed_row = _perturb_row(row, perturbation, noise_scale, dropout_rate)

    scores = []
    penalties = {}

    for agent_id, agent in agents.items():
        if not agent.cluster.is_active or not agent.is_trained:
            continue

        # Environment A: normal prediction
        pred_a = predict_with_agent(
            agent=agent, row=row, run_id=run_id,
            use_llm=False, llm_client=None,  # skip LLM for speed
        )

        # Environment B: perturbed prediction
        pred_b = predict_with_agent(
            agent=agent, row=perturbed_row, run_id=run_id,
            use_llm=False, llm_client=None,
        )

        # Compute divergence
        denominator = abs(pred_a.prediction) + 1e-9
        divergence = abs(pred_a.prediction - pred_b.prediction) / denominator
        is_fragile = divergence > fragility_threshold

        # Confidence penalty: linear scale from 1.0 (no divergence) to 0.6 (high divergence)
        if is_fragile:
            penalty = float(np.clip(1.0 - (divergence - fragility_threshold) * 2, 0.6, 1.0))
        else:
            penalty = 1.0

        scores.append(RobustnessScore(
            agent_id=agent_id,
            env_a_prediction=pred_a.prediction,
            env_b_prediction=pred_b.prediction,
            divergence=round(divergence, 4),
            is_fragile=is_fragile,
            confidence_penalty=round(penalty, 3),
        ))

        if is_fragile:
            penalties[agent_id] = penalty

    n_fragile = sum(1 for s in scores if s.is_fragile)
    n_robust = len(scores) - n_fragile
    avg_div = float(np.mean([s.divergence for s in scores])) if scores else 0.0

    return DualEnvReport(
        scores=scores,
        n_fragile=n_fragile,
        n_robust=n_robust,
        avg_divergence=round(avg_div, 4),
        confidence_penalties=penalties,
    )


def apply_robustness_penalties(
    agent_predictions: list[AgentPrediction],
    dual_env: DualEnvReport,
) -> list[AgentPrediction]:
    """Apply robustness penalties to agent confidence scores."""
    for pred in agent_predictions:
        if pred.agent_id in dual_env.confidence_penalties:
            penalty = dual_env.confidence_penalties[pred.agent_id]
            pred.confidence = float(np.clip(pred.confidence * penalty, 0.05, 0.99))
    return agent_predictions


def _perturb_row(
    row: dict[str, float],
    method: str,
    noise_scale: float,
    dropout_rate: float,
) -> dict[str, float]:
    """Create a perturbed copy of the feature row."""
    perturbed = dict(row)

    if method == "gaussian":
        for key in perturbed:
            val = perturbed[key]
            if isinstance(val, (int, float)) and not np.isnan(val):
                noise = np.random.normal(0, max(abs(val) * noise_scale, 0.01))
                perturbed[key] = val + noise

    elif method == "dropout":
        keys = [k for k in perturbed if isinstance(perturbed[k], (int, float))]
        n_drop = max(1, int(len(keys) * dropout_rate))
        drop_keys = np.random.choice(keys, size=min(n_drop, len(keys)), replace=False)
        for k in drop_keys:
            perturbed[k] = 0.0

    elif method == "bootstrap":
        # Swap random feature values between features (mild shuffle)
        keys = [k for k in perturbed if isinstance(perturbed[k], (int, float))]
        n_swap = max(1, len(keys) // 5)
        for _ in range(n_swap):
            if len(keys) >= 2:
                k1, k2 = np.random.choice(keys, size=2, replace=False)
                perturbed[k1], perturbed[k2] = perturbed[k2], perturbed[k1]

    return perturbed


def batch_dual_env_validation(
    agents: dict[str, 'SwarmAgent'],
    X_val: 'pd.DataFrame',
    run_id_start: int,
    sample_rate: float = 0.1,
    **kwargs,
) -> dict:
    """
    Run dual-env validation on a sample of the validation set.
    Returns aggregate robustness stats per agent.

    Args:
        agents: agent dict
        X_val: validation dataframe
        run_id_start: starting run_id
        sample_rate: fraction of val rows to test (default 10%)
    """
    n_sample = max(1, int(len(X_val) * sample_rate))
    sample_idx = np.random.choice(len(X_val), size=n_sample, replace=False)

    agent_divergences = {}
    agent_fragile_counts = {}

    for i, idx in enumerate(sample_idx):
        row = X_val.iloc[idx].to_dict()
        report = run_dual_env_validation(
            agents=agents,
            row=row,
            run_id=run_id_start + i,
            **kwargs,
        )
        for score in report.scores:
            agent_divergences.setdefault(score.agent_id, []).append(score.divergence)
            if score.is_fragile:
                agent_fragile_counts[score.agent_id] = agent_fragile_counts.get(score.agent_id, 0) + 1

    # Compute aggregate stats
    summary = {}
    for agent_id, divs in agent_divergences.items():
        summary[agent_id] = {
            "mean_divergence": round(float(np.mean(divs)), 4),
            "max_divergence": round(float(np.max(divs)), 4),
            "fragile_rate": round(agent_fragile_counts.get(agent_id, 0) / len(divs), 3),
            "n_tested": len(divs),
        }

    return summary
