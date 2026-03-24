"""
pipeline/debate.py — Inter-Agent Debate System (MiroFish-inspired)

After individual agents make their predictions, they "share" their predictions
and reasoning with each other. An LLM mediator synthesizes the debate and
outputs adjusted confidence weights + an optional consensus shift.

This breaks the "isolated agents" ceiling — agents can now influence each
other's effective weight based on the quality of their reasoning, not just
their historical MAE.

Integration point: called by Orchestrator.predict() after collecting
individual AgentPredictions but before running the prediction market.
"""

import json
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from openai import OpenAI

from .agents import AgentPrediction


@dataclass
class DebateResult:
    """Output of one debate round."""
    adjusted_weights: dict  # {agent_id: float} — new confidence weights
    consensus_prediction: Optional[float]  # LLM-suggested consensus (or None to keep market)
    debate_summary: str  # 2-3 sentence summary of the debate
    agreement_score: float  # 0=total disagreement, 1=full consensus
    dominant_agent: Optional[str]  # agent whose reasoning was most compelling
    dissenting_agents: list  # agents flagged as outliers by the debate


def run_debate(
    agent_predictions: list[AgentPrediction],
    context: dict,
    llm_client: Optional[OpenAI] = None,
    max_agents_in_prompt: int = 8,
) -> Optional[DebateResult]:
    """
    Run an inter-agent debate round.

    Args:
        agent_predictions: list of AgentPrediction from individual agents
        context: row features or context metadata for the debate
        llm_client: OpenAI client for LLM mediation
        max_agents_in_prompt: cap agents in prompt to control token usage

    Returns:
        DebateResult with adjusted weights, or None if debate is skipped
    """
    if not llm_client or len(agent_predictions) < 2:
        return None

    # Build debate transcript — each agent "publishes" their view
    transcript_lines = []
    for pred in agent_predictions[:max_agents_in_prompt]:
        drivers = ", ".join(pred.key_drivers[:3]) if pred.key_drivers else "no specific drivers"
        uncertainties = ", ".join(pred.uncertainty_sources[:2]) if pred.uncertainty_sources else "none stated"
        transcript_lines.append(
            f"  {pred.agent_id} [{pred.cluster_type}]:\n"
            f"    Prediction: {pred.prediction:.4f} (confidence: {pred.confidence:.2f})\n"
            f"    Key drivers: {drivers}\n"
            f"    Uncertainties: {uncertainties}\n"
            f"    Reasoning: {pred.reasoning[:200]}"
        )

    transcript = "\n\n".join(transcript_lines)

    # Compute basic stats for the mediator
    preds = [p.prediction for p in agent_predictions]
    pred_mean = np.mean(preds)
    pred_std = np.std(preds)
    max_deviation = max(abs(p - pred_mean) for p in preds)

    agent_ids = [p.agent_id for p in agent_predictions[:max_agents_in_prompt]]
    agent_id_list = ", ".join(f'"{aid}"' for aid in agent_ids)

    prompt = f"""You are a debate mediator for a prediction swarm. {len(agent_predictions)} agents have made independent predictions. Review their reasoning and decide whose arguments are most compelling.

Agent predictions and reasoning:
{transcript}

Prediction statistics:
  Mean: {pred_mean:.4f}, Std: {pred_std:.4f}, Max deviation: {max_deviation:.4f}

Evaluate each agent's reasoning quality:
1. Is their reasoning internally consistent?
2. Do their stated key drivers support their prediction direction?
3. Are their uncertainty sources legitimate concerns?
4. Does any agent see something others are missing?

Respond with JSON only — no markdown, no prose outside JSON:
{{
  "adjusted_weights": {{{", ".join(f'"{aid}": <float 0.1-2.0>' for aid in agent_ids)}}},
  "consensus_prediction": <float or null — only override if one agent has clearly superior reasoning>,
  "debate_summary": "<2-3 sentences: who had the strongest case and why>",
  "agreement_score": <float 0.0-1.0>,
  "dominant_agent": "<agent_id or null>",
  "dissenting_agents": [<agent_ids whose reasoning was weakest>]
}}

Weight guidelines:
- 1.0 = no change from original confidence
- >1.0 = boost (compelling reasoning, unique insight)
- <1.0 = reduce (weak reasoning, contradicted by others)
- Set consensus_prediction to null unless one agent is clearly right and others wrong"""

    try:
        response = llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=400,
            temperature=0.2,
        )
        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw)

        adjusted = {}
        for aid in agent_ids:
            w = float(parsed.get("adjusted_weights", {}).get(aid, 1.0))
            adjusted[aid] = float(np.clip(w, 0.1, 2.0))

        consensus = parsed.get("consensus_prediction")
        if consensus is not None:
            consensus = float(consensus)

        return DebateResult(
            adjusted_weights=adjusted,
            consensus_prediction=consensus,
            debate_summary=str(parsed.get("debate_summary", "")),
            agreement_score=float(np.clip(parsed.get("agreement_score", 0.5), 0, 1)),
            dominant_agent=parsed.get("dominant_agent"),
            dissenting_agents=list(parsed.get("dissenting_agents", [])),
        )
    except Exception:
        return None


def apply_debate_weights(
    agent_predictions: list[AgentPrediction],
    debate: DebateResult,
) -> list[AgentPrediction]:
    """
    Apply debate-adjusted weights to agent predictions in place.
    Multiplies each agent's confidence by the debate weight.
    """
    for pred in agent_predictions:
        if pred.agent_id in debate.adjusted_weights:
            multiplier = debate.adjusted_weights[pred.agent_id]
            pred.confidence = float(np.clip(pred.confidence * multiplier, 0.05, 0.99))
    return agent_predictions
