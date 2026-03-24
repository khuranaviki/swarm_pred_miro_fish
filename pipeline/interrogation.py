"""
pipeline/interrogation.py — Post-Error Agent Interrogation (MiroFish-inspired)

After a high-error batch, agents are "interrogated" about their worst
predictions. Like MiroFish's interview_agents tool, this goes back to the
agents and asks them to reflect on what went wrong — but instead of
interviewing simulated people, we interrogate ML agents about their failures.

The interrogation produces actionable outputs:
  - Feature transform suggestions (feed into evolution)
  - Confidence adjustments for specific contexts
  - Identified blind spots (features the agent should watch)
"""

import json
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from openai import OpenAI

from .agents import SwarmAgent


@dataclass
class InterrogationFinding:
    """One finding from interrogating an agent about a bad prediction."""
    agent_id: str
    run_id: int
    prediction: float
    actual: float
    error: float
    misleading_features: list  # features that contributed to the error
    suggested_transforms: dict  # {feature_name: transform_name}
    blind_spots: list  # features the agent should have weighted differently
    confidence_adjustment: float  # suggested multiplier for this context
    explanation: str


@dataclass
class InterrogationReport:
    """Full interrogation report for a batch."""
    batch_num: int
    agents_interrogated: int
    total_findings: int
    findings: list[InterrogationFinding]
    batch_diagnosis: str  # LLM summary of what went wrong across all agents
    actionable_transforms: dict  # {agent_id: {feature: transform}} ready to apply
    confidence_overrides: dict  # {agent_id: multiplier} for orchestrator


def interrogate_agents(
    agents: dict[str, SwarmAgent],
    batch_num: int,
    error_threshold_pct: float = 75.0,
    max_bad_per_agent: int = 5,
    llm_client: Optional[OpenAI] = None,
) -> Optional[InterrogationReport]:
    """
    Interrogate agents about their worst predictions in recent memory.

    Args:
        agents: {agent_id: SwarmAgent}
        batch_num: current batch number
        error_threshold_pct: only interrogate predictions with error above this percentile
        max_bad_per_agent: max bad predictions to analyze per agent
        llm_client: OpenAI client

    Returns:
        InterrogationReport or None if no interrogation needed
    """
    if not llm_client:
        return None

    # Collect all recent episodes with actuals
    all_errors = []
    for agent in agents.values():
        for ep in agent.memory:
            if ep.actual is not None and ep.error is not None:
                all_errors.append(abs(ep.error))

    if len(all_errors) < 10:
        return None

    error_threshold = float(np.percentile(all_errors, error_threshold_pct))
    findings = []
    actionable_transforms = {}
    confidence_overrides = {}

    for agent_id, agent in agents.items():
        if not agent.memory:
            continue

        # Find worst predictions
        bad_episodes = [
            ep for ep in agent.memory
            if ep.actual is not None and ep.error is not None
            and abs(ep.error) >= error_threshold
        ]
        bad_episodes.sort(key=lambda ep: -abs(ep.error))
        bad_episodes = bad_episodes[:max_bad_per_agent]

        if not bad_episodes:
            continue

        # Build interrogation for this agent
        episode_lines = []
        for ep in bad_episodes:
            feat_str = ", ".join(
                f"{k}={v:.3f}" for k, v in list(ep.features_snapshot.items())[:6]
            )
            episode_lines.append(
                f"  Run {ep.run_id}: predicted={ep.prediction:.3f}, "
                f"actual={ep.actual:.3f}, error={ep.error:.3f}\n"
                f"    Features: {feat_str}\n"
                f"    Original reasoning: {ep.reasoning_summary[:150]}"
            )

        episodes_text = "\n\n".join(episode_lines)

        prompt = f"""You are interrogating prediction agent {agent_id} ({agent.cluster.agent_type}) about its worst predictions.

Agent's feature domain: {', '.join(agent.feature_names[:8])}
Agent's current transforms: {json.dumps(agent.feature_transforms) if agent.feature_transforms else 'none'}
Agent's memory summary: {agent.memory_summary[:300] if agent.memory_summary else 'none yet'}

Worst predictions to explain:
{episodes_text}

Analyze each bad prediction and identify:
1. Which features misled the agent (values that correlated with high error)?
2. Would a feature transform help (log1p, sqrt, clip_iqr, rank, diff1, reciprocal)?
3. What blind spots does this agent have?
4. Should confidence be adjusted in similar situations?

Respond with JSON only:
{{
  "misleading_features": ["feature1", "feature2"],
  "suggested_transforms": {{"feature_name": "transform_name"}},
  "blind_spots": ["description of what agent misses"],
  "confidence_adjustment": <float 0.5-1.0, where 1.0=no change, 0.5=halve confidence>,
  "explanation": "<2-3 sentences diagnosing the pattern>"
}}"""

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

            # Validate suggested transforms
            valid_transforms = {"log1p", "sqrt", "square", "clip_iqr", "rank", "diff1", "reciprocal"}
            suggested = {}
            for feat, tfm in parsed.get("suggested_transforms", {}).items():
                if feat in agent.feature_names and tfm in valid_transforms:
                    suggested[feat] = tfm

            conf_adj = float(np.clip(parsed.get("confidence_adjustment", 1.0), 0.5, 1.0))

            finding = InterrogationFinding(
                agent_id=agent_id,
                run_id=bad_episodes[0].run_id,
                prediction=bad_episodes[0].prediction,
                actual=bad_episodes[0].actual,
                error=bad_episodes[0].error,
                misleading_features=parsed.get("misleading_features", []),
                suggested_transforms=suggested,
                blind_spots=parsed.get("blind_spots", []),
                confidence_adjustment=conf_adj,
                explanation=parsed.get("explanation", ""),
            )
            findings.append(finding)

            if suggested:
                actionable_transforms[agent_id] = suggested
            if conf_adj < 0.9:
                confidence_overrides[agent_id] = conf_adj

        except Exception:
            continue

    if not findings:
        return None

    # Generate batch-level diagnosis
    batch_diagnosis = _generate_batch_diagnosis(findings, batch_num, llm_client)

    return InterrogationReport(
        batch_num=batch_num,
        agents_interrogated=len(findings),
        total_findings=len(findings),
        findings=findings,
        batch_diagnosis=batch_diagnosis,
        actionable_transforms=actionable_transforms,
        confidence_overrides=confidence_overrides,
    )


def apply_interrogation_findings(
    agents: dict[str, SwarmAgent],
    report: InterrogationReport,
    auto_apply_transforms: bool = False,
) -> dict:
    """
    Apply interrogation findings back to agents.

    Args:
        agents: agent dict
        report: InterrogationReport
        auto_apply_transforms: if True, apply suggested transforms directly
                               (otherwise just return them for manual review)

    Returns:
        dict of changes applied
    """
    changes = {"transforms_applied": {}, "confidence_adjusted": {}}

    if auto_apply_transforms:
        for agent_id, transforms in report.actionable_transforms.items():
            agent = agents.get(agent_id)
            if agent:
                for feat, tfm in transforms.items():
                    if feat not in agent.feature_transforms:
                        agent.feature_transforms[feat] = tfm
                        changes["transforms_applied"].setdefault(agent_id, {})[feat] = tfm

    for agent_id, multiplier in report.confidence_overrides.items():
        agent = agents.get(agent_id)
        if agent:
            # Temporary confidence penalty (will be used by orchestrator)
            if agent.weight_override is None:
                agent.weight_override = multiplier
            else:
                agent.weight_override = min(agent.weight_override, multiplier)
            changes["confidence_adjusted"][agent_id] = multiplier

    return changes


def _generate_batch_diagnosis(
    findings: list[InterrogationFinding],
    batch_num: int,
    llm_client: OpenAI,
) -> str:
    """Generate a batch-level diagnosis from individual agent findings."""
    finding_lines = []
    for f in findings:
        finding_lines.append(
            f"  {f.agent_id}: {f.explanation[:100]} "
            f"(misleading: {', '.join(f.misleading_features[:3])})"
        )

    prompt = f"""After batch {batch_num}, the following agents were interrogated about their worst predictions:

{chr(10).join(finding_lines)}

In 2-3 sentences, diagnose the batch-level pattern:
1. Is there a common theme across agents (same feature misleading multiple agents)?
2. Is this a regime shift, data quality issue, or model weakness?
3. What single action would most reduce errors next batch?"""

    try:
        response = llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return f"Interrogated {len(findings)} agents after batch {batch_num}."
