"""
pipeline/report_agent.py — Domain Insight Report Agent (MiroFish-inspired)

Generates a human-readable report that translates what the multi-agent system
learned into actionable domain insights. Instead of ML metrics, it answers:
  - What are the real-world drivers of the target variable?
  - Which factors turned out to be irrelevant (surprising or not)?
  - Where does the model struggle, and what does that reveal about the domain?
  - What would an analyst or decision-maker learn from this?

Data sources:
    - results.json (metrics, per-agent breakdown)
    - models/*/meta.json (per-agent feature names)
    - evolution_memory.json (feature importance tracking, mutations)
    - coordinator_memory.json (agent lifecycle — which perspectives survived)
    - graph_memory.json (agent-feature-context relationships)
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from openai import OpenAI

from .graph_memory import SwarmKnowledgeGraph


@dataclass
class ReportSection:
    title: str
    content: str


@dataclass
class TrainingReport:
    title: str
    summary: str
    sections: list[ReportSection]
    markdown: str


class ReportAgent:
    def __init__(
        self,
        run_dir: str,
        graph: Optional[SwarmKnowledgeGraph] = None,
        llm_client: Optional[OpenAI] = None,
    ):
        self.run_dir = Path(run_dir)
        self.graph = graph
        self.llm_client = llm_client

        # Load available data
        self.results = self._load_json("results.json")
        self.training_progress = self._load_json("training_progress.json")
        self.evolution_memory = self._load_json("evolution_memory.json")
        self.coordinator_memory = self._load_json("coordinator_memory.json")
        self.orchestrator_memory = self._load_json("orchestrator_memory.json")

        # Extract rich feature-level data from model checkpoints
        self.agent_profiles = self._build_agent_profiles()
        self.feature_ranking = self._build_feature_ranking()
        self.agent_relationships = self._build_agent_relationships()
        self.discovery_timeline = self._build_discovery_timeline()
        self.domain_brief = self._build_domain_brief()

    def generate(self) -> TrainingReport:
        """Generate the full report."""
        if not self.llm_client:
            return self._rule_based_report()

        outline = self._get_outline()
        sections = []
        previous_content = []

        for section_plan in outline:
            content = self._generate_section(
                section_plan["title"],
                section_plan["focus"],
                previous_content,
            )
            sections.append(ReportSection(title=section_plan["title"], content=content))
            previous_content.append(f"## {section_plan['title']}\n{content}")

        title, summary = self._generate_title_and_summary(sections)

        md_parts = [f"# {title}\n", f"> {summary}\n"]
        for section in sections:
            md_parts.append(f"## {section.title}\n\n{section.content}\n")

        markdown = "\n".join(md_parts)

        report_path = self.run_dir / "training_report.md"
        report_path.write_text(markdown)

        return TrainingReport(
            title=title, summary=summary, sections=sections, markdown=markdown,
        )

    # ── Data extraction ─────────────────────────────────────────────────

    def _build_agent_profiles(self) -> list[dict]:
        """Build rich profiles for each agent: features, performance, lifecycle."""
        profiles = []
        models_dir = self.run_dir / "models"
        if not models_dir.exists():
            return profiles

        per_agent = {}
        if self.results:
            for a in self.results.get("eval", {}).get("per_agent", []):
                per_agent[a.get("agent_id")] = a

        agent_states = self.results.get("agent_states", {}) if self.results else {}
        demotions = (
            self.coordinator_memory.get("demotion_history", {})
            if self.coordinator_memory else {}
        )

        for agent_dir in sorted(models_dir.iterdir()):
            if not agent_dir.is_dir() or "best" not in agent_dir.name:
                continue
            meta_path = agent_dir / "meta.json"
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text())
            aid = meta.get("agent_id", agent_dir.name.replace("_batch_best", ""))
            perf = per_agent.get(aid, {})

            profile = {
                "agent_id": aid,
                "features": meta.get("feature_names", []),
                "cluster_type": meta.get("cluster_type", "unknown"),
                "r2": perf.get("r2"),
                "mae": perf.get("mae"),
                "state": agent_states.get(aid, "UNKNOWN"),
                "demoted": aid in demotions,
                "demotion_events": demotions.get(aid, []),
                "memory_summary": meta.get("memory_summary", ""),
                "derived_features": meta.get("derived_features", []),
            }
            profiles.append(profile)

        # Sort by R2 descending (best first), handling None
        profiles.sort(key=lambda p: p.get("r2") or -999, reverse=True)
        return profiles

    def _build_feature_ranking(self) -> list[dict]:
        """Build a ranked list of features by importance from evolution memory."""
        if not self.evolution_memory:
            return []
        fm = self.evolution_memory.get("feature_memory", {})
        ranked = []
        for fname, fdata in fm.items():
            ranked.append({
                "name": fname,
                "importance": fdata.get("importance_ewma", 0),
                "best_r2": fdata.get("best_r2_when_used", 0),
                "usage_count": fdata.get("usage_count", 0),
            })
        ranked.sort(key=lambda x: -x["importance"])
        return ranked

    def _build_agent_relationships(self) -> list[dict]:
        """Extract agent-to-agent agreement/disagreement from graph memory."""
        relationships = []
        gm_path = self.run_dir / "graph_memory.json"
        if not gm_path.exists():
            return relationships
        try:
            gm = json.loads(gm_path.read_text())
        except Exception:
            return relationships

        for edge in gm.get("links", []):
            src, tgt = edge.get("source", ""), edge.get("target", "")
            if src.startswith("agent") and tgt.startswith("agent"):
                relationships.append({
                    "source": src,
                    "target": tgt,
                    "relation": edge.get("relation", "unknown"),
                    "count": edge.get("count", 0),
                })
        relationships.sort(key=lambda x: -x["count"])
        return relationships

    def _build_discovery_timeline(self) -> str:
        """
        Build a chronological narrative of what happened during training,
        told from the perspective of the agent team discovering patterns.
        """
        lines = []
        if not self.results:
            return ""

        bh = self.results.get("training", {}).get("batch_history", [])
        mutations = self.evolution_memory.get("mutations", []) if self.evolution_memory else []
        coord_muts = self.evolution_memory.get("coord_mutations", []) if self.evolution_memory else []
        demotions = self.coordinator_memory.get("demotion_history", {}) if self.coordinator_memory else {}

        # Map agent_id → features for readable names
        agent_feats = {}
        for p in self.agent_profiles:
            agent_feats[p["agent_id"]] = p["features"]

        def agent_label(aid):
            feats = agent_feats.get(aid, [])
            return f"{aid} ({', '.join(feats)})" if feats else aid

        # Phase 1: Early rounds
        lines.append("=== PHASE 1: FIRST IMPRESSIONS (Rounds 1-3) ===")
        if bh:
            first = bh[0]
            lines.append(
                f"All 6 perspectives started simultaneously. By Round 1, "
                f"{agent_label(first['best_agent'])} emerged as the early leader."
            )
            if len(bh) >= 3:
                b3 = bh[2]
                lines.append(
                    f"By Round 3, the system had enough evidence to make its first cut. "
                    f"Active perspectives dropped from {bh[0].get('n_active', '?')} to "
                    f"{b3.get('n_active', '?')}."
                )
        # Who got benched?
        for aid, events in demotions.items():
            for e in events:
                if e.get("transition") == "ACTIVE→BENCHED":
                    lines.append(
                        f"  {agent_label(aid)} was put on probation at Round "
                        f"{e.get('assessment_number')} — its perspective wasn't contributing."
                    )

        # Phase 2: Experimentation
        lines.append(f"\n=== PHASE 2: EXPERIMENTATION (Rounds 4-10) ===")
        n_tried = len([m for m in mutations if True])  # all
        n_accepted = len([m for m in mutations if m.get("accepted")])

        # Group mutations by type for narrative
        transform_attempts = [m for m in mutations if "transform" in str(m.get("param_name", ""))]
        algo_attempts = [m for m in mutations if m.get("param_name") == "algorithm"]
        feature_attempts = [m for m in mutations if "feature_set" in str(m.get("param_name", ""))]

        lines.append(
            f"The system ran {n_tried} experiments, trying to improve each perspective:"
        )
        if transform_attempts:
            lines.append(
                f"  - Tried {len(transform_attempts)} data transformations "
                f"(e.g., log-scaling, ranking, reciprocals) — "
                f"{sum(1 for m in transform_attempts if m.get('accepted'))} accepted"
            )
        if algo_attempts:
            lines.append(
                f"  - Tried {len(algo_attempts)} algorithm switches — "
                f"{sum(1 for m in algo_attempts if m.get('accepted'))} accepted"
            )
        if feature_attempts:
            lines.append(
                f"  - Tried {len(feature_attempts)} feature set expansions — "
                f"{sum(1 for m in feature_attempts if m.get('accepted'))} accepted"
            )

        # Demotions
        for aid, events in demotions.items():
            for e in events:
                if e.get("transition") == "BENCHED→DEMOTED":
                    lines.append(
                        f"  {agent_label(aid)} was permanently retired at Round "
                        f"{e.get('assessment_number')} after failing to recover."
                    )

        # Phase 3: Convergence
        lines.append(f"\n=== PHASE 3: CONVERGENCE (Rounds 11-{len(bh)}) ===")
        if len(bh) >= 11:
            mid_r2 = bh[10].get("val_r2", 0)
            final_r2 = bh[-1].get("val_r2", 0)
            lines.append(
                f"Performance jumped from {mid_r2:.3f} to {final_r2:.3f} in the final rounds."
            )
            # Who dominated?
            best_counts = {}
            for b in bh:
                ba = b.get("best_agent", "?")
                best_counts[ba] = best_counts.get(ba, 0) + 1
            dominant = max(best_counts, key=best_counts.get)
            lines.append(
                f"{agent_label(dominant)} was the best performer in "
                f"{best_counts[dominant]}/{len(bh)} rounds — a complete sweep."
            )

        # Agent relationships
        if self.agent_relationships:
            lines.append(f"\n=== INTER-PERSPECTIVE DYNAMICS ===")
            lines.append("(How often perspectives agreed vs disagreed on predictions)")
            for r in self.agent_relationships[:8]:
                src_feats = ", ".join(agent_feats.get(r["source"], ["?"]))
                tgt_feats = ", ".join(agent_feats.get(r["target"], ["?"]))
                verb = "agreed with" if r["relation"] == "AGREES_WITH" else "disagreed with"
                lines.append(
                    f"  [{src_feats}] {verb} [{tgt_feats}] "
                    f"on {r['count']:,} predictions"
                )

        # Coordinator adjustments
        if coord_muts:
            accepted_coord = [m for m in coord_muts if m.get("accepted")]
            if accepted_coord:
                lines.append(f"\n=== SYSTEM-LEVEL ADAPTATIONS ===")
                lines.append(
                    f"The system adjusted its own management rules "
                    f"{len(accepted_coord)} times:"
                )
                for m in accepted_coord:
                    param = m.get("param_name", "?")
                    if "demote_window" in param:
                        lines.append(
                            f"  - Changed how quickly it retires weak perspectives "
                            f"(window: {m['old_value']} → {m['new_value']} rounds)"
                        )
                    elif "restore" in param:
                        lines.append(
                            f"  - Lowered the bar for giving retired perspectives a second chance "
                            f"(threshold: {m['old_value']} → {m['new_value']})"
                        )

        return "\n".join(lines)

    def _build_domain_brief(self) -> str:
        """
        Build a structured data brief that the LLM can use to produce
        domain-level insights. This is the key input to every section.
        """
        lines = []
        # Dataset info
        if self.results:
            inp = self.results.get("input", {})
            ev = self.results.get("eval", {})
            target = inp.get("target_col", "unknown")
            n_rows = inp.get("n_rows", "?")
            target_type = ev.get("target_type", "unknown")

            lines.append("=== DATASET ===")
            lines.append(f"Target variable: '{target}' ({target_type})")
            lines.append(f"Dataset size: {n_rows} rows")

            lines.append(f"\n=== OVERALL ACCURACY ===")
            if ev.get("r2") is not None:
                lines.append(f"R-squared: {ev['r2']:.3f} (explains {ev['r2']*100:.1f}% of variance)")
                lines.append(f"Mean absolute error: {ev.get('mae', '?')}")
            if ev.get("auc") is not None:
                lines.append(f"AUC: {ev['auc']:.3f}")
                lines.append(f"F1: {ev.get('f1', '?')}, Accuracy: {ev.get('accuracy', '?')}")
            lines.append(f"Grade: {ev.get('grade', '?')}")

            # Error percentiles — where does the model struggle?
            err_pct = ev.get("error_percentiles", {})
            if err_pct:
                lines.append(f"\n=== ERROR DISTRIBUTION ===")
                lines.append(f"Half of predictions are within {err_pct.get('P50', '?')} of actual value")
                lines.append(f"90% of predictions are within {err_pct.get('P90', '?')} of actual value")
                lines.append(f"Worst 5% of predictions are off by more than {err_pct.get('P95', '?')}")

        # Feature ranking with domain-friendly framing
        if self.feature_ranking:
            lines.append(f"\n=== FEATURE IMPORTANCE RANKING ===")
            lines.append("(Features ranked by how much they help predict the target)")
            total_imp = sum(f["importance"] for f in self.feature_ranking)
            for i, f in enumerate(self.feature_ranking, 1):
                pct = f["importance"] / total_imp * 100 if total_imp > 0 else 0
                lines.append(
                    f"  {i}. {f['name']}: {pct:.1f}% of total predictive power "
                    f"(best R2 when used: {f['best_r2']:.3f})"
                )

        # Agent perspectives — what "lens" each agent uses
        if self.agent_profiles:
            lines.append(f"\n=== AGENT PERSPECTIVES ===")
            lines.append("(Each agent specializes in a different subset of features)")
            for p in self.agent_profiles:
                r2_str = f"R2={p['r2']:.3f}" if p.get("r2") is not None else "R2=n/a"
                status = p["state"]
                if p["demoted"]:
                    status = "RETIRED (perspective proved unhelpful)"
                lines.append(
                    f"  {p['agent_id']}: focuses on [{', '.join(p['features'])}] "
                    f"→ {r2_str}, status={status}"
                )

        # Evolution story — what the system tried to improve
        if self.evolution_memory:
            mutations = self.evolution_memory.get("mutations", [])
            accepted = [m for m in mutations if m.get("accepted")]
            rejected = [m for m in mutations if not m.get("accepted")]
            lines.append(f"\n=== WHAT THE SYSTEM TRIED ===")
            lines.append(f"Total experiments: {len(mutations)}, Accepted: {len(accepted)}, Rejected: {len(rejected)}")
            for m in accepted:
                lines.append(
                    f"  ACCEPTED: {m.get('agent_id')} changed {m.get('param_name')} "
                    f"({m.get('old_value')} → {m.get('new_value')})"
                )

            # Coordinator mutations
            coord_muts = self.evolution_memory.get("coord_mutations", [])
            coord_accepted = [m for m in coord_muts if m.get("accepted")]
            if coord_accepted:
                lines.append(f"\n  System-level adjustments accepted:")
                for m in coord_accepted:
                    lines.append(
                        f"    {m.get('param_name')}: {m.get('old_value')} → {m.get('new_value')}"
                    )

        # Agent lifecycle — which perspectives were eliminated
        if self.coordinator_memory:
            dem_hist = self.coordinator_memory.get("demotion_history", {})
            if dem_hist:
                lines.append(f"\n=== RETIRED PERSPECTIVES ===")
                for aid, events in dem_hist.items():
                    # Find matching profile for feature context
                    profile = next(
                        (p for p in self.agent_profiles if p["agent_id"] == aid), None
                    )
                    feats = profile["features"] if profile else ["unknown"]
                    for e in events:
                        lines.append(
                            f"  {aid} (features: {', '.join(feats)}): "
                            f"{e.get('transition')} at round {e.get('assessment_number')} "
                            f"(performance: {e.get('r2_at_event', '?')})"
                        )

        # Batch learning curve
        if self.results:
            bh = self.results.get("training", {}).get("batch_history", [])
            if bh:
                lines.append(f"\n=== LEARNING CURVE ===")
                first_r2 = bh[0].get("val_r2", 0)
                last_r2 = bh[-1].get("val_r2", 0)
                best_r2 = max(b.get("val_r2", 0) for b in bh)
                best_batch = next(
                    b["batch_num"] for b in bh if b.get("val_r2") == best_r2
                )
                lines.append(f"  Start: {first_r2:.3f} → End: {last_r2:.3f} (peak: {best_r2:.3f} at batch {best_batch})")
                lines.append(f"  Improvement: {(last_r2 - first_r2):.3f} over {len(bh)} rounds")

                # Who dominated?
                best_counts = {}
                for b in bh:
                    ba = b.get("best_agent", "?")
                    best_counts[ba] = best_counts.get(ba, 0) + 1
                dominant = max(best_counts, key=best_counts.get)
                lines.append(
                    f"  Most consistently best performer: {dominant} "
                    f"({best_counts[dominant]}/{len(bh)} rounds)"
                )

        # Append the discovery timeline
        if self.discovery_timeline:
            lines.append(f"\n{self.discovery_timeline}")

        return "\n".join(lines)

    # ── Section generation ──────────────────────────────────────────────

    def _get_outline(self) -> list[dict]:
        """Fixed outline designed for domain insights, not ML metrics."""
        target = "the target variable"
        if self.results:
            target = self.results.get("input", {}).get("target_col", target)

        return [
            {
                "title": f"What Drives {target}",
                "focus": "key_drivers",
            },
            {
                "title": "How We Figured This Out",
                "focus": "discovery_story",
            },
            {
                "title": "Where Perspectives Clashed — and Who Won",
                "focus": "agent_debate",
            },
            {
                "title": "Surprising Findings",
                "focus": "surprises",
            },
            {
                "title": "Where the Analysis Struggles",
                "focus": "blind_spots",
            },
            {
                "title": "Actionable Takeaways",
                "focus": "recommendations",
            },
        ]

    def _generate_section(
        self,
        title: str,
        focus: str,
        previous_content: list[str],
    ) -> str:
        """Generate one section with domain-analyst framing."""
        prev_text = (
            "\n---\n".join(previous_content[-2:])
            if previous_content else "(first section)"
        )

        section_prompts = {
            "key_drivers": (
                "Analyze the feature importance ranking and agent perspectives to explain "
                "what real-world factors most strongly predict the target variable. "
                "Translate feature names into plain English (e.g., 'MedInc' = median household income, "
                "'AveOccup' = average people per household, 'Latitude/Longitude' = geographic location). "
                "Explain WHY these factors matter in the real world — what's the causal story? "
                "Compare the best-performing agent's feature set to the worst. "
                "Quantify: 'Income alone explains X% of the variation in housing values.'"
            ),
            "discovery_story": (
                "Tell the story of HOW the analysis reached its conclusions, like a team "
                "of analysts working through a problem. Use the DISCOVERY TIMELINE from the data brief. "
                "Structure it as a narrative with three acts: "
                "Act 1 — Initial hypotheses: 6 different analysis angles were tried simultaneously. "
                "Some looked at income, some at location, some at house size, age, population, etc. "
                "Act 2 — The shakeout: Within a few rounds, some perspectives proved unhelpful "
                "and were retired. Describe WHICH ones and WHY (use the demotion data). "
                "What experiments did the system try to save them? "
                "Act 3 — Convergence: The surviving perspectives refined their approaches. "
                "Which one dominated? How much did accuracy improve from start to finish? "
                "Tell it like a detective story — initial hunches, dead ends, breakthrough."
            ),
            "agent_debate": (
                "Use the INTER-PERSPECTIVE DYNAMICS data to tell the story of which "
                "analytical perspectives agreed and disagreed. Focus on: "
                "1) The biggest source of disagreement — which two viewpoints clashed most "
                "and what does that mean in domain terms? (e.g., 'The house-age perspective "
                "disagreed with the income perspective on 1,500+ valuations — meaning that "
                "age-based pricing systematically diverges from income-based pricing') "
                "2) Unexpected agreements — which perspectives agreed despite looking at "
                "different data? What does that convergence tell us? "
                "3) What the team's final consensus looks like — who has the last word "
                "and why. Cite specific disagreement/agreement counts."
            ),
            "surprises": (
                "Look at the retired perspectives and low-importance features to identify "
                "what DIDN'T matter — things that a human might expect to be important but weren't. "
                "Also highlight any features that turned out unexpectedly important. "
                "Look at the agent that was demoted/retired: what was its hypothesis, and why did it fail? "
                "What does this tell us about common misconceptions about this domain?"
            ),
            "blind_spots": (
                "Use the error distribution and the learning curve to identify where "
                "the model fails. Focus on the worst 5-10% of predictions. "
                "What kinds of cases (high-value homes? rural areas? unusual properties?) "
                "are hardest to predict? Connect the features that dominate to what's MISSING — "
                "what information would a human expert use that these features don't capture? "
                "Be specific about the magnitude: 'For 5% of cases, the model is off by more than X.'"
            ),
            "recommendations": (
                "Based on the key drivers, surprises, and blind spots, give 3-5 specific "
                "actionable recommendations. These should be things a decision-maker could DO, "
                "not vague ML suggestions. For example: 'Focus investment in areas with median "
                "income above X' or 'Be cautious about property valuations in areas with "
                "overcrowding (AveOccup > Y).' Ground every recommendation in a specific "
                "number from the analysis."
            ),
        }

        focus_guidance = section_prompts.get(focus, "Write about: " + focus)

        prompt = f"""You are a domain analyst (NOT a machine learning engineer). You're writing
a report for decision-makers who want to understand what drives {self._get_target_name()}.

Your job: translate the machine learning results below into real-world insights that
someone with zero ML knowledge can understand and act on.

RULES:
- NEVER mention "R2", "MAE", "agents", "models", "training", "batches", "features", or "mutations"
- NEVER mention agent IDs like "agent_1" or "agent_6"
- Instead, refer to "perspectives", "analysis angles", or "factor groups"
- Translate all feature names to plain English
- Every claim must cite a specific number from the data brief
- Write as if explaining to a smart business person over coffee
- Use **bold** for key insights
- 2-4 paragraphs, conversational but precise

SECTION: {title}
GUIDANCE: {focus_guidance}

DATA BRIEF:
{self.domain_brief}

PREVIOUSLY WRITTEN (avoid repetition):
{prev_text[:2000]}"""

        try:
            response = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=800,
                temperature=0.5,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"*Section generation failed: {e}*"

    def _generate_title_and_summary(
        self, sections: list[ReportSection]
    ) -> tuple[str, str]:
        """Generate a domain-focused title and summary."""
        target = self._get_target_name()

        prompt = f"""You're writing the title and one-line summary for a domain insight report
about what drives '{target}'.

Section titles: {[s.title for s in sections]}
First section excerpt: {sections[0].content[:300] if sections else ''}

Requirements:
- Title: max 10 words, sounds like a business report (not an ML paper)
- Summary: one sentence, the #1 takeaway a decision-maker should remember
- NO ML jargon (no R2, no model, no training)

Return JSON only: {{"title": "...", "summary": "..."}}"""

        try:
            response = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=100,
                temperature=0.3,
            )
            raw = response.choices[0].message.content.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            parsed = json.loads(raw)
            return parsed.get("title", f"What Drives {target}"), parsed.get("summary", "")
        except Exception:
            return f"What Drives {target}", f"Analysis of key factors affecting {target}."

    # ── Helpers ──────────────────────────────────────────────────────────

    def _get_target_name(self) -> str:
        if self.results:
            return self.results.get("input", {}).get("target_col", "the outcome")
        return "the outcome"

    def _rule_based_report(self) -> TrainingReport:
        """Generate a data-driven report without LLM, using extracted data."""
        sections = []

        # Key drivers from feature ranking
        if self.feature_ranking:
            total_imp = sum(f["importance"] for f in self.feature_ranking)
            lines = ["The analysis identified the following factors in order of importance:\n"]
            for i, f in enumerate(self.feature_ranking, 1):
                pct = f["importance"] / total_imp * 100 if total_imp > 0 else 0
                lines.append(f"{i}. **{f['name']}** — {pct:.1f}% of predictive power")
            sections.append(ReportSection(
                title="Key Drivers",
                content="\n".join(lines),
            ))

        # Agent perspectives
        if self.agent_profiles:
            lines = []
            for p in self.agent_profiles:
                r2_str = f"{p['r2']:.3f}" if p.get("r2") is not None else "n/a"
                status = "active" if p["state"] == "ACTIVE" else "retired"
                lines.append(
                    f"- **{', '.join(p['features'])}** perspective: "
                    f"accuracy={r2_str}, status={status}"
                )
            sections.append(ReportSection(
                title="Perspectives Tested",
                content="\n".join(lines),
            ))

        # Overall
        if self.results:
            ev = self.results.get("eval", {})
            r2 = ev.get("r2")
            if r2 is not None:
                content = (
                    f"The analysis explains **{r2*100:.1f}%** of the variation "
                    f"in {self._get_target_name()}. "
                    f"The typical prediction error is {ev.get('mae', '?')}."
                )
            else:
                auc = ev.get("auc")
                content = (
                    f"Classification accuracy: AUC={auc}, "
                    f"F1={ev.get('f1', '?')}, Accuracy={ev.get('accuracy', '?')}"
                )
            sections.append(ReportSection(title="Overall Accuracy", content=content))

        markdown = "\n".join(
            [f"# Analysis Report: {self._get_target_name()}\n"]
            + [f"## {s.title}\n\n{s.content}\n" for s in sections]
        )
        return TrainingReport(
            title=f"Analysis: {self._get_target_name()}",
            summary="Data-driven analysis (detailed narrative unavailable).",
            sections=sections,
            markdown=markdown,
        )

    def _load_json(self, filename: str) -> Optional[dict]:
        path = self.run_dir / filename
        if path.exists():
            try:
                return json.loads(path.read_text())
            except Exception:
                pass
        return None
