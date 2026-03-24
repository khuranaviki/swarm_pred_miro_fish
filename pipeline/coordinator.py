"""
pipeline/coordinator.py — SwarmCoordinator

A meta-agent that monitors per-agent performance and automatically
demotes under-performing agents, explains decisions via LLM, and
reactivates agents when performance recovers.

Design principles:
  - Demote (weight → BENCHED_WEIGHT) rather than delete — agents remain
    but barely contribute; they can recover.
  - Two-step demotion: ACTIVE → BENCHED → DEMOTED (and reverse on recovery)
  - Hysteresis: N consecutive bad windows to demote, M consecutive good to restore.
  - LLM role: explain *why* features lack predictive power and when recovery
    is possible. Does NOT make the pruning call — rules do.
  - Floor: always keep at least MIN_ACTIVE agents in full ACTIVE status.
  - Seasonal awareness: tracks how long each agent has been demoted.

States:
  ACTIVE   — full confidence weight, normal prediction market participation
  BENCHED  — weight = BENCHED_WEIGHT (0.05), still predicts but nearly ignored
  DEMOTED  — cluster.is_active = False, excluded from prediction market entirely

Transitions:
  ACTIVE  → BENCHED  : R² < demote_threshold for demote_window consecutive assessments
  BENCHED → DEMOTED  : R² < demote_threshold for another demote_window assessments
  DEMOTED → BENCHED  : R² > restore_threshold for restore_window assessments
  BENCHED → ACTIVE   : R² > restore_threshold for restore_window assessments
"""

import json
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Dict
from openai import OpenAI


MIN_ACTIVE       = 2      # always keep at least this many ACTIVE agents
BENCHED_WEIGHT   = 0.05   # prediction market weight for BENCHED agents


# ── Coordinator Memory ────────────────────────────────────────────────

@dataclass
class DemotionEvent:
    """Records one demotion or restore transition for an agent."""
    agent_id: str
    assessment_number: int
    transition: str           # "ACTIVE→BENCHED" | "BENCHED→DEMOTED" | "DEMOTED→BENCHED" | "BENCHED→ACTIVE"
    r2_at_event: float
    features: List[str]
    restored_at: Optional[int]   = None   # assessment number of restore (if applicable)
    r2_at_restore: Optional[float] = None
    oscillated: bool = False              # demoted again within 5 assessments of restore


class CoordinatorMemory:
    """
    Persistent memory for the SwarmCoordinator.

    What it learns
    ──────────────
    Tracks the full demotion/restore lifecycle per agent. Uses this history to:

    1. Adaptive hysteresis — chronic underperformers need more consecutive bad
       windows before demotion is reconsidered; oscillating agents need longer
       restore windows before being trusted again.

    2. Lifecycle notes — every `review_interval` assessments, an LLM reviews
       the demotion history and generates per-agent lifecycle notes:
         "agent_2 has been demoted 3× — its features are structurally useless
          for within-group prediction; consider removing from clustering."
         "agent_6 recovered in Q4 last time — check for seasonal reactivation."

    3. Restore throttle — if an agent oscillated (re-demoted within 5
       assessments of its last restore), its restore window doubles.

    Persistence
    ───────────
    `demotion_history` and `lifecycle_notes` are saved to disk after every
    event so they survive restarts and accumulate across runs.
    """

    def __init__(
        self,
        persist_path: Optional[str] = None,
        review_interval: int = 3,
        llm_client=None,
    ):
        self.persist_path    = Path(persist_path) if persist_path else None
        self.review_interval = review_interval
        self.llm_client      = llm_client

        # agent_id → list of DemotionEvent
        self.demotion_history: Dict[str, List[DemotionEvent]] = {}
        # agent_id → LLM-generated lifecycle note
        self.lifecycle_notes: Dict[str, str] = {}

        self._assessments_since_review: int = 0

        if self.persist_path and self.persist_path.exists():
            self._load()

    # ── Public API ────────────────────────────────────────────────────

    def record_event(
        self,
        agent_id: str,
        assessment_number: int,
        transition: str,
        r2: float,
        features: List[str],
    ) -> None:
        """Record a state-change event for an agent."""
        history = self.demotion_history.setdefault(agent_id, [])

        event = DemotionEvent(
            agent_id=agent_id,
            assessment_number=assessment_number,
            transition=transition,
            r2_at_event=r2,
            features=list(features),
        )

        # If this is a restore (DEMOTED→BENCHED or BENCHED→ACTIVE), link to last demotion
        if "→BENCHED" in transition or "→ACTIVE" in transition:
            for past in reversed(history):
                if past.restored_at is None and "DEMOTED" in past.transition or "BENCHED" in past.transition:
                    past.restored_at  = assessment_number
                    past.r2_at_restore = r2
                    # Mark oscillation: if re-demoted within 5 assessments of last restore
                    if past.restored_at and (assessment_number - past.restored_at) <= 5:
                        past.oscillated = True
                    break

        history.append(event)
        self._save()

    def adjusted_windows(
        self,
        agent_id: str,
        base_demote_window: int,
        base_restore_window: int,
    ) -> tuple:
        """
        Return (demote_window, restore_window) adapted to this agent's history.

        Rules:
          - Each time demoted (+1 to demote_window, up to base+3): chronic
            underperformers need stronger evidence before we act
          - Each oscillation (+2 to restore_window): don't restore too quickly
            an agent that immediately got re-demoted last time
        """
        history = self.demotion_history.get(agent_id, [])
        times_demoted  = sum(1 for e in history if "→BENCHED" in e.transition or "→DEMOTED" in e.transition)
        oscillations   = sum(1 for e in history if e.oscillated)

        demote_w  = min(base_demote_window  + max(0, times_demoted - 1),  base_demote_window + 3)
        restore_w = min(base_restore_window + oscillations * 2,           base_restore_window + 6)
        return demote_w, restore_w

    def times_demoted(self, agent_id: str) -> int:
        history = self.demotion_history.get(agent_id, [])
        return sum(1 for e in history if "→BENCHED" in e.transition or "→DEMOTED" in e.transition)

    def on_assessment(self, stats: dict) -> None:
        """
        Called after each assessment. Triggers LLM lifecycle review every
        `review_interval` assessments if history exists.
        """
        self._assessments_since_review += 1
        if (self._assessments_since_review >= self.review_interval
                and self.llm_client
                and self.demotion_history):
            self._llm_lifecycle_review(stats)
            self._assessments_since_review = 0

    # ── LLM review ────────────────────────────────────────────────────

    def _llm_lifecycle_review(self, stats: dict) -> None:
        """
        Ask LLM to review each agent's demotion history and produce lifecycle notes.
        Updates self.lifecycle_notes in place.
        """
        lines = []
        for aid, history in self.demotion_history.items():
            s = stats.get(aid, {})
            times  = self.times_demoted(aid)
            oscils = sum(1 for e in history if e.oscillated)
            feats  = s.get("features", [])
            lines.append(
                f"  {aid} [{s.get('cluster_type','')}]  "
                f"demotions={times}  oscillations={oscils}  "
                f"current_r2={s.get('r2', 'n/a')}  "
                f"features=[{', '.join(feats[:3])}]"
            )

        prompt = (
            "You are reviewing the lifecycle health of agents in a shipment forecasting swarm.\n"
            "Target is z-score within each facility. Features drive within-group deviation predictions.\n\n"
            "Agent demotion history:\n" + "\n".join(lines) + "\n\n"
            "For EACH agent listed, write exactly one line:\n"
            "[agent_id]: <lifecycle diagnosis> | <recommended action>\n\n"
            "Diagnosis options: STRUCTURALLY_WEAK, SEASONALLY_WEAK, TEMPORARILY_WEAK, RECOVERING\n"
            "Action options: REMOVE_FROM_CLUSTERING, MONITOR_SEASONALLY, KEEP_BENCHED, RESTORE_CANDIDATE\n"
            "Be specific. Max 15 words per segment."
        )
        try:
            resp = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0.2,
            )
            raw = resp.choices[0].message.content.strip()
            for line in raw.split("\n"):
                line = line.strip()
                if not line:
                    continue
                for aid in self.demotion_history:
                    if aid in line:
                        self.lifecycle_notes[aid] = line.split(":", 1)[-1].strip()
                        break
            self._save()
        except Exception:
            pass

    # ── Persistence ───────────────────────────────────────────────────

    def _save(self) -> None:
        if not self.persist_path:
            return
        try:
            data = {
                "demotion_history": {
                    aid: [
                        {k: v for k, v in vars(e).items()}
                        for e in events
                    ]
                    for aid, events in self.demotion_history.items()
                },
                "lifecycle_notes": self.lifecycle_notes,
            }
            self.persist_path.write_text(json.dumps(data, indent=2))
        except Exception:
            pass

    def _load(self) -> None:
        try:
            data = json.loads(self.persist_path.read_text())
            for aid, events in data.get("demotion_history", {}).items():
                self.demotion_history[aid] = [
                    DemotionEvent(**{
                        k: v for k, v in e.items()
                        if k in DemotionEvent.__dataclass_fields__
                    })
                    for e in events
                ]
            self.lifecycle_notes = data.get("lifecycle_notes", {})
        except Exception:
            pass


@dataclass
class AgentDecision:
    agent_id: str
    cluster_type: str
    previous_state: str           # ACTIVE | BENCHED | DEMOTED
    new_state: str
    r2: float
    mae: float
    features: List[str]
    rule_reason: str
    llm_explanation: Optional[str] = None


@dataclass
class CoordinatorReport:
    assessment_number: int
    decisions: List[AgentDecision]
    agent_states: Dict[str, str]  # current state snapshot
    n_active: int
    n_benched: int
    n_demoted: int
    llm_swarm_summary: Optional[str] = None


class SwarmCoordinator:
    """
    Monitors agent performance and manages their lifecycle states.

    Call assess() after each eval or every N feedback actuals.
    The coordinator updates agent.cluster.is_active and agent.weight_override
    directly on the SwarmAgent objects passed in.
    """

    def __init__(
        self,
        min_active: int = MIN_ACTIVE,
        demote_r2_threshold: float = -0.10,
        restore_r2_threshold: float = 0.10,
        demote_window: int = 2,
        restore_window: int = 2,
        benched_weight: float = BENCHED_WEIGHT,
        use_llm: bool = True,
        llm_client: Optional[OpenAI] = None,
        memory_path: Optional[str] = "./coordinator_memory.json",
    ):
        self.min_active = min_active
        self.demote_r2_threshold = demote_r2_threshold
        self.restore_r2_threshold = restore_r2_threshold
        self.demote_window = demote_window
        self.restore_window = restore_window
        self.benched_weight = benched_weight
        self.use_llm = use_llm
        self.llm_client = llm_client

        # Per-agent tracking
        self._states: Dict[str, str] = {}           # agent_id → ACTIVE|BENCHED|DEMOTED
        self._bad_windows: Dict[str, int] = {}      # consecutive bad assessment windows
        self._good_windows: Dict[str, int] = {}     # consecutive good assessment windows
        self._demoted_at: Dict[str, int] = {}       # assessment number when demoted
        self._assessment_count: int = 0

        self.history: List[CoordinatorReport] = []

        # Persistent memory — adaptive hysteresis + lifecycle notes
        self.memory = CoordinatorMemory(
            persist_path=memory_path,
            review_interval=3,
            llm_client=llm_client if use_llm else None,
        )

    def assess(
        self,
        agents: dict,
        per_agent_eval: list,
    ) -> CoordinatorReport:
        """
        Assess all agents and update their states.

        Args:
            agents:         orchestrator.agents dict (agent_id → SwarmAgent)
            per_agent_eval: ev.per_agent from evaluator (list[AgentEvalResult])

        Returns:
            CoordinatorReport with all decisions and current state snapshot.
        """
        self._assessment_count += 1

        # Build stats lookup
        stats: Dict[str, dict] = {}
        for ae in per_agent_eval:
            agent = agents.get(ae.agent_id)
            stats[ae.agent_id] = {
                "r2":           ae.r2,
                "mae":          ae.mae,
                "cluster_type": ae.cluster_type,
                "features":     list(agent.feature_names) if agent else [],
            }

        # Initialise state for any new agents
        for aid in stats:
            if aid not in self._states:
                self._states[aid]      = "ACTIVE"
                self._bad_windows[aid] = 0
                self._good_windows[aid] = 0

        decisions: List[AgentDecision] = []

        # ── Evaluate each agent ──────────────────────────────────────────
        for aid, s in stats.items():
            prev   = self._states[aid]
            r2     = s["r2"]
            new    = prev

            # Use adaptive windows from memory (longer for chronic underperformers)
            demote_w, restore_w = self.memory.adjusted_windows(
                aid, self.demote_window, self.restore_window
            )

            if prev in ("ACTIVE", "BENCHED"):
                if r2 < self.demote_r2_threshold:
                    self._bad_windows[aid]  = self._bad_windows.get(aid, 0) + 1
                    self._good_windows[aid] = 0
                else:
                    self._bad_windows[aid]  = 0
                    self._good_windows[aid] = self._good_windows.get(aid, 0) + 1

                if self._bad_windows[aid] >= demote_w:
                    # Protect minimum active floor
                    n_active_now = sum(1 for st in self._states.values() if st == "ACTIVE")
                    can_demote = (prev == "ACTIVE" and n_active_now > self.min_active) \
                                 or prev == "BENCHED"
                    if can_demote:
                        new = "BENCHED" if prev == "ACTIVE" else "DEMOTED"
                        self._bad_windows[aid] = 0

            elif prev == "DEMOTED":
                if r2 >= self.restore_r2_threshold:
                    self._good_windows[aid] = self._good_windows.get(aid, 0) + 1
                    self._bad_windows[aid]  = 0
                else:
                    self._good_windows[aid] = 0

                if self._good_windows[aid] >= restore_w:
                    new = "BENCHED"   # probationary restore, not straight to ACTIVE
                    self._good_windows[aid] = 0

            # Record decision if state changed
            if new != prev:
                self._states[aid] = new
                if new in ("BENCHED", "DEMOTED"):
                    self._demoted_at[aid] = self._assessment_count

                transition = f"{prev}→{new}"
                decisions.append(AgentDecision(
                    agent_id=aid,
                    cluster_type=s["cluster_type"],
                    previous_state=prev,
                    new_state=new,
                    r2=r2,
                    mae=s["mae"],
                    features=s["features"],
                    rule_reason=self._build_rule_reason(aid, prev, new, s),
                ))
                # Persist to memory for adaptive hysteresis + lifecycle review
                self.memory.record_event(
                    agent_id=aid,
                    assessment_number=self._assessment_count,
                    transition=transition,
                    r2=r2,
                    features=s["features"],
                )

        # ── Apply states to agent objects ────────────────────────────────
        self._apply_states(agents)

        # ── LLM explanations (batched, one call for all decisions) ───────
        if self.use_llm and self.llm_client and decisions:
            self._add_llm_explanations(decisions, stats)

        # ── LLM swarm health summary ─────────────────────────────────────
        summary = None
        if self.use_llm and self.llm_client:
            summary = self._llm_swarm_summary(stats)

        n_active  = sum(1 for st in self._states.values() if st == "ACTIVE")
        n_benched = sum(1 for st in self._states.values() if st == "BENCHED")
        n_demoted = sum(1 for st in self._states.values() if st == "DEMOTED")

        report = CoordinatorReport(
            assessment_number=self._assessment_count,
            decisions=decisions,
            agent_states=dict(self._states),
            n_active=n_active,
            n_benched=n_benched,
            n_demoted=n_demoted,
            llm_swarm_summary=summary,
        )
        self.history.append(report)

        # Trigger LLM lifecycle review every review_interval assessments
        self.memory.on_assessment(stats)

        return report

    # ── State application ────────────────────────────────────────────────

    def _apply_states(self, agents: dict) -> None:
        """Write coordinator state decisions back onto SwarmAgent objects."""
        for aid, state in self._states.items():
            agent = agents.get(aid)
            if agent is None:
                continue
            if state == "ACTIVE":
                agent.cluster.is_active = True
                agent.weight_override   = None
            elif state == "BENCHED":
                agent.cluster.is_active = True    # still predicts
                agent.weight_override   = self.benched_weight
            elif state == "DEMOTED":
                agent.cluster.is_active = False   # excluded entirely
                agent.weight_override   = 0.0

    # ── Reason builders ──────────────────────────────────────────────────

    def _build_rule_reason(self, aid, prev, new, s) -> str:
        r2    = s["r2"]
        feats = ", ".join(s.get("features", [])[:3]) or "unknown"
        if new == "BENCHED" and prev == "ACTIVE":
            return (
                f"R²={r2:.3f} below {self.demote_r2_threshold} for "
                f"{self.demote_window} consecutive windows. "
                f"Features [{feats}] show no within-group predictive power. "
                f"Moved to BENCH (weight={self.benched_weight})."
            )
        if new == "DEMOTED" and prev == "BENCHED":
            return (
                f"R²={r2:.3f} sustained below threshold while benched. "
                f"Features [{feats}] confirmed non-predictive. Fully excluded."
            )
        if new == "BENCHED" and prev == "DEMOTED":
            return (
                f"R²={r2:.3f} exceeded restore threshold {self.restore_r2_threshold} "
                f"for {self.restore_window} windows. Restored to BENCH (probation)."
            )
        if new == "ACTIVE" and prev == "BENCHED":
            return (
                f"R²={r2:.3f} sustained above threshold. Restored to full ACTIVE."
            )
        return f"No change: {prev}"

    # ── LLM calls ────────────────────────────────────────────────────────

    def _add_llm_explanations(self, decisions: List[AgentDecision], stats: dict) -> None:
        """Batch a single LLM call to explain all state-change decisions."""
        lines = []
        for d in decisions:
            s = stats.get(d.agent_id, {})
            feats = ", ".join(s.get("features", []))
            lines.append(
                f"  {d.agent_id} [{d.cluster_type}] {d.previous_state}→{d.new_state}  "
                f"R²={d.r2:.3f}  features=[{feats}]"
            )

        prompt = (
            "You are a ML coordinator for a swarm of LightGBM agents predicting "
            "shipment volumes. The target is z-score normalised within each facility "
            "(within-group deviation, mean≈0).\n\n"
            "The following agents changed state this assessment:\n"
            + "\n".join(lines)
            + "\n\n"
            "For EACH agent, reply with one line: [agent_id]: <why these features "
            "lack within-group predictive power> | <one condition under which this "
            "agent might recover>\n"
            "Be concrete about the features listed. Max 20 words per segment."
        )
        try:
            resp = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=350,
                temperature=0.2,
            )
            raw = resp.choices[0].message.content.strip()
            for line in raw.split("\n"):
                line = line.strip()
                if not line:
                    continue
                for d in decisions:
                    if d.agent_id in line:
                        d.llm_explanation = line.split(":", 1)[-1].strip()
                        break
        except Exception:
            pass

    def _llm_swarm_summary(self, stats: dict) -> Optional[str]:
        """2-sentence LLM assessment of overall swarm health."""
        lines = []
        for aid, s in stats.items():
            state = self._states.get(aid, "ACTIVE")
            feats = ", ".join(s.get("features", [])[:2])
            lines.append(
                f"  {aid} [{s.get('cluster_type','')}] {state}  "
                f"R²={s['r2']:.3f}  MAE={s['mae']:.3f}  features=[{feats}]"
            )
        prompt = (
            "Swarm of LightGBM agents for within-facility shipment z-score prediction.\n\n"
            "Current state:\n" + "\n".join(lines) + "\n\n"
            "In exactly 2 sentences: "
            "(1) Which agents carry the prediction quality and why? "
            "(2) What single change would most improve the ensemble?"
        )
        try:
            resp = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=120,
                temperature=0.3,
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            return None

    # ── Reporting ────────────────────────────────────────────────────────

    def print_report(self, report: CoordinatorReport) -> None:
        print("\n" + "=" * 60)
        print("  SWARM COORDINATOR — Agent Health Assessment")
        print("=" * 60)
        print(f"  Assessment #{report.assessment_number}  |  "
              f"Active={report.n_active}  Benched={report.n_benched}  "
              f"Demoted={report.n_demoted}")

        if not report.decisions:
            print("  No state changes — all agents stable.")
        else:
            print(f"\n  State changes this assessment ({len(report.decisions)}):")
            for d in report.decisions:
                arrow = f"{d.previous_state} → {d.new_state}"
                icon  = "🔻" if d.new_state in ("BENCHED", "DEMOTED") else "🔺"
                print(f"\n  {icon} {d.agent_id:<12} [{arrow}]  "
                      f"R²={d.r2:.3f}  MAE={d.mae:.3f}")
                print(f"     Rule : {d.rule_reason}")
                if d.llm_explanation:
                    print(f"     LLM  : {d.llm_explanation}")

        print(f"\n  Current agent roster:")
        for aid, state in sorted(report.agent_states.items()):
            age = ""
            if state == "DEMOTED" and aid in self._demoted_at:
                age = f"  (demoted {self._assessment_count - self._demoted_at[aid]} assessments ago)"
            bar = {"ACTIVE": "█████", "BENCHED": "░░▒▒▒", "DEMOTED": "─────"}.get(state, "?????")
            times = self.memory.times_demoted(aid)
            times_str = f"  [×{times} demoted]" if times > 0 else ""
            note = self.memory.lifecycle_notes.get(aid, "")
            note_str = f"\n      Lifecycle: {note}" if note else ""
            print(f"    {aid:<12} {bar}  {state}{age}{times_str}{note_str}")

        if report.llm_swarm_summary:
            print(f"\n  Swarm health: {report.llm_swarm_summary}")
        print()
