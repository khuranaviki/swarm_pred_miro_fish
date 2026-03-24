"""
pipeline/graph_memory.py — NetworkX Knowledge Graph Memory (MiroFish-inspired)

Replaces flat episodic memory with a relational knowledge graph that captures:
  - Agent → performed_well_in → Context relationships
  - Feature → caused_error → Agent relationships
  - Context → regime_shift → Context temporal transitions
  - Agent → agrees_with → Agent (when predictions converge)
  - Agent → disagrees_with → Agent (when predictions diverge)

The graph auto-builds from prediction episodes (like Zep auto-extracts from
natural language). Query patterns support the orchestrator, debate system,
and report agent.

Uses NetworkX (local, no external service dependency).
"""

import json
import time
import numpy as np
import networkx as nx
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from collections import defaultdict


@dataclass
class GraphEpisode:
    """One prediction episode to ingest into the graph."""
    run_id: int
    batch_num: int
    agent_id: str
    cluster_type: str
    prediction: float
    actual: Optional[float]
    error: Optional[float]
    confidence: float
    context_bucket: str
    top_features: list  # [(feature_name, value, importance)]
    key_drivers: list
    timestamp: float = field(default_factory=time.time)


class SwarmKnowledgeGraph:
    """
    NetworkX-based knowledge graph for the prediction swarm.

    Node types:
        - agent: {type: "agent", cluster_type, total_predictions, avg_error}
        - feature: {type: "feature", name}
        - context: {type: "context", bucket_label}
        - regime: {type: "regime", description}

    Edge types:
        - RELIABLE_IN: agent → context (weight = reliability score 0-1)
        - UNRELIABLE_IN: agent → context (weight = error magnitude)
        - DRIVEN_BY: prediction outcome driven by feature (weight = importance)
        - CAUSED_ERROR: feature pattern → agent (weight = error magnitude)
        - AGREES_WITH: agent → agent (weight = agreement frequency)
        - DISAGREES_WITH: agent → agent (weight = disagreement frequency)
        - PRECEDED_BY: context → context (temporal regime transitions)
    """

    def __init__(self, persist_path: Optional[str] = None):
        self.G = nx.DiGraph()
        self.persist_path = Path(persist_path) if persist_path else None
        self._episode_count = 0
        self._agreement_buffer: list = []  # buffer of recent multi-agent predictions
        self._consolidation_interval = 20

        if self.persist_path and self.persist_path.exists():
            self._load()

    def ingest_episode(self, episode: GraphEpisode) -> None:
        """Ingest one prediction episode and auto-extract graph relationships."""
        self._episode_count += 1

        # Ensure agent node exists
        if not self.G.has_node(episode.agent_id):
            self.G.add_node(episode.agent_id, type="agent",
                            cluster_type=episode.cluster_type,
                            total_predictions=0, total_error=0.0,
                            avg_error=0.0, prediction_count=0)
        agent_data = self.G.nodes[episode.agent_id]
        agent_data["total_predictions"] = agent_data.get("total_predictions", 0) + 1

        # Ensure context node exists
        ctx_node = f"ctx:{episode.context_bucket}"
        if not self.G.has_node(ctx_node):
            self.G.add_node(ctx_node, type="context",
                            bucket_label=episode.context_bucket,
                            episode_count=0)
        self.G.nodes[ctx_node]["episode_count"] = self.G.nodes[ctx_node].get("episode_count", 0) + 1

        # If we have actuals, build error-based edges
        if episode.actual is not None and episode.error is not None:
            abs_error = abs(episode.error)
            agent_data["total_error"] = agent_data.get("total_error", 0) + abs_error
            agent_data["prediction_count"] = agent_data.get("prediction_count", 0) + 1
            agent_data["avg_error"] = (
                agent_data["total_error"] / agent_data["prediction_count"]
            )

            # RELIABLE_IN or UNRELIABLE_IN edge
            edge_key = (episode.agent_id, ctx_node)
            if abs_error < agent_data["avg_error"]:
                self._update_reliability_edge(
                    episode.agent_id, ctx_node, "RELIABLE_IN", abs_error
                )
            else:
                self._update_reliability_edge(
                    episode.agent_id, ctx_node, "UNRELIABLE_IN", abs_error
                )

            # Feature → CAUSED_ERROR edges for high-error episodes
            if abs_error > agent_data["avg_error"] * 1.5:
                for feat_name, feat_val, feat_imp in episode.top_features[:3]:
                    feat_node = f"feat:{feat_name}"
                    if not self.G.has_node(feat_node):
                        self.G.add_node(feat_node, type="feature", name=feat_name)
                    edge_data = self.G.get_edge_data(feat_node, episode.agent_id)
                    if edge_data and edge_data.get("relation") == "CAUSED_ERROR":
                        edge_data["weight"] = edge_data["weight"] * 0.8 + abs_error * 0.2
                        edge_data["count"] = edge_data.get("count", 1) + 1
                        edge_data["last_value"] = feat_val
                    else:
                        self.G.add_edge(feat_node, episode.agent_id,
                                        relation="CAUSED_ERROR",
                                        weight=abs_error, count=1,
                                        last_value=feat_val)

        # Feature → DRIVEN_BY edges (always, for importance tracking)
        for feat_name, feat_val, feat_imp in episode.top_features[:3]:
            feat_node = f"feat:{feat_name}"
            if not self.G.has_node(feat_node):
                self.G.add_node(feat_node, type="feature", name=feat_name)
            self.G.add_edge(episode.agent_id, feat_node,
                            relation="DRIVEN_BY",
                            weight=feat_imp, last_value=feat_val)

        # Periodic save
        if self._episode_count % self._consolidation_interval == 0:
            self._save()

    def ingest_multi_agent_round(
        self,
        episodes: list[GraphEpisode],
        agreement_threshold: float = 0.05,
    ) -> None:
        """
        Ingest a full prediction round (all agents predicting same row).
        Builds AGREES_WITH / DISAGREES_WITH edges between agents.
        """
        for ep in episodes:
            self.ingest_episode(ep)

        if len(episodes) < 2:
            return

        predictions = {ep.agent_id: ep.prediction for ep in episodes}
        pred_mean = np.mean(list(predictions.values()))
        pred_range = max(predictions.values()) - min(predictions.values())

        if pred_range < 1e-9:
            return

        for i, ep1 in enumerate(episodes):
            for ep2 in episodes[i + 1:]:
                relative_diff = abs(ep1.prediction - ep2.prediction) / (pred_range + 1e-9)

                if relative_diff < agreement_threshold:
                    self._update_agent_relation(
                        ep1.agent_id, ep2.agent_id, "AGREES_WITH"
                    )
                elif relative_diff > 0.5:
                    self._update_agent_relation(
                        ep1.agent_id, ep2.agent_id, "DISAGREES_WITH"
                    )

    def record_regime_transition(
        self, prev_bucket: str, new_bucket: str, batch_num: int
    ) -> None:
        """Record a temporal context transition (regime shift)."""
        prev_node = f"ctx:{prev_bucket}"
        new_node = f"ctx:{new_bucket}"
        for node in [prev_node, new_node]:
            if not self.G.has_node(node):
                self.G.add_node(node, type="context",
                                bucket_label=node.split(":")[1],
                                episode_count=0)
        edge_data = self.G.get_edge_data(prev_node, new_node)
        if edge_data and edge_data.get("relation") == "PRECEDED_BY":
            edge_data["count"] = edge_data.get("count", 0) + 1
            edge_data["last_batch"] = batch_num
        else:
            self.G.add_edge(prev_node, new_node,
                            relation="PRECEDED_BY",
                            count=1, last_batch=batch_num)

    # ── Query API ──────────────────────────────────────────────────────

    def get_reliable_agents(self, context_bucket: str, top_k: int = 3) -> list:
        """Return agents most reliable in this context, sorted by reliability."""
        ctx_node = f"ctx:{context_bucket}"
        if not self.G.has_node(ctx_node):
            return []

        reliable = []
        for src, dst, data in self.G.in_edges(ctx_node, data=True):
            if data.get("relation") == "RELIABLE_IN":
                reliable.append({
                    "agent_id": src,
                    "reliability_score": 1.0 / (data.get("avg_error", 1.0) + 1e-9),
                    "episode_count": data.get("count", 0),
                })
        reliable.sort(key=lambda x: -x["reliability_score"])
        return reliable[:top_k]

    def get_error_causing_features(self, agent_id: str, top_k: int = 5) -> list:
        """Return features that most frequently cause errors for this agent."""
        results = []
        for src, dst, data in self.G.in_edges(agent_id, data=True):
            if data.get("relation") == "CAUSED_ERROR":
                node_data = self.G.nodes.get(src, {})
                results.append({
                    "feature": node_data.get("name", src),
                    "error_weight": data.get("weight", 0),
                    "occurrence_count": data.get("count", 0),
                    "last_value": data.get("last_value"),
                })
        results.sort(key=lambda x: -x["error_weight"] * x["occurrence_count"])
        return results[:top_k]

    def get_agent_alliances(self, agent_id: str) -> dict:
        """Return which agents this one typically agrees/disagrees with."""
        agrees = []
        disagrees = []
        for src, dst, data in self.G.out_edges(agent_id, data=True):
            if data.get("relation") == "AGREES_WITH":
                agrees.append({"agent_id": dst, "count": data.get("count", 0)})
            elif data.get("relation") == "DISAGREES_WITH":
                disagrees.append({"agent_id": dst, "count": data.get("count", 0)})
        # Also check incoming edges (agreement is bidirectional)
        for src, dst, data in self.G.in_edges(agent_id, data=True):
            if data.get("relation") == "AGREES_WITH":
                agrees.append({"agent_id": src, "count": data.get("count", 0)})
            elif data.get("relation") == "DISAGREES_WITH":
                disagrees.append({"agent_id": src, "count": data.get("count", 0)})
        return {"agrees_with": agrees, "disagrees_with": disagrees}

    def get_regime_transitions(self, context_bucket: str) -> list:
        """Return contexts that typically follow this one (regime shifts)."""
        ctx_node = f"ctx:{context_bucket}"
        if not self.G.has_node(ctx_node):
            return []
        transitions = []
        for src, dst, data in self.G.out_edges(ctx_node, data=True):
            if data.get("relation") == "PRECEDED_BY":
                transitions.append({
                    "next_context": dst.replace("ctx:", ""),
                    "count": data.get("count", 0),
                    "last_batch": data.get("last_batch"),
                })
        transitions.sort(key=lambda x: -x["count"])
        return transitions

    def get_graph_summary(self) -> dict:
        """Return high-level graph statistics."""
        node_types = defaultdict(int)
        for _, data in self.G.nodes(data=True):
            node_types[data.get("type", "unknown")] += 1

        edge_types = defaultdict(int)
        for _, _, data in self.G.edges(data=True):
            edge_types[data.get("relation", "unknown")] += 1

        return {
            "total_nodes": self.G.number_of_nodes(),
            "total_edges": self.G.number_of_edges(),
            "node_types": dict(node_types),
            "edge_types": dict(edge_types),
            "episodes_ingested": self._episode_count,
        }

    def get_context_for_report(self, agent_id: str) -> str:
        """Generate a text summary of graph knowledge about an agent (for LLM prompts)."""
        lines = []

        # Reliability contexts
        for _, dst, data in self.G.out_edges(agent_id, data=True):
            if data.get("relation") == "RELIABLE_IN":
                ctx = dst.replace("ctx:", "")
                lines.append(f"- Reliable in context '{ctx}' (score: {data.get('avg_error', 0):.3f})")

        # Error-causing features
        error_feats = self.get_error_causing_features(agent_id, top_k=3)
        for ef in error_feats:
            lines.append(
                f"- Feature '{ef['feature']}' causes errors "
                f"({ef['occurrence_count']}x, weight={ef['error_weight']:.3f})"
            )

        # Alliances
        alliances = self.get_agent_alliances(agent_id)
        if alliances["agrees_with"]:
            partners = ", ".join(a["agent_id"] for a in alliances["agrees_with"][:3])
            lines.append(f"- Typically agrees with: {partners}")
        if alliances["disagrees_with"]:
            rivals = ", ".join(a["agent_id"] for a in alliances["disagrees_with"][:3])
            lines.append(f"- Typically disagrees with: {rivals}")

        return "\n".join(lines) if lines else "No graph knowledge available yet."

    # ── Internal helpers ───────────────────────────────────────────────

    def _update_reliability_edge(
        self, agent_id: str, ctx_node: str, relation: str, error: float
    ) -> None:
        edge_data = self.G.get_edge_data(agent_id, ctx_node)
        if edge_data and edge_data.get("relation") == relation:
            # EWMA update
            edge_data["avg_error"] = edge_data.get("avg_error", error) * 0.8 + error * 0.2
            edge_data["count"] = edge_data.get("count", 0) + 1
        else:
            # Remove opposite edge if exists
            opposite = "UNRELIABLE_IN" if relation == "RELIABLE_IN" else "RELIABLE_IN"
            if self.G.has_edge(agent_id, ctx_node):
                existing = self.G.get_edge_data(agent_id, ctx_node)
                if existing.get("relation") == opposite:
                    self.G.remove_edge(agent_id, ctx_node)
            self.G.add_edge(agent_id, ctx_node,
                            relation=relation, avg_error=error, count=1)

    def _update_agent_relation(
        self, agent1: str, agent2: str, relation: str
    ) -> None:
        edge_data = self.G.get_edge_data(agent1, agent2)
        if edge_data and edge_data.get("relation") == relation:
            edge_data["count"] = edge_data.get("count", 0) + 1
        else:
            if self.G.has_edge(agent1, agent2):
                self.G.remove_edge(agent1, agent2)
            self.G.add_edge(agent1, agent2, relation=relation, count=1)

    # ── Persistence ────────────────────────────────────────────────────

    def _save(self) -> None:
        if not self.persist_path:
            return
        try:
            data = nx.node_link_data(self.G)
            data["_episode_count"] = self._episode_count
            self.persist_path.write_text(json.dumps(data, indent=2, default=str))
        except Exception:
            pass

    def _load(self) -> None:
        try:
            data = json.loads(self.persist_path.read_text())
            self._episode_count = data.pop("_episode_count", 0)
            self.G = nx.node_link_graph(data)
        except Exception:
            self.G = nx.DiGraph()

    def save(self) -> None:
        """Public save — call at end of training."""
        self._save()
