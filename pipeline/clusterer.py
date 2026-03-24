"""
pipeline/clusterer.py
Clusters features into groups using hierarchical agglomerative clustering
on the correlation matrix. Each cluster becomes one agent's domain.
Assigns a semantic type (TEMPORAL, VOLUME, STRUCTURAL, DEMAND, EXTERNAL, NOISE)
based on the cluster's statistical signature.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from .profiler import ProfileResult


AGENT_TYPES = {
    "TEMPORAL":   {"color": "#22d3ee", "role": "Time-lagged momentum & autocorrelated decay"},
    "VOLUME":     {"color": "#a78bfa", "role": "Throughput, capacity & volume dynamics"},
    "STRUCTURAL": {"color": "#4ade80", "role": "Stable structural & network topology signals"},
    "DEMAND":     {"color": "#fbbf24", "role": "Demand forecasting & market signals"},
    "EXTERNAL":   {"color": "#fb923c", "role": "Independent external signal"},
    "NOISE":      {"color": "#5a5a80", "role": "Low-signal — deprioritised by orchestrator"},
}


@dataclass
class FeatureCluster:
    cluster_id: int
    features: list[str]
    agent_type: str
    color: str
    role: str
    avg_autocorr: float
    avg_variance: float
    avg_within_corr: float          # mean pairwise |corr| within cluster
    feature_importance: dict[str, float]   # feature -> relative importance weight
    top_features: list[tuple[str, float]]  # top 3 by importance
    is_active: bool = True          # False = noise/dormant


@dataclass
class ClusterResult:
    clusters: list[FeatureCluster]
    n_active: int
    n_dormant: int
    feature_to_cluster: dict[str, int]   # feature name -> cluster_id


def cluster_features(
    df: pd.DataFrame,
    profile: ProfileResult,
    corr_threshold: float = 0.55,
    max_active_agents: int = 6,
    feature_strategy: str = "cluster",
    y: "pd.Series" = None,
    llm_client=None,
    target_info: dict = None,
) -> ClusterResult:
    """
    Cluster features using hierarchical agglomerative clustering
    on the absolute Pearson correlation matrix.

    feature_strategy:
      "cluster"          — default: split features into correlated groups (specialist agents)
      "cluster_overlap"  — each agent gets 60-80% of features with overlap;
                           Agent 1 = all features, others = smart subsets
      "all_features"     — each agent gets ALL features; diversity comes from different
                           training trajectories and hyperparameter evolution (deep-ensemble style)
      "adaptive"         — LLM-directed initial assignment; Agent 1 always gets all features
    """
    if feature_strategy == "adaptive":
        return _llm_feature_clusters(df, profile, max_active_agents, y=y,
                                     llm_client=llm_client, target_info=target_info)
    if feature_strategy == "all_features":
        return _all_features_clusters(df, profile, max_active_agents)
    if feature_strategy == "cluster_overlap":
        return _overlapping_clusters(df, profile, max_active_agents, y=y)
    cols = list(df.columns)
    n = len(cols)

    if n == 1:
        return _single_cluster(cols, profile, max_active_agents)

    # Build distance matrix from |correlation|
    corr_abs = profile.corr_matrix.abs().values
    # NaN correlations (zero-variance features) → treat as uncorrelated (0)
    corr_abs = np.nan_to_num(corr_abs, nan=0.0)
    np.fill_diagonal(corr_abs, 1.0)

    # Distance = 1 - |correlation|
    dist_matrix = 1.0 - corr_abs
    np.fill_diagonal(dist_matrix, 0.0)
    dist_matrix = np.clip(dist_matrix, 0, None)

    # Condensed distance vector for scipy
    condensed = squareform(dist_matrix, checks=False)

    # Complete linkage (same as our single-linkage max-corr approach)
    Z = linkage(condensed, method="complete")

    # Cut tree at threshold distance = 1 - corr_threshold
    cut = 1.0 - corr_threshold
    labels = fcluster(Z, t=cut, criterion="distance")

    # Group features by cluster label
    cluster_map: dict[int, list[str]] = {}
    for col, lbl in zip(cols, labels):
        cluster_map.setdefault(int(lbl), []).append(col)

    clusters = []
    for cid, feats in cluster_map.items():
        cl = _characterise_cluster(cid, feats, profile, df)
        clusters.append(cl)

    # Sort: active first, then by size desc
    clusters.sort(key=lambda c: (not c.is_active, -len(c.features)))

    # Cap active agents
    active_count = 0
    for cl in clusters:
        if cl.agent_type == "NOISE":
            cl.is_active = False
        elif active_count < max_active_agents:
            cl.is_active = True
            active_count += 1
        else:
            cl.is_active = False

    feature_to_cluster = {
        feat: cl.cluster_id
        for cl in clusters
        for feat in cl.features
    }

    return ClusterResult(
        clusters=clusters,
        n_active=sum(1 for c in clusters if c.is_active),
        n_dormant=sum(1 for c in clusters if not c.is_active),
        feature_to_cluster=feature_to_cluster,
    )


def _characterise_cluster(
    cid: int,
    feats: list[str],
    profile: ProfileResult,
    df: pd.DataFrame,
) -> FeatureCluster:
    avg_ac  = float(np.mean([abs(profile.profiles[f].autocorr_lag1) for f in feats]))
    avg_var = float(np.mean([profile.profiles[f].variance for f in feats]))

    # Within-cluster mean absolute correlation
    if len(feats) > 1:
        pairs = [
            abs(float(profile.corr_matrix.loc[a, b]))
            for i, a in enumerate(feats)
            for b in feats[i+1:]
        ]
        avg_within = float(np.mean(pairs)) if pairs else 0.0
    else:
        avg_within = 0.0

    # Classify by statistical signature
    if avg_ac > 0.35:
        atype = "TEMPORAL"
    elif avg_within > 0.75 and avg_var > 0.20:
        atype = "VOLUME"
    elif avg_within > 0.65:
        atype = "STRUCTURAL"
    elif avg_within > 0.50:
        atype = "DEMAND"
    elif len(feats) == 1 and avg_var > 0.25:
        atype = "EXTERNAL"
    else:
        atype = "NOISE"

    # Feature importance within cluster:
    # variance × (0.5 + mean corr to cluster peers)
    if len(feats) > 1:
        importance = {}
        for f in feats:
            peers = [x for x in feats if x != f]
            mean_peer_corr = float(np.mean([
                abs(float(profile.corr_matrix.loc[f, p])) for p in peers
            ]))
            importance[f] = profile.profiles[f].variance * (0.5 + mean_peer_corr)
        total = sum(importance.values()) + 1e-9
        importance = {f: v / total for f, v in importance.items()}
    else:
        importance = {feats[0]: 1.0}

    top_features = sorted(importance.items(), key=lambda x: -x[1])[:3]

    return FeatureCluster(
        cluster_id=cid,
        features=feats,
        agent_type=atype,
        color=AGENT_TYPES[atype]["color"],
        role=AGENT_TYPES[atype]["role"],
        avg_autocorr=avg_ac,
        avg_variance=avg_var,
        avg_within_corr=avg_within,
        feature_importance=importance,
        top_features=top_features,
        is_active=atype != "NOISE",
    )


def _overlapping_clusters(df, profile, max_active_agents, y=None):
    """
    Overlapping feature strategy: each agent gets 60-80% of features,
    with deliberate overlap so agents are individually strong while still
    maintaining diversity for meaningful disagreement.

    Strategy:
      - Agent 1 (anchor): ALL features — strongest individual model
      - Agent 2: top features by target correlation + random extras
      - Agent 3-N: random 60-80% subsets, seeded differently

    This gives the meta-learner diverse but strong base predictions to combine,
    unlike strict "cluster" (each agent sees ~1-2 features, too weak) or
    "all_features" (all agents identical, no diversity to exploit).
    """
    import random as _random

    cols = list(df.columns)
    n = len(cols)

    # Agent 1: anchor with all features
    anchor_cl = _characterise_cluster(1, cols, profile, df)
    anchor_cl.is_active = True
    anchor_cl.cluster_id = 1
    clusters = [anchor_cl]

    # Rank features by target correlation (if y available)
    feat_importance = {}
    if y is not None:
        for c in cols:
            try:
                corr_val = abs(float(df[c].corr(y)))
                feat_importance[c] = corr_val if not np.isnan(corr_val) else 0.0
            except Exception:
                feat_importance[c] = 0.0
    else:
        feat_importance = {c: 1.0 for c in cols}

    sorted_feats = sorted(cols, key=lambda c: -feat_importance.get(c, 0))

    n_non_anchor = max(1, max_active_agents - 1)
    _rng = _random.Random(42)

    for i in range(n_non_anchor):
        # Each agent gets 60-80% of features
        frac = 0.60 + (i / max(1, n_non_anchor - 1)) * 0.20 if n_non_anchor > 1 else 0.70
        k = max(2, int(n * frac))

        if i == 0 and y is not None:
            # Agent 2: top features by correlation — the "smart" specialist
            feats = sorted_feats[:k]
        else:
            # Agents 3+: random subsets, but always include the top 2 features
            # (ensures every agent sees the most predictive signals)
            must_have = sorted_feats[:min(2, n)]
            remaining = [f for f in cols if f not in must_have]
            n_extra = k - len(must_have)
            extras = _rng.sample(remaining, min(n_extra, len(remaining)))
            feats = must_have + extras

        cl = _characterise_cluster(i + 2, feats, profile, df)
        cl.is_active = True
        cl.cluster_id = i + 2
        clusters.append(cl)

    print(f"  [FeatureAssignment] Overlapping strategy: {len(clusters)} agents, "
          f"{n} features, each sees {int(n*0.6)}-{n} features", flush=True)

    feature_to_cluster = {}
    for cl in clusters:
        for feat in cl.features:
            feature_to_cluster[feat] = cl.cluster_id

    return ClusterResult(
        clusters=clusters,
        n_active=len(clusters),
        n_dormant=0,
        feature_to_cluster=feature_to_cluster,
    )


def _all_features_clusters(df, profile, max_active_agents):
    """
    All-features mode: each agent gets the complete feature set.
    Diversity emerges from different training trajectories, hyperparameter
    evolution, and batch sampling — not from feature partitioning.
    Creates max_active_agents identical-feature clusters (one per agent).
    """
    cols = list(df.columns)
    clusters = []
    for i in range(max_active_agents):
        cl = _characterise_cluster(i + 1, cols, profile, df)
        cl.is_active = True
        # Distinguish agents by index so evolution tracks them separately
        cl.cluster_id = i + 1
        clusters.append(cl)
    return ClusterResult(
        clusters=clusters,
        n_active=max_active_agents,
        n_dormant=0,
        feature_to_cluster={c: 1 for c in cols},
    )


def _llm_feature_clusters(df, profile, max_active_agents, y=None, llm_client=None, target_info=None):
    """
    Adaptive mode: Agent 1 gets ALL features (anchor, immutable).
    Agents 2..N get LLM-directed overlapping subsets.
    Falls back to random overlapping subsets if LLM unavailable or n_features ≤ 20.
    """
    import json as _json
    import random as _random

    cols = list(df.columns)
    n = len(cols)

    # Agent 1: anchor — always gets all features
    anchor_cl = _characterise_cluster(1, cols, profile, df)
    anchor_cl.is_active  = True
    anchor_cl.cluster_id = 1
    clusters = [anchor_cl]

    n_non_anchor = max(1, max_active_agents - 1)

    # Fall back to random overlapping subsets for small feature sets or no LLM
    if n <= 20 or llm_client is None:
        _rng = _random.Random(42)
        for i in range(n_non_anchor):
            k = max(2, int(n * _rng.uniform(0.60, 0.80)))
            feats = _rng.sample(cols, min(k, n))
            cl = _characterise_cluster(i + 2, feats, profile, df)
            cl.is_active  = True
            cl.cluster_id = i + 2
            clusters.append(cl)
        if n <= 20:
            print(f"  [FeatureAssignment] Small feature set (n={n} ≤ 20), using random overlapping subsets",
                  flush=True)
        else:
            print(f"  [FeatureAssignment] No LLM client — using random overlapping subsets for agents 2-{max_active_agents}",
                  flush=True)
    else:
        # LLM-directed assignment
        target_info = target_info or {}
        target_name  = target_info.get("name", "target")
        problem_type = target_info.get("problem", "CROSS_SECTIONAL")

        # Top correlations with target
        corr_pairs = []
        if y is not None:
            for c in cols:
                try:
                    corr_val = float(df[c].corr(y))
                    if not np.isnan(corr_val):
                        corr_pairs.append((c, corr_val))
                except Exception:
                    pass
            corr_pairs.sort(key=lambda x: -abs(x[1]))

        top_corr_str = ", ".join(f"{c}:{v:+.3f}" for c, v in corr_pairs[:10]) if corr_pairs else "unavailable"

        prompt = (
            f"Features: {cols} (n={n})\n"
            f"Target: {target_name} ({problem_type})\n"
            f"Correlations with target (top 10): {top_corr_str}\n"
            f"n_agents: {n_non_anchor}  (Agent 1 always gets ALL features)\n\n"
            f"Assign features to {n_non_anchor} agents to maximize learning speed.\n"
            f"Each agent should get a meaningfully different view. Overlap is fine.\n"
            f"Goal: agents should collectively cover all important interactions.\n"
            f"Reply with JSON: {{\"agent_2\": [\"f1\",\"f2\",...], \"agent_3\": [...], ...}}"
        )

        try:
            resp = llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0.3,
            )
            content = resp.choices[0].message.content.strip()
            import re as _re
            match = _re.search(r'\{.*\}', content, _re.DOTALL)
            assignment = _json.loads(match.group()) if match else {}

            _rng = _random.Random(42)
            for i in range(n_non_anchor):
                agent_key = f"agent_{i + 2}"
                feats = [f for f in assignment.get(agent_key, []) if f in cols]
                # Pad with random features if fewer than 2
                if len(feats) < 2:
                    feats = _rng.sample(cols, max(2, n // 2))
                cl = _characterise_cluster(i + 2, feats, profile, df)
                cl.is_active  = True
                cl.cluster_id = i + 2
                clusters.append(cl)
                print(f"  [FeatureAssignment] LLM assigned {agent_key}: {feats}", flush=True)

        except Exception as e:
            # LLM failed — fall back to random overlapping
            print(f"  [FeatureAssignment] LLM call failed ({e}), using random overlapping subsets",
                  flush=True)
            _rng = _random.Random(42)
            for i in range(n_non_anchor):
                k = max(2, int(n * _rng.uniform(0.60, 0.80)))
                feats = _rng.sample(cols, min(k, n))
                cl = _characterise_cluster(i + 2, feats, profile, df)
                cl.is_active  = True
                cl.cluster_id = i + 2
                clusters.append(cl)

    feature_to_cluster = {feat: cl.cluster_id for cl in clusters for feat in cl.features}
    return ClusterResult(
        clusters=clusters,
        n_active=len(clusters),
        n_dormant=0,
        feature_to_cluster=feature_to_cluster,
    )


def _single_cluster(cols, profile, max_active):
    cl = _characterise_cluster(1, cols, profile, None)
    cl.is_active = True
    return ClusterResult(
        clusters=[cl],
        n_active=1,
        n_dormant=0,
        feature_to_cluster={c: 1 for c in cols},
    )
