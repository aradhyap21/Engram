"""
Engram — Dijkstra shortest-path and Ebbinghaus decay engine.

Pure-Python implementation using only heapq, math, and datetime
from the standard library. No third-party graph libraries used.
"""

import heapq
import json
import math
import re
from datetime import datetime, timezone


def apply_decay(edges: list[dict], nodes: list[dict]) -> list[dict]:
    """
    Apply Ebbinghaus exponential decay to each edge weight.

    For each edge computes:
        decayed_weight = weight * exp(-days_elapsed / S)

    where days_elapsed is derived from edge["created_at"] (ISO-8601) relative
    to the current UTC time, and S is the source node's strength value
    (clamped to a minimum of 0.001 to prevent division by zero).

    Args:
        edges: List of edge dicts with keys: id, from_id, to_id, weight,
               created_at, relationship.
        nodes: List of node dicts with keys: id, strength (and others).

    Returns:
        A new list of edge dicts (input is not mutated). Each dict in the
        returned list is a copy of the original edge dict with an additional
        'decayed_weight' key set to the computed decayed weight.

    Satisfies Requirements: 5.1, 5.2, 5.3, 5.4, 5.5
    """
    # Build a lookup from node id → clamped strength (min 0.001)
    node_strength = {n["id"]: max(n["strength"], 0.001) for n in nodes}

    result = []
    now = datetime.now(timezone.utc)

    for edge in edges:
        # Parse the ISO-8601 timestamp; treat naive timestamps as UTC
        created = datetime.fromisoformat(edge["created_at"])
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)

        days_elapsed = (now - created).total_seconds() / 86400.0

        # Fall back to strength=1.0 if the source node is not in the list
        S = node_strength.get(edge["from_id"], 1.0)

        decayed = edge["weight"] * math.exp(-days_elapsed / S)

        # Append a shallow copy of the edge dict with the extra field
        result.append({**edge, "decayed_weight": decayed})

    return result


def build_adjacency(nodes: list[dict], edges: list[dict]) -> dict:
    """
    Build adjacency list keyed by node UUID.

    Caller must invoke apply_decay before this function so that every edge
    in ``edges`` already has a ``decayed_weight`` field.

    Args:
        nodes: List of node dicts with at least the key ``id`` (UUID string).
        edges: List of edge dicts with keys: id, from_id, to_id,
               decayed_weight.  These are the *already-decayed* edges
               returned by apply_decay.

    Returns:
        A dict mapping each node UUID to a list of 3-tuples::

            {node_id: [(neighbour_id, decayed_weight, edge_id), ...]}

        Every node in ``nodes`` is guaranteed to have an entry, even if it
        has no outgoing edges (its value will be an empty list).

    Satisfies Requirements: 4.1, 2.3
    """
    # Seed every node with an empty neighbour list so isolated nodes are
    # always present in the result.
    adjacency: dict = {node["id"]: [] for node in nodes}

    for edge in edges:
        from_id = edge["from_id"]
        to_id = edge["to_id"]
        decayed_weight = edge["decayed_weight"]
        edge_id = edge["id"]

        # Add the forward direction. If from_id is somehow absent from the
        # nodes list, insert it defensively so the graph stays self-consistent.
        if from_id not in adjacency:
            adjacency[from_id] = []

        adjacency[from_id].append((to_id, decayed_weight, edge_id))

    return adjacency


def dijkstra(adjacency: dict, source_ids: list[str]) -> dict:
    """
    Run multi-source Dijkstra from all source_ids simultaneously.

    Initialises every source node with cost 0.0 and explores the graph
    using a min-heap.  Only ``heapq`` (already imported at module level)
    is used — no third-party graph libraries.

    Args:
        adjacency: Adjacency list as returned by ``build_adjacency``.
                   Format: {node_id: [(neighbour_id, cost, edge_id), ...]}
        source_ids: List of node UUIDs to treat as simultaneous sources.
                    All sources start with total_cost = 0.0.

    Returns:
        A dict mapping every *reachable* node UUID to a 2-tuple::

            {node_id: (total_cost, path_list)}

        where ``path_list`` is the ordered list of node UUIDs from the
        nearest source to ``node_id`` (inclusive on both ends).

        Unreachable nodes are silently omitted from the result.

    Satisfies Requirements: 4.1, 4.2, 4.3, 4.4, 4.5
    """
    dist: dict = {}
    prev: dict = {}
    heap: list = []

    for src in source_ids:
        dist[src] = 0.0
        prev[src] = None
        heapq.heappush(heap, (0.0, src))

    visited: set = set()

    while heap:
        cost, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)

        for (v, edge_cost, edge_id) in adjacency.get(u, []):
            new_cost = cost + edge_cost
            if v not in dist or new_cost < dist[v]:
                dist[v] = new_cost
                prev[v] = (u, edge_id)
                heapq.heappush(heap, (new_cost, v))

    # Reconstruct paths by walking prev pointers back to the source
    paths: dict = {}
    for node_id, total_cost in dist.items():
        path = []
        cur = node_id
        while cur is not None:
            path.append(cur)
            cur = prev[cur][0] if prev.get(cur) else None
        paths[node_id] = (total_cost, list(reversed(path)))

    return paths


# ---------------------------------------------------------------------------
# Retrieval: costs, matching and top_paths
# ---------------------------------------------------------------------------

#: Added to every hop so that, between equally strong chains, shorter wins.
HOP_PENALTY = 0.05
#: Extra cost for walking an edge against its direction ("what caused X?").
BACKWARD_PENALTY = 0.25
#: Floor for weights before taking the log, so fully-faded edges stay finite.
MIN_WEIGHT = 1e-6


def edge_cost(decayed_weight: float) -> float:
    """
    Dijkstra cost of traversing an edge with *decayed_weight*.

    ``-ln(w)`` makes a path's total cost ``-ln(product of its weights)``, so
    the cheapest path is the one whose links are most strongly remembered:
    a fresh edge (w = 1) costs only the hop penalty, a faded one costs more.
    Weights above 1 are treated as 1.
    """
    w = min(max(float(decayed_weight), MIN_WEIGHT), 1.0)
    return -math.log(w) + HOP_PENALTY


def _is_active(edge: dict, now: datetime) -> bool:
    """True unless the edge has an ``invalid_at`` at or before *now*."""
    raw = edge.get("invalid_at")
    if not raw:
        return True
    try:
        invalid_at = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return False  # unparseable invalidation: treat as invalid, never as live
    if invalid_at.tzinfo is None:
        invalid_at = invalid_at.replace(tzinfo=timezone.utc)
    return invalid_at > now


def active_edges(edges: list[dict]) -> list[dict]:
    """Edges that have not been invalidated by conflict detection."""
    now = datetime.now(timezone.utc)
    return [e for e in edges if _is_active(e, now)]


# ---------------------------------------------------------------------------
# Superseded facts
#
# Some relations hold one value at a time: a person lives in one place, has
# one employer. When two such facts about the same entity are both still
# active (conflict detection may not have caught them, or the older one was
# stored as a past-tense relation such as lived_in), the one that became true
# later is current and the other is history. History stays retrievable but is
# ranked lower. Cumulative facts ("discovered", "led_to") are never affected:
# an 1898 discovery is still true and keeps its score.
# ---------------------------------------------------------------------------

#: Relation → family. Relations in one family compete for "current value".
SINGLE_VALUE_FAMILIES: dict[str, str] = {
    "lives_in": "residence", "lived_in": "residence",
    "current_employer": "employer", "works_at": "employer", "worked_at": "employer",
    "job_title": "job_title", "had_job_title": "job_title",
    "married_to": "spouse", "was_married_to": "spouse",
    "marital_status": "marital_status",
}
#: Relations that say the fact has ended.
PAST_FORMS = frozenset({"lived_in", "worked_at", "had_job_title", "was_married_to"})
#: Weight multiplier for a superseded fact: about +0.69 path cost.
SUPERSEDED_FACTOR = 0.5


def _parse_time(raw: object) -> datetime | None:
    if not raw:
        return None
    try:
        ts = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def _replaces(newer: dict, older: dict) -> bool:
    """True if *newer* is the current value and *older* is history."""
    t_new, t_old = _parse_time(newer.get("valid_at")), _parse_time(older.get("valid_at"))
    if t_new and t_old:
        return t_new > t_old
    # Without two dates, only the tense can tell: a present fact replaces a past one.
    return newer.get("relationship") not in PAST_FORMS and older.get("relationship") in PAST_FORMS


def mark_superseded(edges: list[dict]) -> list[dict]:
    """
    Copy *edges*, adding ``superseded`` (bool) to each, and multiply the
    ``decayed_weight`` of superseded edges by SUPERSEDED_FACTOR.

    An edge is superseded when another edge from the same source node in the
    same single-value family (see SINGLE_VALUE_FAMILIES) replaces it: it has a
    later ``valid_at``, or, when the two cannot be compared by date, it is a
    present-tense relation and this one is past tense.
    """
    by_family: dict[tuple, list[dict]] = {}
    for e in edges:
        family = SINGLE_VALUE_FAMILIES.get(e.get("relationship") or "")
        if family:
            by_family.setdefault((e["from_id"], family), []).append(e)

    superseded_ids = {
        e["id"]
        for group in by_family.values() if len(group) > 1
        for e in group
        if any(other is not e and _replaces(other, e) for other in group)
    }

    out = []
    for e in edges:
        if e["id"] in superseded_ids:
            out.append({**e, "superseded": True,
                        "decayed_weight": e["decayed_weight"] * SUPERSEDED_FACTOR})
        else:
            out.append({**e, "superseded": False})
    return out


# ---------------------------------------------------------------------------
# Question ↔ relation matching
#
# Retrieval starts from the entities in the question, so every fact about
# "Sarah Chen" is reachable; the question's wording says which of them it is
# about. "Where does Sarah Chen live?" is about lives_in, not job_title. Words
# are reduced to rough stems and grouped into concepts so that "live",
# "lives", "living", "home" and "resides" all match lives_in / lived_in.
# Deterministic and free: no model call per query.
# ---------------------------------------------------------------------------

#: Words too common to mean anything on either side.
_STOPWORDS = frozenset(
    "a an the of in on at to for from by with and or is are was were be been being "
    "do does did has have had what who whom whose which where when why how that this "
    "these those it its there their they he she his her him them i me my you your "
    "now currently current today still ever about into as".split()
)

#: Words that mean the same thing for retrieval, stemmed once at import. A
#: question word and a relation word match if their stems are equal or share
#: one of these concepts.
_CONCEPT_WORDS: dict[str, str] = {
    "residence": "live lives living lived home reside resides resident based move moved "
                 "relocate relocated address hometown stay",
    "employment": "work works working worked employ employer employed employee job company "
                  "hire hired firm",
    "role": "title role position job occupation profession career",
    "marriage": "married marry spouse husband wife partner wed wedding",
    "causation": "cause causes caused led lead leads result results why because effect "
                 "consequence impact",
    "discovery": "discover discovered found find invent invented create created develop developed",
}

#: Path cost subtracted, for ranking only, when a path's relations match the
#: question: 1.0 is a factor of e, enough to lift a superseded (½-weight)
#: relevant fact above a fully remembered unrelated one.
RELEVANCE_BONUS = 1.0

_WORD = re.compile(r"[a-z]+")


def _stem(word: str) -> str:
    """Rough suffix-stripping stem: lives/lived/living/live → liv."""
    # Repeat until stable so discovered → discover → discov and discover → discov agree.
    for _ in range(3):
        for suffix in ("ations", "ation", "ingly", "ing", "edly", "ied", "ies", "ed", "es", "er", "s", "e", "y"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)]
                break
        else:
            break
    return word


def _stems(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(str(text or "").lower()) if w not in _STOPWORDS}


_CONCEPTS: dict[str, frozenset[str]] = {
    name: frozenset(_stem(w) for w in words.split()) for name, words in _CONCEPT_WORDS.items()
}


def _concepts(stems: set[str]) -> set[str]:
    return {name for name, members in _CONCEPTS.items() if stems & members}


def question_profile(question: str, entity_names: list[str] | None = None) -> tuple[set[str], set[str]]:
    """
    Stems and concepts of *question*, minus the words of the entity names in
    it ("Sarah Chen" says who, not what): ``(stems, concepts)``.
    """
    stems = _stems(question)
    for name in entity_names or []:
        if isinstance(name, dict):  # extraction may return {"name": ..., "type": ...}
            name = name.get("name", "")
        stems -= _stems(name)
    return stems, _concepts(stems)


def relation_matches(relationship: str, profile: tuple[set[str], set[str]]) -> bool:
    """True if *relationship* (snake_case) is what the question profile asks about."""
    q_stems, q_concepts = profile
    if not q_stems:
        return False
    r_stems = _stems(str(relationship or "").replace("_", " "))
    return bool(r_stems & q_stems) or bool(_concepts(r_stems) & q_concepts)


def build_retrieval_adjacency(nodes: list[dict], edges: list[dict]) -> dict:
    """
    Adjacency list for retrieval, traversable in both directions.

    Expects decayed edges (from ``apply_decay``). Each entry is
    ``(neighbour_id, cost, (edge_id, direction))`` where direction is
    ``"forward"`` or ``"backward"``; backward hops carry BACKWARD_PENALTY.
    """
    adjacency: dict = {node["id"]: [] for node in nodes}
    for edge in edges:
        a, b = edge["from_id"], edge["to_id"]
        cost = edge_cost(edge["decayed_weight"])
        adjacency.setdefault(a, []).append((b, cost, (edge["id"], "forward")))
        adjacency.setdefault(b, []).append((a, cost + BACKWARD_PENALTY, (edge["id"], "backward")))
    return adjacency


_NON_WORD = re.compile(r"[^\w\s]")


def _normalise(text: str) -> str:
    return " ".join(_NON_WORD.sub(" ", str(text).lower()).split())


def _names(node: dict) -> list[str]:
    """A node's name plus its aliases (stored as a list or a JSON string)."""
    aliases = node.get("aliases") or []
    if isinstance(aliases, str):
        try:
            aliases = json.loads(aliases)
        except json.JSONDecodeError:
            aliases = []
    return [node.get("content") or "", *[a for a in aliases if isinstance(a, str)]]


def _names_match(query: str, name: str) -> bool:
    """
    Exact match, or whole-word containment either way when the shorter
    side has at least 3 characters ("watt" matches "James Watt";
    "ai" does not match "Britain").
    """
    if not query or not name:
        return False
    if query == name:
        return True
    short, long_ = sorted((query, name), key=len)
    return len(short) >= 3 and re.search(rf"\b{re.escape(short)}\b", long_) is not None


def match_source_nodes(nodes: list[dict], query_entities: list[str]) -> list[str]:
    """
    Return the ids of nodes whose name or any alias matches a query entity
    (case- and punctuation-insensitive, on whole words).
    """
    queries = [q for q in (_normalise(e) for e in query_entities) if q]
    if not queries:
        return []
    return [
        n["id"]
        for n in nodes
        if any(_names_match(q, _normalise(name)) for name in _names(n) for q in queries)
    ]


# Backwards-compatible name used by older callers.
_match_source_nodes = match_source_nodes


def _persist_source_strengths(
    source_ids: list[str],
    node_lookup: dict[str, dict],
    memory_module: object,
) -> None:
    """
    Recall strengthens memory: add 0.1 to strength and 1 to access_count for
    every source node. Failures are swallowed so retrieval still returns.
    """
    for node_id in source_ids:
        node = node_lookup.get(node_id)
        if node is None:
            continue
        try:
            memory_module.update_node_strength(
                node_id, node.get("strength", 1.0) + 0.1, node.get("access_count", 0) + 1
            )
        except Exception:
            pass


def _build_path_dict(
    path_list: list[str],
    total_cost: float,
    node_lookup: dict[str, dict],
    edge_lookup: dict[tuple, dict],
) -> dict | None:
    """
    Turn a Dijkstra node path into the API's path dict, or ``None`` if a node
    or edge cannot be resolved. For each hop the forward edge is preferred;
    otherwise the reverse edge is used and marked ``"direction": "backward"``.
    Decayed weights are NOT written back: decay is always computed from the
    stored weight and ``created_at``, so it never compounds.
    """
    path_nodes: list[dict] = []
    for nid in path_list:
        n = node_lookup.get(nid)
        if n is None:
            return None
        path_nodes.append({"id": n["id"], "content": n["content"], "entity_type": n.get("entity_type")})

    path_edges: list[dict] = []
    for a, b in zip(path_list, path_list[1:]):
        edge, direction = edge_lookup.get((a, b)), "forward"
        if edge is None:
            edge, direction = edge_lookup.get((b, a)), "backward"
        if edge is None:
            return None
        path_edges.append({
            "id": edge["id"],
            "from_id": edge["from_id"],
            "to_id": edge["to_id"],
            "relationship": edge.get("relationship"),
            "decayed_weight": edge["decayed_weight"],
            "direction": direction,
            # Dates let /memory/synthesize tell current facts from history.
            "valid_at": edge.get("valid_at"),
            "invalid_at": edge.get("invalid_at"),
            "superseded": edge.get("superseded", False),
        })

    return {
        "path": path_nodes,
        "edges": path_edges,
        "total_cost": total_cost,
        "score": math.exp(-total_cost),
    }


def top_paths(
    nodes: list[dict],
    edges: list[dict],
    query_entities: list[str],
    k: int = 5,
    source_ids: list[str] | None = None,
    memory_module: object | None = None,
    question: str = "",
) -> list[dict]:
    """
    Orchestration facade: filter → decay → build → Dijkstra → rank.

    1. Drop edges invalidated by conflict detection.
    2. Apply Ebbinghaus decay to the remaining edges, then down-weight facts
       that a later fact of the same single-value kind has replaced
       (``mark_superseded``: lived_in Boston 2021 vs lives_in Seattle 2024).
    3. Build a bidirectional adjacency with ``-ln(weight)`` costs.
    4. Start from *source_ids*, or from nodes whose name/alias matches
       *query_entities* when no ids are given.
    5. Strengthen the source nodes (recall reinforces memory).
    6. Return the *k* best multi-hop paths. Paths with a relation that matches
       *question* (``relation_matches``) are marked ``relevant`` and ranked as if
       RELEVANCE_BONUS cheaper; ``score`` = e^-cost (0–1) is memory strength only.

    Returns ``[]`` when there is no graph, no match, or no multi-hop path.
    """
    if memory_module is None:
        from . import memory as memory_module  # noqa: PLC0415  (avoid import cycle)

    if not nodes or not edges:
        return []

    live = active_edges(edges)
    if not live:
        return []

    if source_ids is None:
        source_ids = match_source_nodes(nodes, query_entities)
    node_lookup: dict[str, dict] = {n["id"]: n for n in nodes}
    source_ids = [sid for sid in dict.fromkeys(source_ids) if sid in node_lookup]
    if not source_ids:
        return []

    decayed = mark_superseded(apply_decay(live, nodes))
    adjacency = build_retrieval_adjacency(nodes, decayed)
    _persist_source_strengths(source_ids, node_lookup, memory_module)
    result = dijkstra(adjacency, source_ids)

    # Keep the strongest edge per ordered pair when there are parallel edges.
    edge_lookup: dict[tuple, dict] = {}
    for e in decayed:
        key = (e["from_id"], e["to_id"])
        if key not in edge_lookup or e["decayed_weight"] > edge_lookup[key]["decayed_weight"]:
            edge_lookup[key] = e

    paths: list[dict] = []
    for total_cost, path_list in result.values():
        if len(path_list) <= 1:
            continue
        path_dict = _build_path_dict(path_list, total_cost, node_lookup, edge_lookup)
        if path_dict is not None:
            paths.append(path_dict)

    # Rank: paths whose relations are what the question asks about come first
    # (cost - RELEVANCE_BONUS); ``score`` stays the path's memory strength.
    profile = question_profile(question, query_entities)
    for p in paths:
        p["relevant"] = any(relation_matches(e["relationship"], profile) for e in p["edges"])
    paths.sort(key=lambda p: p["total_cost"] - (RELEVANCE_BONUS if p["relevant"] else 0.0))
    return paths[:k]
