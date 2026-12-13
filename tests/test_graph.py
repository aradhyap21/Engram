"""
Unit tests for memorymesh/graph.py

Tests cover:
  - apply_decay
  - build_adjacency
  - dijkstra
  - top_paths
"""

import math
import sys
import types
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# top_paths imports backend.memory when no memory_module is given. The
# autouse fixture _no_real_memory (below) swaps in this mock for each test
# only, so other test files still get the real module.
# ---------------------------------------------------------------------------

def _make_memory_mock():
    """Return a module-like mock that satisfies graph.top_paths' usage."""
    m = MagicMock(spec=types.ModuleType)
    m.update_node_strength = MagicMock(return_value=None)
    m.update_edge_weight = MagicMock(return_value=None)
    return m


# ---------------------------------------------------------------------------
# Helpers shared across tests
# ---------------------------------------------------------------------------

def _iso(days_ago: float = 0.0) -> str:
    """Return an ISO-8601 UTC timestamp *days_ago* days in the past."""
    ts = datetime.now(timezone.utc) - timedelta(days=days_ago)
    return ts.isoformat()


def _node(
    id_: str,
    strength: float = 1.0,
    content: str = "",
    entity_type: str = "concept",
    access_count: int = 0,
) -> dict:
    return {
        "id": id_,
        "content": content or id_,
        "entity_type": entity_type,
        "strength": strength,
        "access_count": access_count,
        "created_at": _iso(0),
    }


def _edge(
    id_: str,
    from_id: str,
    to_id: str,
    weight: float = 1.0,
    days_ago: float = 0.0,
    relationship: str = "relates",
) -> dict:
    return {
        "id": id_,
        "from_id": from_id,
        "to_id": to_id,
        "weight": weight,
        "created_at": _iso(days_ago),
        "relationship": relationship,
    }


@pytest.fixture(autouse=True)
def _no_real_memory(monkeypatch):
    """top_paths imports backend.memory when no memory_module is passed: never touch a real store."""
    import backend

    mock = _make_memory_mock()
    monkeypatch.setitem(sys.modules, "backend.memory", mock)
    monkeypatch.setattr(backend, "memory", mock, raising=False)
    return mock


# ===========================================================================
# Import graph functions AFTER sys.modules patching
# ===========================================================================

from backend.graph import (  # noqa: E402
    apply_decay,
    build_adjacency,
    dijkstra,
    SUPERSEDED_FACTOR,
    edge_cost,
    mark_superseded,
    match_source_nodes,
    question_profile,
    relation_matches,
    top_paths,
)


# ===========================================================================
# apply_decay
# ===========================================================================

class TestApplyDecay:
    def test_decay_at_t0_equals_original_weight(self):
        """Req 5.2: t=0 -> decayed_weight == original_weight."""
        node = _node("n1", strength=1.0)
        edge = _edge("e1", "n1", "n2", weight=2.5, days_ago=0.0)
        result = apply_decay([edge], [node])
        assert len(result) == 1
        assert pytest.approx(result[0]["decayed_weight"], rel=1e-6) == 2.5

    def test_decay_at_half_life(self):
        """Req 5.3: t = S*ln(2) -> decayed_weight ~ original_weight / 2."""
        S = 3.0
        t = S * math.log(2)
        node = _node("n1", strength=S)
        edge = _edge("e1", "n1", "n2", weight=4.0, days_ago=t)
        result = apply_decay([edge], [node])
        assert pytest.approx(result[0]["decayed_weight"], rel=1e-5) == 2.0

    def test_decay_strictly_less_for_positive_t(self):
        """Req 5.4: decayed_weight < original_weight for t > 0."""
        node = _node("n1", strength=1.0)
        edge = _edge("e1", "n1", "n2", weight=1.0, days_ago=1.0)
        result = apply_decay([edge], [node])
        assert result[0]["decayed_weight"] < 1.0

    def test_strength_clamped_to_minimum(self):
        """Req 5.5: strength=0 clamped to 0.001; no division-by-zero."""
        node = _node("n1", strength=0.0)
        edge = _edge("e1", "n1", "n2", weight=2.0, days_ago=0.0)
        result = apply_decay([edge], [node])
        dw = result[0]["decayed_weight"]
        assert math.isfinite(dw)
        assert dw > 0.0

    def test_missing_source_node_uses_default_strength(self):
        """Edge whose from_id has no matching node falls back to strength=1.0."""
        edge = _edge("e1", "unknown", "n2", weight=1.0, days_ago=0.0)
        result = apply_decay([edge], [])
        assert len(result) == 1
        assert pytest.approx(result[0]["decayed_weight"], rel=1e-6) == 1.0

    def test_input_not_mutated(self):
        """apply_decay must not mutate the original edge dicts."""
        node = _node("n1", strength=1.0)
        original_edge = _edge("e1", "n1", "n2", weight=1.5, days_ago=0.5)
        original_keys = set(original_edge.keys())
        apply_decay([original_edge], [node])
        assert set(original_edge.keys()) == original_keys
        assert "decayed_weight" not in original_edge

    def test_naive_timestamp_treated_as_utc(self):
        """Timestamps without tzinfo must not raise and decay normally."""
        node = _node("n1", strength=1.0)
        naive_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        edge = {**_edge("e1", "n1", "n2", weight=1.0), "created_at": naive_ts}
        result = apply_decay([edge], [node])
        assert result[0]["decayed_weight"] > 0.0


# ===========================================================================
# build_adjacency
# ===========================================================================

class TestBuildAdjacency:
    def test_every_node_present_even_if_no_edges(self):
        """Isolated nodes must appear in the adjacency dict with empty lists."""
        nodes = [_node("a"), _node("b")]
        adj = build_adjacency(nodes, [])
        assert "a" in adj and "b" in adj
        assert adj["a"] == [] and adj["b"] == []

    def test_forward_edge_added(self):
        nodes = [_node("a"), _node("b")]
        node = _node("a", strength=1.0)
        edge = _edge("e1", "a", "b", weight=1.0, days_ago=0.0)
        decayed = apply_decay([edge], [node])
        adj = build_adjacency(nodes, decayed)
        assert len(adj["a"]) == 1
        neighbour, cost, eid = adj["a"][0]
        assert neighbour == "b"
        assert eid == "e1"
        assert cost > 0.0

    def test_no_reverse_edge_by_default(self):
        """Graph is directed; no reverse edge should be added."""
        nodes = [_node("a"), _node("b")]
        node_a = _node("a")
        edge = apply_decay([_edge("e1", "a", "b")], [node_a])
        adj = build_adjacency(nodes, edge)
        assert adj["b"] == []


# ===========================================================================
# dijkstra
# ===========================================================================

class TestDijkstra:
    def _simple_graph(self):
        """a --(0.5)--> b --(0.3)--> c"""
        nodes = [_node("a"), _node("b"), _node("c")]
        edges_raw = [
            _edge("e1", "a", "b", weight=1.0, days_ago=0.0),
            _edge("e2", "b", "c", weight=1.0, days_ago=0.0),
        ]
        decayed = [
            {**edges_raw[0], "decayed_weight": 0.5},
            {**edges_raw[1], "decayed_weight": 0.3},
        ]
        adj = build_adjacency(nodes, decayed)
        return adj

    def test_single_source_shortest_path(self):
        """Req 4.2: Dijkstra finds minimum cost path in connected graph."""
        adj = self._simple_graph()
        result = dijkstra(adj, ["a"])
        assert "c" in result
        cost, path = result["c"]
        assert pytest.approx(cost, rel=1e-9) == 0.8
        assert path == ["a", "b", "c"]

    def test_source_node_cost_is_zero(self):
        adj = self._simple_graph()
        result = dijkstra(adj, ["a"])
        cost, path = result["a"]
        assert cost == 0.0
        assert path == ["a"]

    def test_unreachable_node_absent(self):
        """Req 4.3: unreachable nodes are silently omitted."""
        nodes = [_node("a"), _node("b"), _node("orphan")]
        decayed = [{"id": "e1", "from_id": "a", "to_id": "b", "decayed_weight": 1.0}]
        adj = build_adjacency(nodes, decayed)
        result = dijkstra(adj, ["a"])
        assert "orphan" not in result

    def test_multi_source_picks_minimum(self):
        """Req 4.4: multi-source Dijkstra picks minimum cost."""
        nodes = [_node("s1"), _node("s2"), _node("c")]
        decayed = [
            {"id": "e1", "from_id": "s1", "to_id": "c", "decayed_weight": 10.0},
            {"id": "e2", "from_id": "s2", "to_id": "c", "decayed_weight": 1.0},
        ]
        adj = build_adjacency(nodes, decayed)
        result = dijkstra(adj, ["s1", "s2"])
        cost, path = result["c"]
        assert pytest.approx(cost, rel=1e-9) == 1.0
        assert path[-1] == "c"

    def test_always_terminates_on_positive_weights(self):
        """Req 4.5: algorithm terminates on positive weights."""
        import random
        rng = random.Random(42)
        node_ids = [str(i) for i in range(20)]
        nodes = [_node(nid) for nid in node_ids]
        decayed = [
            {
                "id": f"e{i}",
                "from_id": node_ids[i],
                "to_id": node_ids[(i + 1) % 20],
                "decayed_weight": rng.uniform(0.01, 5.0),
            }
            for i in range(20)
        ]
        adj = build_adjacency(nodes, decayed)
        result = dijkstra(adj, [node_ids[0]])
        assert isinstance(result, dict)


# ===========================================================================
# top_paths
# ===========================================================================

class TestTopPaths:
    """
    Tests for the top_paths orchestration function.

    The autouse _no_real_memory fixture gives every test a fresh no-op
    memory mock; the side-effect tests pass their own via memory_module.
    """

    def _make_graph(self):
        """
        3-node linear graph:
          gravity --(causes)--> orbital_mechanics --(enables)--> space_exploration
        """
        nodes = [
            _node("n1", strength=1.0, content="gravity", entity_type="concept"),
            _node("n2", strength=1.0, content="orbital mechanics", entity_type="concept"),
            _node("n3", strength=1.0, content="space exploration", entity_type="concept"),
        ]
        edges = [
            _edge("e1", "n1", "n2", weight=1.0, days_ago=0.0, relationship="causes"),
            _edge("e2", "n2", "n3", weight=1.0, days_ago=0.0, relationship="enables"),
        ]
        return nodes, edges

    # ------------------------------------------------------------------
    # tests that do NOT inspect mock calls -- module-level mock is fine
    # ------------------------------------------------------------------

    def test_returns_paths_for_matching_entity(self):
        nodes, edges = self._make_graph()
        result = top_paths(nodes, edges, ["gravity"])
        assert isinstance(result, list)
        assert len(result) >= 1
        for p in result:
            assert "path" in p
            assert "edges" in p
            assert "total_cost" in p

    def test_sorted_ascending_by_total_cost(self):
        nodes, edges = self._make_graph()
        result = top_paths(nodes, edges, ["gravity"])
        costs = [p["total_cost"] for p in result]
        assert costs == sorted(costs)

    def test_returns_empty_list_when_no_entity_matches(self):
        nodes, edges = self._make_graph()
        result = top_paths(nodes, edges, ["does not exist"])
        assert result == []

    def test_returns_empty_list_when_nodes_empty(self):
        _, edges = self._make_graph()
        result = top_paths([], edges, ["gravity"])
        assert result == []

    def test_returns_empty_list_when_edges_empty(self):
        nodes, _ = self._make_graph()
        result = top_paths(nodes, [], ["gravity"])
        assert result == []

    def test_case_insensitive_entity_matching(self):
        nodes, edges = self._make_graph()
        result_lower = top_paths(nodes, edges, ["gravity"])
        result_upper = top_paths(nodes, edges, ["GRAVITY"])
        result_mixed = top_paths(nodes, edges, ["Gravity"])
        assert len(result_lower) == len(result_upper) == len(result_mixed)

    def test_respects_k_limit(self):
        """Returns at most k paths."""
        nodes, edges = self._make_graph()
        result = top_paths(nodes, edges, ["gravity"], k=1)
        assert len(result) <= 1

    def test_path_node_keys(self):
        """Each node in a path must have id, content, entity_type."""
        nodes, edges = self._make_graph()
        result = top_paths(nodes, edges, ["gravity"])
        for path_dict in result:
            for node in path_dict["path"]:
                assert "id" in node
                assert "content" in node
                assert "entity_type" in node

    def test_path_edge_keys(self):
        """Each edge in a path must have relationship and decayed_weight."""
        nodes, edges = self._make_graph()
        result = top_paths(nodes, edges, ["gravity"])
        for path_dict in result:
            for edge in path_dict["edges"]:
                assert "relationship" in edge
                assert "decayed_weight" in edge
                assert edge["decayed_weight"] > 0.0

    def test_excludes_single_node_paths(self):
        """Source-only paths (len=1) must not appear in results."""
        nodes, edges = self._make_graph()
        result = top_paths(nodes, edges, ["gravity"])
        for path_dict in result:
            assert len(path_dict["path"]) > 1

    def test_returns_empty_list_when_query_entities_empty(self):
        nodes, edges = self._make_graph()
        result = top_paths(nodes, edges, [])
        assert result == []

    # ------------------------------------------------------------------
    # tests that inspect mock call_args_list -- fresh mock per test
    # ------------------------------------------------------------------

    def test_strength_increment_called_for_source_nodes(self):
        """Recall strengthens the matched source nodes."""
        nodes, edges = self._make_graph()
        mock_mem = MagicMock()
        top_paths(nodes, edges, ["gravity"], memory_module=mock_mem)

        mock_mem.update_node_strength.assert_called_once()
        node_id, new_strength, new_access_count = mock_mem.update_node_strength.call_args.args
        assert node_id == "n1"
        assert new_strength == pytest.approx(1.1)
        assert new_access_count == 1

    def test_decayed_weights_are_not_written_back(self):
        """Decay is computed from weight + created_at each time, so it must never be persisted."""
        nodes, edges = self._make_graph()
        mock_mem = MagicMock()
        top_paths(nodes, edges, ["gravity"], memory_module=mock_mem)
        mock_mem.update_edge_weight.assert_not_called()


# ===========================================================================
# Retrieval ranking, validity, direction and matching
# ===========================================================================


def _run(nodes, edges, query, **kw):
    return top_paths(nodes, edges, query, memory_module=MagicMock(), **kw)


def _ends(paths):
    return [p["path"][-1]["content"] for p in paths]


class TestRetrievalRanking:
    def test_fresh_link_outranks_faded_link(self):
        nodes = [_node("s", content="source"), _node("f", content="fresh"), _node("o", content="old")]
        edges = [
            _edge("e1", "s", "o", days_ago=5),   # faded: weight ≈ e^-5
            _edge("e2", "s", "f", days_ago=0),   # fresh: weight ≈ 1
        ]
        assert _ends(_run(nodes, edges, ["source"]))[0] == "fresh"

    def test_strong_two_hop_chain_beats_faded_direct_link(self):
        nodes = [_node(i, content=i) for i in ("a", "b", "c")]
        edges = [
            _edge("ab", "a", "b", days_ago=0),
            _edge("bc", "b", "c", days_ago=0),
            _edge("ac", "a", "c", days_ago=10),  # direct but almost forgotten
        ]
        paths = _run(nodes, edges, ["a"])
        to_c = next(p for p in paths if p["path"][-1]["id"] == "c")
        assert [n["id"] for n in to_c["path"]] == ["a", "b", "c"]

    def test_shorter_path_wins_between_equally_strong_links(self):
        nodes = [_node(i, content=i) for i in ("a", "b", "c")]
        edges = [_edge("ab", "a", "b"), _edge("bc", "b", "c")]
        paths = _run(nodes, edges, ["a"])
        assert [len(p["path"]) for p in paths] == [2, 3]

    def test_score_is_between_zero_and_one_and_matches_cost(self):
        nodes = [_node(i, content=i) for i in ("a", "b")]
        paths = _run(nodes, [_edge("ab", "a", "b", days_ago=1)], ["a"])
        p = paths[0]
        assert 0 < p["score"] <= 1
        assert p["score"] == pytest.approx(math.exp(-p["total_cost"]))

    def test_edge_cost_is_monotonic_and_finite(self):
        assert edge_cost(1.0) < edge_cost(0.5) < edge_cost(0.01) < edge_cost(0.0) < float("inf")
        assert edge_cost(5.0) == edge_cost(1.0)

    def test_invalidated_edges_are_skipped(self):
        nodes = [_node(i, content=i) for i in ("person", "boston", "seattle")]
        old = _edge("e1", "person", "boston")
        old["invalid_at"] = _iso(1)
        edges = [old, _edge("e2", "person", "seattle")]
        assert _ends(_run(nodes, edges, ["person"])) == ["seattle"]

    def test_future_invalidation_is_still_active(self):
        nodes = [_node(i, content=i) for i in ("a", "b")]
        e = _edge("ab", "a", "b")
        e["invalid_at"] = (datetime.now(timezone.utc) + timedelta(days=3)).isoformat()
        assert _ends(_run(nodes, [e], ["a"])) == ["b"]

    def test_only_invalid_edges_returns_empty(self):
        nodes = [_node(i, content=i) for i in ("a", "b")]
        e = _edge("ab", "a", "b")
        e["invalid_at"] = _iso(0)
        assert _run(nodes, [e], ["a"]) == []

    def test_backward_traversal_answers_what_caused(self):
        nodes = [_node("ir", content="industrial revolution"), _node("u", content="urbanization")]
        paths = _run(nodes, [_edge("e", "ir", "u", relationship="causes")], ["urbanization"])
        assert _ends(paths) == ["industrial revolution"]
        assert paths[0]["edges"][0]["direction"] == "backward"
        assert paths[0]["edges"][0]["relationship"] == "causes"

    def test_forward_preferred_over_backward_at_equal_strength(self):
        nodes = [_node(i, content=i) for i in ("x", "fwd", "back")]
        edges = [_edge("e1", "x", "fwd"), _edge("e2", "back", "x")]
        paths = _run(nodes, edges, ["x"])
        assert _ends(paths) == ["fwd", "back"]
        assert paths[0]["edges"][0]["direction"] == "forward"

    def test_explicit_source_ids_bypass_name_matching(self):
        nodes = [_node(i, content=i) for i in ("a", "b")]
        paths = _run(nodes, [_edge("ab", "a", "b")], ["nothing matches"], source_ids=["a"])
        assert _ends(paths) == ["b"]

    def test_unknown_source_ids_are_ignored(self):
        nodes = [_node(i, content=i) for i in ("a", "b")]
        assert _run(nodes, [_edge("ab", "a", "b")], [], source_ids=["missing"]) == []

    def test_path_edges_carry_ids_for_highlighting(self):
        nodes = [_node(i, content=i) for i in ("a", "b")]
        edge = _run(nodes, [_edge("ab", "a", "b")], ["a"])[0]["edges"][0]
        assert (edge["id"], edge["from_id"], edge["to_id"]) == ("ab", "a", "b")


class TestSourceMatching:
    def _nodes(self):
        return [
            {"id": "1", "content": "James Watt", "aliases": ["J. Watt"]},
            {"id": "2", "content": "Britain", "aliases": "[\"Great Britain\"]"},
            {"id": "3", "content": "Microsoft", "aliases": []},
            {"id": "4", "content": "AI", "aliases": None},
        ]

    def _match(self, *queries):
        return match_source_nodes(self._nodes(), list(queries))

    def test_exact_case_and_punctuation_insensitive(self):
        assert self._match("james watt!") == ["1"]

    def test_whole_word_containment_both_ways(self):
        assert self._match("watt") == ["1"]
        assert self._match("Microsoft Corp.") == ["3"]

    def test_matches_aliases_including_json_strings(self):
        assert self._match("J. Watt") == ["1"]
        assert self._match("great britain") == ["2"]

    def test_short_terms_need_an_exact_match(self):
        assert self._match("ai") == ["4"]
        assert self._match("britai") == []

    def test_no_partial_word_matches(self):
        assert self._match("soft") == []

    def test_empty_queries(self):
        assert self._match("", "  ") == []


# ===========================================================================
# Superseded single-value facts (valid_at-aware ranking)
# ===========================================================================


def _dated(id_, from_id, to_id, relationship, valid_at=None, days_ago=0.0):
    e = _edge(id_, from_id, to_id, days_ago=days_ago, relationship=relationship)
    e["valid_at"] = valid_at
    e["decayed_weight"] = 1.0
    return e


def _flags(edges):
    return {e["id"]: e["superseded"] for e in mark_superseded(edges)}


class TestSupersededFacts:
    def test_newer_home_outranks_older_one_even_if_stored_later(self):
        """Boston (2021) was stored after Seattle (2024): Seattle must still rank first."""
        nodes = [_node("s", content="Sarah Chen"), _node("sea", content="Seattle"), _node("bos", content="Boston")]
        edges = [
            {**_edge("e1", "s", "sea", days_ago=0.01, relationship="lives_in"), "valid_at": "2024-03-01T00:00:00+00:00"},
            {**_edge("e2", "s", "bos", days_ago=0.0, relationship="lived_in"), "valid_at": "2021-01-01T00:00:00+00:00"},
        ]
        paths = _run(nodes, edges, ["Sarah Chen"])
        assert _ends(paths) == ["Seattle", "Boston"]
        boston = paths[1]["edges"][0]
        assert boston["superseded"] is True and boston["valid_at"].startswith("2021")
        assert paths[0]["edges"][0]["superseded"] is False

    def test_superseded_weight_is_scaled(self):
        out = {e["id"]: e for e in mark_superseded([
            _dated("new", "s", "a", "lives_in", "2024-03-01"),
            _dated("old", "s", "b", "lives_in", "2021-01-01"),
        ])}
        assert out["old"]["decayed_weight"] == pytest.approx(SUPERSEDED_FACTOR)
        assert out["new"]["decayed_weight"] == pytest.approx(1.0)

    def test_dates_beat_tense(self):
        """A later past-tense fact replaces an earlier present-tense one."""
        assert _flags([
            _dated("a", "s", "x", "lives_in", "2015-01-01"),
            _dated("b", "s", "y", "lived_in", "2020-01-01"),
        ]) == {"a": True, "b": False}

    def test_tense_decides_when_dates_are_missing(self):
        assert _flags([
            _dated("now", "s", "x", "lives_in"),
            _dated("then", "s", "y", "lived_in", "2010-01-01"),
        ]) == {"now": False, "then": True}

    def test_employer_family_spans_current_and_past(self):
        assert _flags([
            _dated("cur", "s", "x", "current_employer", "2023-01-01"),
            _dated("old", "s", "y", "worked_at", "2018-01-01"),
        ]) == {"cur": False, "old": True}

    def test_cumulative_facts_are_never_superseded(self):
        """An 1898 discovery is still true: newer discoveries must not bury it."""
        assert _flags([
            _dated("a", "s", "x", "discovered", "1898-01-01"),
            _dated("b", "s", "y", "discovered", "1911-01-01"),
        ]) == {"a": False, "b": False}

    def test_different_people_do_not_compete(self):
        assert _flags([
            _dated("a", "p1", "x", "lives_in", "2024-01-01"),
            _dated("b", "p2", "y", "lives_in", "2010-01-01"),
        ]) == {"a": False, "b": False}

    def test_same_date_or_no_dates_supersede_nothing(self):
        assert _flags([
            _dated("a", "s", "x", "lives_in", "2024-01-01"),
            _dated("b", "s", "y", "lives_in", "2024-01-01"),
            _dated("c", "s", "z", "job_title"),
            _dated("d", "s", "w", "job_title"),
        ]) == {"a": False, "b": False, "c": False, "d": False}

    def test_input_is_not_mutated(self):
        edges = [_dated("a", "s", "x", "lives_in", "2024-01-01"), _dated("b", "s", "y", "lived_in", "2020-01-01")]
        mark_superseded(edges)
        assert "superseded" not in edges[1] and edges[1]["decayed_weight"] == 1.0


# ===========================================================================
# Question-aware ranking
# ===========================================================================


def _matches(question, relationship, entities=()):
    return relation_matches(relationship, question_profile(question, list(entities)))


class TestRelationMatching:
    @pytest.mark.parametrize("question", [
        "Where does Sarah Chen live?", "Where is Sarah Chen living now?",
        "What city does Sarah Chen reside in?", "Where is Sarah Chen's home?",
    ])
    def test_residence_questions_match_lives_in_and_lived_in(self, question):
        assert _matches(question, "lives_in", ["Sarah Chen"])
        assert _matches(question, "lived_in", ["Sarah Chen"])
        assert not _matches(question, "job_title", ["Sarah Chen"])
        assert not _matches(question, "current_employer", ["Sarah Chen"])

    def test_work_questions_match_employer_relations(self):
        for rel in ("current_employer", "worked_at", "works_at"):
            assert _matches("Where does Sarah Chen work?", rel, ["Sarah Chen"])
        assert not _matches("Where does Sarah Chen work?", "lives_in", ["Sarah Chen"])

    def test_inflections_match(self):
        assert _matches("What did Marie Curie discover?", "discovered", ["Marie Curie"])
        assert _matches("What led to cancer radiotherapy?", "led_to", ["cancer radiotherapy"])
        assert _matches("Who is Sarah Chen married to?", "married_to", ["Sarah Chen"])

    def test_entity_names_do_not_count(self):
        """A person called "Living Stone" must not make every lives_in edge relevant."""
        assert not _matches("Who is Living Stone?", "lives_in", ["Living Stone"])

    def test_questions_without_a_relation_match_nothing(self):
        for rel in ("lives_in", "job_title", "discovered", "related_to"):
            assert not _matches("Who is Sarah Chen?", rel, ["Sarah Chen"])
            assert not _matches("", rel)

    def test_entities_may_be_dicts(self):
        assert question_profile("Where does Sarah live?", [{"name": "Sarah", "type": "person"}])[0] == {"liv"}


class TestQuestionAwareRanking:
    def _sarah(self):
        nodes = [_node(i, content=c) for i, c in [
            ("s", "Sarah Chen"), ("sea", "Seattle"), ("bos", "Boston"),
            ("nw", "Northwind"), ("de", "data engineer")]]
        edges = [
            {**_edge("e1", "s", "sea", days_ago=0.02, relationship="lives_in"), "valid_at": "2024-03-01"},
            {**_edge("e2", "s", "nw", days_ago=0.0, relationship="current_employer")},
            {**_edge("e3", "s", "de", days_ago=0.0, relationship="job_title")},
            {**_edge("e4", "s", "bos", days_ago=0.0, relationship="lived_in"), "valid_at": "2021-01-01"},
        ]
        return nodes, edges

    def test_matching_relation_ranks_first_then_history(self):
        nodes, edges = self._sarah()
        paths = _run(nodes, edges, ["Sarah Chen"], question="Where does Sarah Chen live?")
        assert _ends(paths)[:2] == ["Seattle", "Boston"]
        assert [p["relevant"] for p in paths] == [True, True, False, False]

    def test_work_question_puts_employer_first(self):
        nodes, edges = self._sarah()
        paths = _run(nodes, edges, ["Sarah Chen"], question="Where does Sarah Chen work?")
        assert set(_ends(paths)[:2]) == {"Northwind", "data engineer"}
        assert _ends(paths)[-1] == "Boston"  # unrelated and superseded

    def test_score_is_still_memory_strength(self):
        nodes, edges = self._sarah()
        plain = {p["path"][-1]["content"]: p["score"] for p in _run(nodes, edges, ["Sarah Chen"])}
        asked = {p["path"][-1]["content"]: p["score"]
                 for p in _run(nodes, edges, ["Sarah Chen"], question="Where does Sarah Chen live?")}
        assert asked == pytest.approx(plain)

    def test_no_question_keeps_cost_order(self):
        nodes, edges = self._sarah()
        paths = _run(nodes, edges, ["Sarah Chen"])
        costs = [p["total_cost"] for p in paths]
        assert costs == sorted(costs) and not any(p["relevant"] for p in paths)

    def test_relevant_paths_survive_the_k_cut(self):
        nodes, edges = self._sarah()
        paths = _run(nodes, edges, ["Sarah Chen"], question="Where did Sarah Chen live before?", k=2)
        assert _ends(paths) == ["Seattle", "Boston"]
