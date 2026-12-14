"""
Ingestion pipeline (main._ingest_text): entity types, name matching,
relation normalisation, valid_at, and graceful handling of LLM failures.

memory, ai, resolve_entity and detect_conflicts are replaced on the main
module, so these tests never call an external service.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import backend.main as main
from backend import memory as real_memory


def _resolution(decision="CREATE_NEW", **kw):
    return SimpleNamespace(
        decision=decision,
        merge_target_id=kw.get("merge_target_id"),
        related_subentity_of=kw.get("related_subentity_of"),
        canonical_name=kw.get("canonical_name", "name"),
        aliases_to_add=kw.get("aliases_to_add", []),
        reasoning="because",
        provenance=SimpleNamespace(source_mention="ctx", model_used="m", decided_at="2026-01-01T00:00:00+00:00"),
    )


@pytest.fixture
def env(monkeypatch):
    mem = MagicMock()
    mem._parse_aliases.side_effect = real_memory._parse_aliases
    mem.get_similar_candidates.return_value = []
    mem.get_active_edges.return_value = []
    created = {}

    def insert_resolved_node(content, entity_type, **kw):
        node = {"id": f"id-{content}", "content": content, "entity_type": entity_type, **kw}
        created[content] = node
        return node

    mem.insert_resolved_node.side_effect = insert_resolved_node
    mem.upsert_node.side_effect = lambda name, etype: {"id": f"id-{name}", "content": name, "entity_type": etype}

    ai = MagicMock()
    ai.extract_embedding.return_value = [0.1, 0.2]
    resolve = MagicMock(return_value=_resolution())
    detect = MagicMock()

    monkeypatch.setattr(main, "memory", mem)
    monkeypatch.setattr(main, "ai", ai)
    monkeypatch.setattr(main, "resolve_entity", resolve)
    monkeypatch.setattr(main, "detect_conflicts", detect)
    return SimpleNamespace(mem=mem, ai=ai, resolve=resolve, detect=detect, created=created)


def _extraction(entities, relationships=(), types=None):
    return {"entities": list(entities), "entity_types": types or {}, "relationships": list(relationships)}


def _edges(mem):
    return [(c.args[0], c.args[1], c.args[2], c.kwargs) for c in mem.insert_edge.call_args_list]


# ---------------------------------------------------------------------------
# Entities
# ---------------------------------------------------------------------------


def test_entity_types_reach_resolution_and_storage(env):
    env.ai.extract_entities.return_value = _extraction(
        ["Ada Lovelace", "London"], types={"Ada Lovelace": "person", "London": "place"})
    main._ingest_text("Ada Lovelace lived in London.")
    assert env.created["Ada Lovelace"]["entity_type"] == "person"
    assert env.created["London"]["entity_type"] == "place"
    assert env.resolve.call_args_list[0].kwargs["mention_type"] == "person"


def test_exact_name_or_alias_match_reuses_node_without_llm(env):
    existing = {"id": "w", "content": "James Watt", "aliases": '["J. Watt"]'}
    env.mem.get_similar_candidates.return_value = [existing]
    env.ai.extract_entities.return_value = _extraction(["j. watt"])
    result = main._ingest_text("j. watt")
    env.resolve.assert_not_called()
    env.mem.insert_resolved_node.assert_not_called()
    assert result["node_ids"] == ["w"]


def test_resolution_failure_stores_entity_for_review(env):
    env.resolve.side_effect = RuntimeError("model did not return a tool call")
    env.ai.extract_entities.return_value = _extraction(
        ["A", "B"], [{"from": "A", "to": "B", "type": "causes", "valid_at": None}])
    result = main._ingest_text("A causes B")
    assert env.created["A"]["pending_review"] is True
    assert "resolution failed" in env.created["A"]["reasoning"]
    assert result["edges_stored"] == 1  # nothing lost


def test_merge_into_known_node_records_the_name_as_alias(env):
    env.mem.get_similar_candidates.return_value = [{"id": "w", "content": "James Watt"}]
    env.resolve.return_value = _resolution("MERGE", merge_target_id="w", aliases_to_add=["Watt"])
    env.ai.extract_entities.return_value = _extraction(["The engineer Watt"])
    result = main._ingest_text("...")
    env.mem.update_node_aliases.assert_called_once()
    assert env.mem.update_node_aliases.call_args.args == ("w", ["The engineer Watt", "Watt"])
    assert env.mem.update_node_aliases.call_args.kwargs["reason"].startswith("entity resolution: MERGE")
    assert result["node_ids"] == ["w"]


def test_merge_into_unknown_node_is_flagged_not_lost(env):
    env.resolve.return_value = _resolution("MERGE", merge_target_id="ghost")
    env.mem.get_node.return_value = None
    env.ai.extract_entities.return_value = _extraction(["Mystery"])
    result = main._ingest_text("...")
    assert env.created["Mystery"]["pending_review"] is True
    assert result["nodes_stored"] == 1


def test_embedding_failure_falls_back_to_plain_upsert_with_type(env):
    env.ai.extract_embedding.side_effect = RuntimeError("down")
    env.ai.extract_entities.return_value = _extraction(["Acme"], types={"Acme": "company"})
    main._ingest_text("Acme")
    env.mem.upsert_node.assert_called_once_with("Acme", "organization")


# ---------------------------------------------------------------------------
# Relationships
# ---------------------------------------------------------------------------


def test_endpoints_match_regardless_of_case_and_missing_ones_are_added(env):
    env.ai.extract_entities.return_value = _extraction(
        ["Sarah Chen"], [{"from": "sarah chen", "to": "Seattle", "type": "visited", "valid_at": None}])
    result = main._ingest_text("...")
    assert set(env.created) == {"Sarah Chen", "Seattle"}
    assert _edges(env.mem)[0][:3] == ("id-Sarah Chen", "id-Seattle", "visited")
    assert result["relationships_skipped"] == 0


def test_relation_types_are_normalised_and_valid_at_is_stored(env):
    env.ai.extract_entities.return_value = _extraction(
        ["Sarah", "Seattle"], [{"from": "Sarah", "to": "Seattle", "type": "Resides In", "valid_at": "2024-03"}])
    main._ingest_text("Sarah has lived in Seattle since March 2024.")
    _, _, rel, kwargs = _edges(env.mem)[0]
    assert rel == "lives_in"
    assert kwargs["valid_at"] == "2024-03-01T00:00:00+00:00"
    assert kwargs["fact_text"].startswith("Sarah")


def test_exclusive_relation_runs_conflict_detection_and_invalidates(env):
    env.mem.get_active_edges.return_value = [{"id": "old", "fact_text": "Sarah lives in Boston"}]
    env.detect.return_value = SimpleNamespace(conflicts=[SimpleNamespace(
        action="INVALIDATE_EXISTING", existing_edge_id="old", invalid_at="2024-03-01T00:00:00+00:00",
        reasoning="moved")])
    env.ai.extract_entities.return_value = _extraction(
        ["Sarah", "Seattle"], [{"from": "Sarah", "to": "Seattle", "type": "lives in", "valid_at": "2024-03"}])
    result = main._ingest_text("...")
    env.mem.get_active_edges.assert_called_once_with("id-Sarah", "lives_in")
    assert env.detect.call_args.kwargs["extracted_valid_at"] == "2024-03-01T00:00:00+00:00"
    env.mem.update_edge_invalid_at.assert_called_once()
    assert env.mem.update_edge_invalid_at.call_args.args == ("old", "2024-03-01T00:00:00+00:00")
    assert env.mem.update_edge_invalid_at.call_args.kwargs["reason"] == "moved"
    assert result["edges_stored"] == 1


def test_conflict_detection_failure_still_stores_the_edge(env):
    env.mem.get_active_edges.return_value = [{"id": "old"}]
    env.detect.side_effect = RuntimeError("record_conflicts failed")
    env.ai.extract_entities.return_value = _extraction(
        ["Sarah", "Acme"], [{"from": "Sarah", "to": "Acme", "type": "works at", "valid_at": None}])
    result = main._ingest_text("...")
    assert result["edges_stored"] == 1
    assert _edges(env.mem)[0][2] == "current_employer"


def test_relationship_whose_ends_resolve_to_one_node_is_counted_as_skipped(env):
    env.mem.get_similar_candidates.return_value = [{"id": "w", "content": "James Watt", "aliases": ["Watt"]}]
    env.ai.extract_entities.return_value = _extraction(
        ["James Watt", "Watt"], [{"from": "James Watt", "to": "Watt", "type": "same_as", "valid_at": None}])
    result = main._ingest_text("...")
    env.mem.insert_edge.assert_not_called()
    assert result == {"nodes_stored": 1, "edges_stored": 0, "relationships_skipped": 1, "node_ids": ["w"]}


# ---------------------------------------------------------------------------
# SQLite: duplicate names return the existing node
# ---------------------------------------------------------------------------


def test_local_insert_of_existing_name_returns_existing_node(tmp_path, monkeypatch):
    from backend import db

    monkeypatch.setenv("ENGRAM_SQLITE_PATH", str(tmp_path / "t.db"))
    db.reset_sqlite_cache()
    first = real_memory.insert_resolved_node("London", "place")
    again = real_memory.insert_resolved_node("London", "place")
    assert again["id"] == first["id"]
