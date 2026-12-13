"""Tests for backend/normalize.py."""

import pytest

from backend.normalize import (
    DEFAULT_RELATION,
    clean_name,
    name_key,
    normalize_entity_type,
    normalize_relation,
    normalize_valid_at,
)


def test_name_key_and_clean_name():
    assert name_key("  James  WATT! ") == "james watt"
    assert name_key("J. Watt") == name_key("j watt")
    assert name_key(None) == ""
    assert clean_name("  James \n Watt ") == "James Watt"


@pytest.mark.parametrize("raw, expected", [
    ("Person", "person"), ("PEOPLE", "person"), ("company", "organization"),
    ("Organisation", "organization"), ("City", "place"), ("places", "place"),
    ("invention", "technology"), ("book", "work"), ("idea", "concept"),
    ("", "concept"), (None, "concept"), ("spaceship", "other"),
])
def test_entity_types(raw, expected):
    assert normalize_entity_type(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("lives_in", "lives_in"), ("Lives In", "lives_in"), ("LIVES-IN", "lives_in"),
    ("resides in", "lives_in"), ("moved to", "lives_in"),
    ("works at", "current_employer"), ("Employed By", "current_employer"),
    ("worked for", "worked_at"), ("spouse of", "married_to"), ("has role", "job_title"),
    ("is a", "is_a"),  # deliberately not mapped to job_title
    ("caused", "causes"), ("Related", DEFAULT_RELATION), ("", DEFAULT_RELATION), (None, DEFAULT_RELATION),
    ("invented", "invented"),
])
def test_relations(raw, expected):
    assert normalize_relation(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("2024", "2024-01-01T00:00:00+00:00"),
    ("2024-03", "2024-03-01T00:00:00+00:00"),
    ("2024-03-15", "2024-03-15T00:00:00+00:00"),
    ("2024-03-15T10:00:00Z", "2024-03-15T00:00:00+00:00"),
    ("2023-02-30", None), ("2024-13", None), ("March 2024", None), ("", None), (None, None),
])
def test_valid_at(raw, expected):
    assert normalize_valid_at(raw) == expected
