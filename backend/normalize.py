"""
Engram — normalisation of LLM extraction output.

The extraction LLM writes names, entity types, relation types and dates in
free form ("Lives In", "LIVES_IN", "resides in"; "March 2024"). These pure
functions turn them into the canonical forms the rest of the pipeline
relies on: name keys for matching, a small set of entity types, snake_case
relation types (with synonyms folded onto the relations conflict detection
knows about) and ISO timestamps.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

_NON_WORD = re.compile(r"[^\w\s]")


def name_key(name: object) -> str:
    """Comparison key for an entity name: lower case, no punctuation, single spaces."""
    return " ".join(_NON_WORD.sub(" ", str(name or "").lower()).split())


def clean_name(name: object) -> str:
    """Display form of an extracted name: trimmed, inner whitespace collapsed."""
    return " ".join(str(name or "").split())


# ---------------------------------------------------------------------------
# Entity types
# ---------------------------------------------------------------------------

ENTITY_TYPES = (
    "person", "organization", "place", "event", "concept",
    "technology", "product", "work", "other",
)
DEFAULT_ENTITY_TYPE = "concept"

_TYPE_SYNONYMS = {
    "people": "person", "human": "person", "individual": "person", "character": "person",
    "org": "organization", "organisation": "organization", "company": "organization",
    "institution": "organization", "group": "organization", "team": "organization",
    "agency": "organization", "business": "organization", "government": "organization",
    "location": "place", "city": "place", "country": "place", "region": "place",
    "state": "place", "building": "place", "address": "place", "geo": "place",
    "idea": "concept", "topic": "concept", "theory": "concept", "field": "concept",
    "process": "concept", "phenomenon": "concept", "skill": "concept",
    "invention": "technology", "tool": "technology", "software": "technology",
    "method": "technology", "device": "product", "item": "product", "object": "product",
    "brand": "product", "book": "work", "document": "work", "paper": "work",
    "film": "work", "song": "work", "artwork": "work", "law": "work",
    "occurrence": "event", "incident": "event", "meeting": "event", "war": "event",
}


def normalize_entity_type(raw: object) -> str:
    """Map a free-form type onto ENTITY_TYPES; unknown types become "other"."""
    key = name_key(raw).replace(" ", "_")
    if not key:
        return DEFAULT_ENTITY_TYPE
    if key in ENTITY_TYPES:
        return key
    if key in _TYPE_SYNONYMS:
        return _TYPE_SYNONYMS[key]
    if key.endswith("s") and key[:-1] in ENTITY_TYPES:  # "people" handled above; "places" here
        return key[:-1]
    return "other"


# ---------------------------------------------------------------------------
# Relation types
# ---------------------------------------------------------------------------

DEFAULT_RELATION = "related_to"

#: Synonyms folded onto canonical relations. The exclusive relations that
#: conflict detection handles (lives_in, current_employer, job_title,
#: marital_status, married_to) must be reachable from their common phrasings.
_RELATION_SYNONYMS = {
    # where someone lives now
    "resides_in": "lives_in", "living_in": "lives_in", "lives_at": "lives_in",
    "resident_of": "lives_in", "lives": "lives_in", "moved_to": "lives_in",
    "relocated_to": "lives_in", "based_in": "lives_in", "home_is": "lives_in",
    # who employs someone now
    "works_at": "current_employer", "works_for": "current_employer",
    "employed_by": "current_employer", "employed_at": "current_employer",
    "employee_of": "current_employer",
    "works_with_company": "current_employer", "is_employed_by": "current_employer",
    # role
    "has_title": "job_title", "role": "job_title",
    "has_role": "job_title", "position": "job_title", "works_as": "job_title",
    # partner
    "spouse_of": "married_to", "is_married_to": "married_to", "wife_of": "married_to",
    "husband_of": "married_to", "spouse": "married_to",
    # past employment stays cumulative
    "worked_for": "worked_at", "previously_worked_at": "worked_at", "former_employee_of": "worked_at",
    # common generic forms
    "related": DEFAULT_RELATION, "relates_to": DEFAULT_RELATION, "relates": DEFAULT_RELATION,
    "associated_with": DEFAULT_RELATION, "linked_to": DEFAULT_RELATION, "connected_to": DEFAULT_RELATION,
    "cause": "causes", "caused": "causes", "led_to": "led_to", "leads_to": "led_to",
}

_SNAKE = re.compile(r"[^a-z0-9]+")


def normalize_relation(raw: object) -> str:
    """snake_case the relation and fold known synonyms onto canonical names."""
    snake = _SNAKE.sub("_", str(raw or "").lower()).strip("_")
    if not snake:
        return DEFAULT_RELATION
    return _RELATION_SYNONYMS.get(snake, snake)


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------

_DATE = re.compile(r"^\s*(\d{4})(?:-(\d{1,2})(?:-(\d{1,2}))?)?")


def normalize_valid_at(raw: object) -> str | None:
    """
    Turn "2024", "2024-03" or "2024-03-15" (optionally with a time) into an
    ISO-8601 UTC timestamp at the start of that period; anything else → None.
    """
    if raw is None:
        return None
    match = _DATE.match(str(raw))
    if not match:
        return None
    year, month, day = int(match.group(1)), int(match.group(2) or 1), int(match.group(3) or 1)
    if not (1 <= month <= 12 and 1 <= day <= 31 and 1 <= year <= 9999):
        return None
    try:
        from datetime import datetime, timezone

        return datetime(year, month, day, tzinfo=timezone.utc).isoformat()
    except ValueError:  # e.g. 2023-02-30
        return None
