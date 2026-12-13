"""
Engram — NVIDIA NIM AI client.

Wraps the OpenAI-compatible NVIDIA NIM SDK to provide entity extraction
and LLM insight synthesis as pure, stateless functions.
"""

import os
import json
import re
from openai import OpenAI
from dotenv import load_dotenv

from . import normalize
from .models import CHAT_EXTRA_BODY, CHAT_MODEL, EMBEDDING_MODEL

# Load .env at module level so NVIDIA_API_KEY is available
load_dotenv()

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
if not NVIDIA_API_KEY:
    raise RuntimeError(
        "NVIDIA_API_KEY is not set. "
        "Add it to your .env file or export it as an environment variable."
    )

# Module-level OpenAI-compatible client pointed at NVIDIA NIM
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY,
)

# ---------------------------------------------------------------------------
# Entity extraction
# ---------------------------------------------------------------------------

_EXTRACTION_PROMPT = """\
Extract the entities and the relationships between them from the text below.

Return JSON only, with no explanation or markdown, in exactly this shape:
{{"entities": [{{"name": "Ada Lovelace", "type": "person"}}],
  "relationships": [{{"from": "Ada Lovelace", "to": "Analytical Engine", "type": "wrote_about", "valid_at": "1843"}}]}}

Rules:
- "type" of an entity is one of: person, organization, place, event, concept, technology, product, work, other.
  Cities, countries, regions and addresses are always "place"; companies and institutions are "organization".
- Use each entity's full, most specific name, written the same way everywhere it appears.
- Every "from" and "to" must be the name of an entity in "entities".
- Relationship "type" is a short snake_case verb phrase in the present tense for facts that are
  true now (lives_in, works_at, causes, invented) and past tense for facts that ended (lived_in, worked_at).
  A move, new job or other change is true now unless the text says it ended or was replaced:
  "moved to Seattle in March 2024" is lives_in with valid_at "2024-03", not lived_in.
  A job title or role is its own relationship: "works as a data engineer" is job_title to "data engineer".
- "valid_at" is when the relationship became true, as YYYY, YYYY-MM or YYYY-MM-DD, only if the text
  says so; otherwise null. Dates are never entities.

Text: {text}"""


def _call_llm(prompt: str, temperature: float = 0.1, max_tokens: int = 1024) -> str:
    """
    Send *prompt* to the NVIDIA NIM LLM and return the raw response string.

    Args:
        prompt:      The full prompt string to send.
        temperature: Sampling temperature (default 0.1 for deterministic output).
        max_tokens:  Maximum tokens in the response.

    Returns:
        The raw text content from the first completion choice.
    """
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=CHAT_EXTRA_BODY,
    )
    return response.choices[0].message.content or ""


def _parse_llm_json(content: str) -> dict:
    """
    Parse a JSON dict from *content*, with a regex fallback for wrapped JSON.

    Tries a direct ``json.loads`` first; if that fails, searches for the
    first ``{...}`` block using a regex and retries.

    Args:
        content: Raw string from the LLM that should contain a JSON object.

    Returns:
        Parsed dict.

    Raises:
        ValueError: If neither parse strategy succeeds.
    """
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    match = re.search(r'\{.*\}', content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    raise ValueError("LLM returned non-JSON response")


def _validate_extraction(result: dict) -> None:
    """
    Assert that *result* contains the required ``entities`` and
    ``relationships`` list keys.

    Args:
        result: Parsed dict from the LLM response.

    Raises:
        ValueError: If a required key is absent or has the wrong type.
    """
    if "entities" not in result or not isinstance(result["entities"], list):
        raise ValueError('LLM response is missing required key "entities" (list)')
    if "relationships" not in result or not isinstance(result["relationships"], list):
        raise ValueError('LLM response is missing required key "relationships" (list)')


def _normalize_extraction(result: dict) -> dict:
    """
    Turn the LLM's output into the pipeline's canonical form.

    Accepts entities as plain strings or ``{"name", "type"}`` objects. Names
    are trimmed and de-duplicated case-insensitively; types, relation types
    and dates are normalised (see backend/normalize.py). Relationship
    endpoints that are missing from the entity list are added to it, and
    malformed relationships are dropped.

    Returns:
        ``{"entities": [name, ...], "entity_types": {name: type},
        "relationships": [{"from", "to", "type", "valid_at"}, ...]}``
    """
    names: list[str] = []
    types: dict[str, str] = {}
    by_key: dict[str, str] = {}

    def add(raw_name: object, raw_type: object = None) -> str | None:
        name = normalize.clean_name(raw_name)
        key = normalize.name_key(name)
        if not key:
            return None
        if key not in by_key:
            by_key[key] = name
            names.append(name)
            types[name] = normalize.normalize_entity_type(raw_type)
        elif raw_type and types[by_key[key]] == normalize.DEFAULT_ENTITY_TYPE:
            types[by_key[key]] = normalize.normalize_entity_type(raw_type)
        return by_key[key]

    for item in result["entities"]:
        if isinstance(item, dict):
            add(item.get("name"), item.get("type"))
        else:
            add(item)

    relationships: list[dict] = []
    for rel in result["relationships"]:
        if not isinstance(rel, dict):
            continue
        source, target = add(rel.get("from")), add(rel.get("to"))
        if not source or not target or source == target:
            continue
        relationships.append({
            "from": source,
            "to": target,
            "type": normalize.normalize_relation(rel.get("type")),
            "valid_at": normalize.normalize_valid_at(rel.get("valid_at")),
        })

    return {"entities": names, "entity_types": types, "relationships": relationships}


def extract_entities(text: str) -> dict:
    """
    Call the NVIDIA NIM API to extract entities and relationships from *text*.

    Args:
        text: Non-empty input text to analyse.

    Returns:
        A dict with keys:
            "entities"      – list of entity name strings (de-duplicated)
            "entity_types"  – {name: type}, type from normalize.ENTITY_TYPES
            "relationships" – list of dicts with "from", "to", "type"
                              (snake_case, synonyms folded) and "valid_at"
                              (ISO timestamp or None)

    Raises:
        ValueError: If the LLM response cannot be parsed as valid JSON or
                    the expected keys are absent.
    """
    prompt = _EXTRACTION_PROMPT.format(text=text)
    content = _call_llm(prompt, temperature=0.1, max_tokens=2048)
    result = _parse_llm_json(content)
    _validate_extraction(result)
    return _normalize_extraction(result)


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def extract_embedding(text: str) -> list[float]:
    """
    Generate an embedding for the given text using NVIDIA NIM's embedding model.
    """
    response = client.embeddings.create(
        input=[text],
        model=EMBEDDING_MODEL,
        encoding_format="float",
        extra_body={"input_type": "query"}
    )
    return response.data[0].embedding


# ---------------------------------------------------------------------------
# Insight synthesis
# ---------------------------------------------------------------------------

_SYNTHESIS_PROMPT = """\
You are a knowledge synthesis assistant. Based on the memory paths below, \
provide a concise insight that connects non-obvious relationships and answers \
the query. Speak directly and do not repeat the raw path data.
Each edge's "valid_at" is when that fact became true. An edge with "superseded": true \
has been replaced by a later fact of the same kind (a newer home or employer): treat it \
as history, not as the current state.

Query: {query}

Memory paths:
{paths}

Insight:"""


def synthesize_insight(paths: list, query: str) -> str:
    """
    Generate a synthesised insight from the provided causal memory paths.

    Args:
        paths: List of path dicts returned by graph.top_paths().
        query: The original user query string.

    Returns:
        A plain-text insight string.
    """
    if paths:
        serialised = json.dumps(paths, indent=2)
    else:
        serialised = "(no memory paths were found for this query)"

    prompt = _SYNTHESIS_PROMPT.format(query=query, paths=serialised)
    return _call_llm(prompt, temperature=0.7, max_tokens=512).strip()
