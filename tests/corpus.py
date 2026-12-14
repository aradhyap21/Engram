"""
A sample company corpus whose knowledge graph is known exactly, and a
deterministic stand-in for the LLM, so the whole ingestion pipeline (upload →
job queue → text extraction → chunking → entity resolution → edges) can be
checked end to end without NVIDIA.

Facts are written as "Subject relation_name Object." sentences (or
"Subject | relation_name | Object" table rows) inside ordinary lower-case
prose. The stand-in extractor finds exactly those, the way a good LLM would.
What this does NOT test is the real model's extraction quality.

Files: a .txt, a .md, a .docx (paragraphs and a table), a small PDF and a
large PDF with one employee pair per page. "Northwind", "Sarah Chen" and
"Priya Nair" appear in several files, so concurrent uploads must resolve
them to one node each.

    python -m tests.corpus OUT_DIR [PAGES]   writes the files for manual testing
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from backend import normalize

FILLER = (
    "the quarterly review went well and everyone agreed on the next steps. "
    "budgets were discussed at length, with a focus on keeping costs predictable. "
    "several open questions remain about hiring, tooling and the office move. "
)

TXT_FACTS = [
    ("Sarah Chen", "works_at", "Northwind"),
    ("Priya Nair", "works_at", "Northwind"),
    ("Sarah Chen", "works_with", "Priya Nair"),
    ("Sarah Chen", "lives_in", "Seattle"),
    ("Northwind", "headquartered_in", "Seattle"),
]
MD_FACTS = [
    ("Project Atlas", "owned_by", "Northwind"),
    ("Priya Nair", "leads", "Project Atlas"),
    ("Project Atlas", "depends_on", "Postgres"),
    ("Project Beacon", "depends_on", "Project Atlas"),
]
DOCX_FACTS = [
    ("Globex", "customer_of", "Northwind"),
    ("Globex", "signed_contract_for", "Project Beacon"),
]
DOCX_TABLE = [
    ("Marcus Lee", "account_manager_for", "Globex"),
    ("Marcus Lee", "reports_to", "Sarah Chen"),
]
PDF_FACTS = [
    ("Initech", "partner_of", "Northwind"),
    ("Initech", "supplies", "Project Atlas"),
    ("Dana Ortiz", "works_at", "Initech"),
]


def big_pdf_facts(pages: int) -> list[list[tuple[str, str, str]]]:
    """Facts per page: two employees, their team and manager; managers work at Northwind."""
    out = []
    for p in range(pages):
        facts = []
        for k in range(2):
            e = f"Employee {2 * p + k + 1}"
            facts.append((e, "member_of", f"Team {(2 * p + k) % 7 + 1}"))
            facts.append((e, "reports_to", f"Manager {(2 * p + k) % 10 + 1}"))
        if p < 10:
            facts.append((f"Manager {p + 1}", "works_at", "Northwind"))
        if p < 7:
            facts.append((f"Team {p + 1}", "part_of", "Northwind"))
        out.append(facts)
    return out


def _sentences(facts) -> str:
    return " ".join(f"{a} {r} {b}." for a, r, b in facts)


# ----------------------------------------------------------------- the files


def make_txt() -> bytes:
    return f"{FILLER}\n\n{_sentences(TXT_FACTS)}\n\n{FILLER}".encode()


def make_md() -> bytes:
    return (f"# project notes\n\n{FILLER}\n\n## facts\n\n"
            + "\n".join(f"- {a} {r} {b}." for a, r, b in MD_FACTS) + f"\n\n{FILLER}\n").encode()


def make_docx() -> bytes:
    import docx

    d = docx.Document()
    d.add_heading("customer summary", 1)
    d.add_paragraph(FILLER)
    for a, r, b in DOCX_FACTS:
        d.add_paragraph(f"{a} {r} {b}.")
    table = d.add_table(rows=1, cols=3)
    for cell, text in zip(table.rows[0].cells, ("Person", "Relation", "Entity")):
        cell.text = text
    for a, r, b in DOCX_TABLE:
        for cell, text in zip(table.add_row().cells, (a, r, b)):
            cell.text = text
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _pdf(pages: list[list[str]]) -> bytes:
    import pymupdf as fitz

    doc = fitz.open()
    for lines in pages:
        page = doc.new_page()
        y = 60
        for line in lines:
            page.insert_text((50, y), line, fontsize=10)
            y += 14
    data = doc.tobytes()
    doc.close()
    return data


def make_pdf() -> bytes:
    filler = [FILLER[i:i + 90] for i in range(0, len(FILLER), 90)]
    return _pdf([filler + [f"{a} {r} {b}." for a, r, b in PDF_FACTS[:2]],
                 [f"{a} {r} {b}." for a, r, b in PDF_FACTS[2:]] + filler])


def make_big_pdf(pages: int) -> bytes:
    filler = [FILLER[i:i + 90] for i in range(0, len(FILLER), 90)] * 4  # ~1 KB of prose per page
    return _pdf([filler[:6] + [f"{a} {r} {b}." for a, r, b in facts] + filler[6:]
                 for facts in big_pdf_facts(pages)])


def files(big_pages: int = 120) -> dict[str, tuple[bytes, str, list]]:
    """filename -> (bytes, mime type, the facts it contains)."""
    return {
        "team.txt": (make_txt(), "text/plain", TXT_FACTS),
        "projects.md": (make_md(), "text/markdown", MD_FACTS),
        "customers.docx": (make_docx(),
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                           DOCX_FACTS + DOCX_TABLE),
        "partners.pdf": (make_pdf(), "application/pdf", PDF_FACTS),
        "staff-directory.pdf": (make_big_pdf(big_pages), "application/pdf",
                                [f for page in big_pdf_facts(big_pages) for f in page]),
    }


def expected_graph(facts) -> tuple[set[str], set[tuple[str, str, str]]]:
    """Name keys of every entity, and (from, relation, to) keys of every fact."""
    nodes, edges = set(), set()
    for a, r, b in facts:
        ka, kb = normalize.name_key(a), normalize.name_key(b)
        nodes |= {ka, kb}
        edges.add((ka, normalize.normalize_relation(r), kb))
    return nodes, edges


# ---------------------------------------------------- the stand-in for the LLM

_NAME = r"[A-Z][A-Za-z0-9]*(?: [A-Z0-9][A-Za-z0-9]*)*"
_FACT = re.compile(rf"({_NAME}) ([a-z]+(?:_[a-z]+)+|leads|supplies) ({_NAME})\.")
_ROW = re.compile(r"^(.+?) \| ([a-z]+(?:_[a-z]+)+) \| (.+)$", re.M)


def extract_entities(text: str) -> dict:
    flat = re.sub(r"\s+", " ", text)
    facts = [m.groups() for m in _FACT.finditer(flat)] + [tuple(s.strip() for s in m.groups())
                                                           for m in _ROW.finditer(text)]
    if not facts:  # a question: just the names in it
        names = list(dict.fromkeys(re.findall(_NAME, text)))
        return {"entities": [n for n in names if n not in {"Who", "What", "Where", "How"}],
                "entity_types": {}, "relationships": []}
    names = list(dict.fromkeys(n for a, _, b in facts for n in (a, b)))
    return {"entities": names, "entity_types": {},
            "relationships": [{"from": a, "to": b, "type": r, "valid_at": None} for a, r, b in facts]}


def extract_embedding(text: str, dim: int = 64) -> list[float]:
    """A fixed pseudo-random unit vector per name: equal names match, different ones don't."""
    seed = hashlib.sha256(normalize.name_key(text).encode()).digest()
    raw = [((seed[i % 32] ^ (i * 37)) % 255) / 127.0 - 1.0 for i in range(dim)]
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return [v / norm for v in raw]


def resolve_entity(**kw):
    """Merge into a candidate with the same name, otherwise create a new entity."""
    now = "2026-01-01T00:00:00+00:00"
    prov = SimpleNamespace(source_mention=kw["context"][:80], model_used="stub", decided_at=now)
    same = next((c for c in kw["candidates"]
                 if normalize.name_key(c.canonical_name) == normalize.name_key(kw["mention_name"])), None)
    if same:
        return SimpleNamespace(decision="MERGE", merge_target_id=same.id, aliases_to_add=[],
                               canonical_name=same.canonical_name, reasoning="stub: same name",
                               related_subentity_of=None, provenance=prov)
    return SimpleNamespace(decision="CREATE_NEW", merge_target_id=None, aliases_to_add=[],
                           canonical_name=kw["mention_name"], reasoning="stub: new",
                           related_subentity_of=None, provenance=prov)


def detect_conflicts(**_kw):
    return SimpleNamespace(conflicts=[])


def stub_llm(monkeypatch, main_module) -> None:
    """Swap the LLM-backed calls of backend.main for the stand-ins above."""
    monkeypatch.setattr(main_module, "ai", SimpleNamespace(
        extract_entities=extract_entities, extract_embedding=extract_embedding,
        synthesize_insight=lambda paths, q: f"{len(paths)} paths found."))
    monkeypatch.setattr(main_module, "resolve_entity", resolve_entity)
    monkeypatch.setattr(main_module, "detect_conflicts", detect_conflicts)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, (data, _, facts) in files(int(sys.argv[2]) if len(sys.argv) > 2 else 120).items():
        (out / name).write_bytes(data)
        print(f"{name}: {len(data):,} bytes, {len(facts)} facts")
