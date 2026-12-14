-- Workspaces (tenants). SQLite has no row-level security: backend/memory.py
-- filters every query by workspace_id. Names are unique per workspace, so
-- both tables are rebuilt (SQLite cannot change a UNIQUE constraint).
CREATE TABLE IF NOT EXISTS workspaces (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT
);
INSERT OR IGNORE INTO workspaces (id, name, created_at)
VALUES ('00000000-0000-0000-0000-000000000001', 'Default', datetime('now'));

CREATE TABLE nodes_new (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id),
    content TEXT NOT NULL,
    entity_type TEXT,
    canonical_name TEXT,
    aliases TEXT DEFAULT '[]',
    embedding TEXT,
    pending_review INTEGER DEFAULT 0,
    source_mention TEXT,
    model_used TEXT,
    decided_at TEXT,
    reasoning TEXT,
    strength REAL DEFAULT 1.0,
    access_count INTEGER DEFAULT 0,
    created_at TEXT,
    UNIQUE (workspace_id, content),
    UNIQUE (workspace_id, id)
);
INSERT INTO nodes_new (id, workspace_id, content, entity_type, canonical_name, aliases, embedding,
    pending_review, source_mention, model_used, decided_at, reasoning, strength, access_count, created_at)
SELECT id, '00000000-0000-0000-0000-000000000001', content, entity_type, canonical_name, aliases, embedding,
    pending_review, source_mention, model_used, decided_at, reasoning, strength, access_count, created_at
FROM nodes;

CREATE TABLE edges_new (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id),
    from_id TEXT,
    to_id TEXT,
    relationship TEXT,
    fact_text TEXT,
    valid_at TEXT,
    invalid_at TEXT,
    weight REAL DEFAULT 1.0,
    created_at TEXT,
    FOREIGN KEY (workspace_id, from_id) REFERENCES nodes_new (workspace_id, id),
    FOREIGN KEY (workspace_id, to_id) REFERENCES nodes_new (workspace_id, id)
);
INSERT INTO edges_new (id, workspace_id, from_id, to_id, relationship, fact_text, valid_at, invalid_at, weight, created_at)
SELECT id, '00000000-0000-0000-0000-000000000001', from_id, to_id, relationship, fact_text, valid_at, invalid_at, weight, created_at
FROM edges;

DROP TABLE edges;
DROP TABLE nodes;
ALTER TABLE nodes_new RENAME TO nodes;
ALTER TABLE edges_new RENAME TO edges;
CREATE INDEX IF NOT EXISTS edges_from_id_idx ON edges (from_id);
CREATE INDEX IF NOT EXISTS edges_to_id_idx ON edges (to_id);
CREATE INDEX IF NOT EXISTS edges_workspace_idx ON edges (workspace_id);
