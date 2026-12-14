-- Baseline: the local SQLite tables as they were before migrations.
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL UNIQUE,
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
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS edges (
    id TEXT PRIMARY KEY,
    from_id TEXT,
    to_id TEXT,
    relationship TEXT,
    fact_text TEXT,
    valid_at TEXT,
    invalid_at TEXT,
    weight REAL DEFAULT 1.0,
    created_at TEXT,
    FOREIGN KEY(from_id) REFERENCES nodes(id),
    FOREIGN KEY(to_id) REFERENCES nodes(id)
);
CREATE INDEX IF NOT EXISTS edges_from_id_idx ON edges (from_id);
CREATE INDEX IF NOT EXISTS edges_to_id_idx ON edges (to_id);
