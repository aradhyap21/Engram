-- See the Postgres migration of the same name. SQLite has no row-level
-- security: the data layer filters by collection in every query.
CREATE TABLE IF NOT EXISTS collections (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id),
    name TEXT NOT NULL,
    created_at TEXT,
    UNIQUE (workspace_id, name)
);
CREATE TABLE IF NOT EXISTS groups (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id),
    name TEXT NOT NULL,
    created_at TEXT,
    UNIQUE (workspace_id, name)
);
CREATE TABLE IF NOT EXISTS group_members (
    workspace_id TEXT NOT NULL,
    group_id TEXT NOT NULL REFERENCES groups(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL REFERENCES users(id),
    PRIMARY KEY (group_id, user_id)
);
CREATE TABLE IF NOT EXISTS collection_groups (
    workspace_id TEXT NOT NULL,
    collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    group_id TEXT NOT NULL REFERENCES groups(id) ON DELETE CASCADE,
    PRIMARY KEY (collection_id, group_id)
);
ALTER TABLE nodes ADD COLUMN collection_id TEXT REFERENCES collections(id);
ALTER TABLE edges ADD COLUMN collection_id TEXT REFERENCES collections(id);
ALTER TABLE audit_log ADD COLUMN collection_id TEXT;
CREATE INDEX IF NOT EXISTS edges_collection_idx ON edges (workspace_id, collection_id);
CREATE INDEX IF NOT EXISTS nodes_collection_idx ON nodes (workspace_id, collection_id);
