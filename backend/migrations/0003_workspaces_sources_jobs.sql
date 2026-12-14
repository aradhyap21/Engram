-- Phase 0: workspaces, people, API keys, sources, background jobs, audit log,
-- and row-level security.
--
-- Every existing node and edge moves into a "Default" workspace, so an
-- upgraded database keeps working exactly as before.

-- ---------------------------------------------------------------- workspaces
create table if not exists workspaces (
    id             uuid primary key default gen_random_uuid(),
    name           text not null,
    slug           text not null unique,
    retention_days integer check (retention_days is null or retention_days > 0),
    created_at     timestamptz not null default now()
);

insert into workspaces (name, slug) values ('Default', 'default') on conflict (slug) do nothing;

-- ------------------------------------------------------------- people, roles
create table if not exists users (
    id           uuid primary key default gen_random_uuid(),
    auth_subject text unique,                 -- Supabase Auth user id (JWT "sub"); null until first sign-in
    email        text unique,
    display_name text,
    created_at   timestamptz not null default now(),
    last_seen_at timestamptz
);

create table if not exists memberships (
    workspace_id uuid not null references workspaces(id) on delete cascade,
    user_id      uuid not null references users(id) on delete cascade,
    role         text not null check (role in ('owner', 'admin', 'editor', 'viewer')),
    created_at   timestamptz not null default now(),
    primary key (workspace_id, user_id)
);

create table if not exists api_keys (
    id           uuid primary key default gen_random_uuid(),
    workspace_id uuid not null references workspaces(id) on delete cascade,
    name         text not null,
    prefix       text not null,               -- first characters, shown so people can tell keys apart
    key_hash     text not null unique,        -- sha256 of the key; the key itself is never stored
    role         text not null check (role in ('admin', 'editor', 'viewer')),
    created_by   text,
    created_at   timestamptz not null default now(),
    last_used_at timestamptz,
    revoked_at   timestamptz
);

-- ------------------------------------------------- sources (what facts came from)
create table if not exists sources (
    id           uuid primary key default gen_random_uuid(),
    workspace_id uuid not null references workspaces(id) on delete cascade,
    kind         text not null check (kind in ('text', 'upload')),
    filename     text,
    mime_type    text,
    size_bytes   bigint,
    content      bytea,                       -- the raw upload, kept only until it is processed
    text_chars   integer,
    status       text not null default 'queued' check (status in ('queued', 'processing', 'ready', 'failed')),
    error        text,
    created_by   text,
    created_at   timestamptz not null default now(),
    processed_at timestamptz
);

-- ------------------------------------------------------------ background jobs
create table if not exists jobs (
    id             uuid primary key default gen_random_uuid(),
    workspace_id   uuid references workspaces(id) on delete cascade,
    kind           text not null,
    source_id      uuid references sources(id) on delete cascade,
    status         text not null default 'queued' check (status in ('queued', 'running', 'succeeded', 'failed', 'canceled')),
    progress_done  integer not null default 0,
    progress_total integer,
    attempts       integer not null default 0,
    max_attempts   integer not null default 3,
    error          text,
    result         jsonb,
    created_by     text,
    created_at     timestamptz not null default now(),
    run_after      timestamptz not null default now(),
    started_at     timestamptz,
    heartbeat_at   timestamptz,
    finished_at    timestamptz
);

create index if not exists jobs_claim_idx on jobs (status, run_after) where status in ('queued', 'running');

-- ------------------------------------------------------------------ audit log
create table if not exists audit_log (
    id           bigserial primary key,
    workspace_id uuid references workspaces(id) on delete cascade,
    actor        text not null,
    action       text not null,
    target_type  text,
    target_id    text,
    details      jsonb,
    at           timestamptz not null default now()
);

create index if not exists audit_log_ws_at_idx on audit_log (workspace_id, at desc);

-- ----------------------------------------- scope nodes and edges to a workspace
alter table nodes add column if not exists workspace_id uuid references workspaces(id) on delete cascade;
alter table edges add column if not exists workspace_id uuid references workspaces(id) on delete cascade;
alter table nodes add column if not exists source_id uuid references sources(id) on delete set null;
alter table edges add column if not exists source_id uuid references sources(id) on delete set null;

update nodes set workspace_id = (select id from workspaces where slug = 'default') where workspace_id is null;
update edges set workspace_id = (select id from workspaces where slug = 'default') where workspace_id is null;

alter table nodes alter column workspace_id set not null;
alter table edges alter column workspace_id set not null;

create index if not exists nodes_ws_idx       on nodes (workspace_id);
create index if not exists edges_ws_idx       on edges (workspace_id);
create index if not exists nodes_source_idx   on nodes (source_id);
create index if not exists edges_source_idx   on edges (source_id);
create index if not exists sources_ws_idx     on sources (workspace_id, created_at);

-- ------------------------------------------------------- row-level security
-- The application filters every query by workspace itself; these policies are
-- a second line of defence. Each request sets app.workspace_id for its
-- transaction; background work that spans workspaces sets app.rls_bypass.
-- FORCE makes the policies apply to the table owner too. (Superusers and
-- roles with BYPASSRLS skip them, so production should not use such a role.)
do $$
declare t text;
begin
    foreach t in array array['nodes', 'edges', 'sources', 'jobs', 'audit_log'] loop
        execute format('alter table %I enable row level security', t);
        execute format('alter table %I force row level security', t);
        execute format('drop policy if exists workspace_isolation on %I', t);
        execute format($p$create policy workspace_isolation on %I
            using (current_setting('app.rls_bypass', true) = 'on'
                   or workspace_id = nullif(current_setting('app.workspace_id', true), '')::uuid)
            with check (current_setting('app.rls_bypass', true) = 'on'
                   or workspace_id = nullif(current_setting('app.workspace_id', true), '')::uuid)$p$, t);
    end loop;
end $$;
