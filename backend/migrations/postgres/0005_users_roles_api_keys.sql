-- People, their roles in each workspace, and per-workspace API keys.
--
-- Roles, from least to most: viewer (read), editor (read + write),
-- admin (+ manage keys and members), owner (+ manage owners).
-- API keys carry scopes from the same vocabulary: read, write, admin.
--
-- users is not workspace data: only the owner connection (sign-in, admin
-- tools) reads it. memberships and api_keys are per workspace, with RLS.

create table if not exists public.users (
    id uuid default gen_random_uuid() primary key,
    email text not null unique,
    name text,
    sso_issuer text,
    sso_subject text,
    created_at timestamp with time zone default now(),
    last_login_at timestamp with time zone,
    unique (sso_issuer, sso_subject)
);

create table if not exists public.memberships (
    workspace_id uuid not null references public.workspaces(id),
    user_id uuid not null references public.users(id),
    role text not null check (role in ('owner', 'admin', 'editor', 'viewer')),
    created_at timestamp with time zone default now(),
    primary key (workspace_id, user_id)
);

create table if not exists public.api_keys (
    id uuid default gen_random_uuid() primary key,
    workspace_id uuid not null references public.workspaces(id),
    name text not null,
    prefix text not null,
    key_hash text not null unique,
    scopes jsonb not null,
    created_by text not null,
    created_at timestamp with time zone default now(),
    last_used_at timestamp with time zone,
    revoked_at timestamp with time zone
);
create index if not exists api_keys_workspace_idx on public.api_keys (workspace_id);

grant select, insert, update, delete on public.memberships to engram_app;
grant select, insert, update on public.api_keys to engram_app;

alter table public.users enable row level security;
alter table public.memberships enable row level security;
alter table public.api_keys enable row level security;

create policy workspace_isolation on public.memberships to engram_app
    using (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid)
    with check (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid);
create policy workspace_isolation on public.api_keys to engram_app
    using (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid)
    with check (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid);
