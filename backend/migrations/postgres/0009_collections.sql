-- Collections (for example HR, Sales) and the groups that may read them.
--
-- A fact (edge) belongs to at most one collection; collection_id null means
-- the whole workspace may read it. Entities (nodes) are shared: a node
-- remembers the collection it was first stored in, and a person sees it when
-- that collection is readable to them or through a fact they may read.
--
-- A collection with no groups is open to every member of the workspace; one
-- with groups only to members of those groups (and to admins and owners).
-- Requests set engram.collections to the ids they may read ('*' = all), and
-- a restrictive policy on edges and audit_log enforces it in the database.

create table if not exists public.collections (
    id uuid default gen_random_uuid() primary key,
    workspace_id uuid not null references public.workspaces(id),
    name text not null,
    created_at timestamp with time zone default now(),
    unique (workspace_id, name),
    unique (workspace_id, id)
);

create table if not exists public.groups (
    id uuid default gen_random_uuid() primary key,
    workspace_id uuid not null references public.workspaces(id),
    name text not null,
    created_at timestamp with time zone default now(),
    unique (workspace_id, name),
    unique (workspace_id, id)
);

create table if not exists public.group_members (
    workspace_id uuid not null,
    group_id uuid not null,
    user_id uuid not null references public.users(id),
    primary key (group_id, user_id),
    foreign key (workspace_id, group_id) references public.groups (workspace_id, id) on delete cascade
);

create table if not exists public.collection_groups (
    workspace_id uuid not null,
    collection_id uuid not null,
    group_id uuid not null,
    primary key (collection_id, group_id),
    foreign key (workspace_id, collection_id) references public.collections (workspace_id, id) on delete cascade,
    foreign key (workspace_id, group_id) references public.groups (workspace_id, id) on delete cascade
);

alter table public.nodes add column if not exists collection_id uuid;
alter table public.edges add column if not exists collection_id uuid;
alter table public.audit_log add column if not exists collection_id uuid;
alter table public.nodes add constraint nodes_collection_fk
    foreign key (workspace_id, collection_id) references public.collections (workspace_id, id);
alter table public.edges add constraint edges_collection_fk
    foreign key (workspace_id, collection_id) references public.collections (workspace_id, id);
create index if not exists edges_collection_idx on public.edges (workspace_id, collection_id);
create index if not exists nodes_collection_idx on public.nodes (workspace_id, collection_id);

grant select, insert, update, delete on public.collections, public.groups, public.group_members,
    public.collection_groups to engram_app;

alter table public.collections enable row level security;
alter table public.groups enable row level security;
alter table public.group_members enable row level security;
alter table public.collection_groups enable row level security;

create policy workspace_isolation on public.collections to engram_app
    using (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid)
    with check (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid);
create policy workspace_isolation on public.groups to engram_app
    using (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid)
    with check (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid);
create policy workspace_isolation on public.group_members to engram_app
    using (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid)
    with check (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid);
create policy workspace_isolation on public.collection_groups to engram_app
    using (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid)
    with check (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid);

-- Restrictive: applies on top of workspace_isolation, so a row must pass both.
create policy collection_access on public.edges as restrictive to engram_app
    using (
        collection_id is null
        or current_setting('engram.collections', true) = '*'
        or collection_id::text = any(string_to_array(current_setting('engram.collections', true), ','))
    );
create policy collection_access on public.audit_log as restrictive to engram_app
    using (
        collection_id is null
        or current_setting('engram.collections', true) = '*'
        or collection_id::text = any(string_to_array(current_setting('engram.collections', true), ','))
    );
