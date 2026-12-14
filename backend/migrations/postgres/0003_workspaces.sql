-- Workspaces (tenants). Every node and edge belongs to one, and row-level
-- security makes the database itself refuse to show a request another
-- workspace's rows.
--
-- How a request is scoped (backend/db.py): each transaction runs
--     SET LOCAL ROLE engram_app;
--     SELECT set_config('engram.workspace_id', '<uuid>', true);
-- engram_app does not own the tables, so the policies below apply to it.
-- With no workspace set, the policies match nothing (fail closed).
-- Migrations run as the connecting user, the tables' owner, which RLS does
-- not restrict.

create table if not exists public.workspaces (
    id uuid default gen_random_uuid() primary key,
    name text not null,
    created_at timestamp with time zone default now()
);

-- Existing data moves into the default workspace (fixed id, see db.py).
insert into public.workspaces (id, name)
values ('00000000-0000-0000-0000-000000000001', 'Default')
on conflict (id) do nothing;

alter table public.nodes add column if not exists workspace_id uuid references public.workspaces(id);
update public.nodes set workspace_id = '00000000-0000-0000-0000-000000000001' where workspace_id is null;
alter table public.nodes alter column workspace_id set not null;

alter table public.edges add column if not exists workspace_id uuid references public.workspaces(id);
update public.edges e set workspace_id = n.workspace_id from public.nodes n
where e.workspace_id is null and n.id = e.from_id;
update public.edges set workspace_id = '00000000-0000-0000-0000-000000000001' where workspace_id is null;
alter table public.edges alter column workspace_id set not null;

-- An edge may only join nodes of its own workspace, whoever writes it.
alter table public.nodes add constraint nodes_workspace_id_id_key unique (workspace_id, id);
alter table public.edges add constraint edges_from_same_workspace
    foreign key (workspace_id, from_id) references public.nodes (workspace_id, id);
alter table public.edges add constraint edges_to_same_workspace
    foreign key (workspace_id, to_id) references public.nodes (workspace_id, id);

drop index if exists public.nodes_content_idx;
create index if not exists nodes_workspace_content_idx on public.nodes (workspace_id, content);
create index if not exists edges_workspace_idx on public.edges (workspace_id);

-- The role requests run as. NOLOGIN: it is only ever reached with SET ROLE.
do $$
begin
    if not exists (select 1 from pg_roles where rolname = 'engram_app') then
        create role engram_app nologin;
    end if;
end
$$;
grant engram_app to current_user;
grant usage on schema public to engram_app;
grant select, insert, update, delete on public.nodes, public.edges to engram_app;
grant select on public.workspaces to engram_app;

alter table public.workspaces enable row level security;
alter table public.nodes enable row level security;
alter table public.edges enable row level security;

create policy workspace_isolation on public.workspaces to engram_app
    using (id = nullif(current_setting('engram.workspace_id', true), '')::uuid);
create policy workspace_isolation on public.nodes to engram_app
    using (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid)
    with check (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid);
create policy workspace_isolation on public.edges to engram_app
    using (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid)
    with check (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid);
