-- Audit log: one row for every create, merge, edit, invalidate and delete,
-- with who did it, when and why. Written in the same transaction as the
-- change itself, so a change and its record land together or not at all.
--
-- Append-only for requests: engram_app may insert and read its own
-- workspace's rows, but has no UPDATE or DELETE privilege on the table.

create table if not exists public.audit_log (
    id uuid default gen_random_uuid() primary key,
    workspace_id uuid not null references public.workspaces(id),
    at timestamp with time zone not null default now(),
    actor text not null,
    action text not null,
    entity_type text not null,
    entity_id uuid,
    before jsonb,
    after jsonb,
    reason text
);

create index if not exists audit_log_workspace_at_idx on public.audit_log (workspace_id, at desc);
create index if not exists audit_log_entity_idx on public.audit_log (workspace_id, entity_id);

grant select, insert on public.audit_log to engram_app;
alter table public.audit_log enable row level security;
create policy workspace_isolation on public.audit_log to engram_app
    using (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid)
    with check (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid);
