-- Background jobs: long work (file uploads now, connector syncs later) runs
-- in a queue instead of inside the request, with progress, retries and a
-- status the UI polls. Workers claim jobs with FOR UPDATE SKIP LOCKED, so
-- several API instances can share one queue.

create table if not exists public.jobs (
    id uuid default gen_random_uuid() primary key,
    workspace_id uuid not null references public.workspaces(id),
    kind text not null,
    status text not null default 'queued'
        check (status in ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    payload jsonb not null default '{}'::jsonb,
    progress jsonb not null default '{}'::jsonb,
    result jsonb,
    attempts int not null default 0,
    max_attempts int not null default 3,
    last_error text,
    run_after timestamp with time zone not null default now(),
    locked_by text,
    locked_at timestamp with time zone,
    created_by text not null,
    created_at timestamp with time zone not null default now(),
    updated_at timestamp with time zone not null default now(),
    finished_at timestamp with time zone
);
create index if not exists jobs_queue_idx on public.jobs (status, run_after);
create index if not exists jobs_workspace_idx on public.jobs (workspace_id, created_at desc);

grant select, insert, update on public.jobs to engram_app;
alter table public.jobs enable row level security;
create policy workspace_isolation on public.jobs to engram_app
    using (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid)
    with check (workspace_id = nullif(current_setting('engram.workspace_id', true), '')::uuid);
