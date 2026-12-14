-- Web sessions after OIDC sign-in. The browser holds a random token in an
-- HttpOnly cookie; only its SHA-256 hash is stored, so a leaked table cannot
-- be replayed. Sessions are looked up before a workspace is known, so only
-- the owner connection reads this table.
create table if not exists public.sessions (
    id uuid default gen_random_uuid() primary key,
    token_hash text not null unique,
    user_id uuid not null references public.users(id),
    workspace_id uuid references public.workspaces(id),
    created_at timestamp with time zone not null default now(),
    expires_at timestamp with time zone not null,
    revoked_at timestamp with time zone
);
create index if not exists sessions_user_idx on public.sessions (user_id);
alter table public.sessions enable row level security;
