-- Baseline: the nodes and edges tables as they were before migrations.
-- Written with IF NOT EXISTS so a database created from the old schema.sql
-- adopts it without changes.

create table if not exists public.nodes (
    id uuid default gen_random_uuid() primary key,
    content text not null,
    entity_type text,
    canonical_name text,
    aliases jsonb default '[]'::jsonb,
    embedding jsonb,
    pending_review boolean default false,
    source_mention text,
    model_used text,
    decided_at timestamp with time zone,
    reasoning text,
    strength float default 1.0,
    access_count int default 0,
    created_at timestamp with time zone default timezone('utc'::text, now())
);

-- Databases created before the reasoning column existed.
alter table public.nodes add column if not exists reasoning text;

create table if not exists public.edges (
    id uuid default gen_random_uuid() primary key,
    from_id uuid references public.nodes(id),
    to_id uuid references public.nodes(id),
    relationship text,
    fact_text text,
    valid_at timestamp with time zone,
    invalid_at timestamp with time zone,
    weight float default 1.0,
    created_at timestamp with time zone default timezone('utc'::text, now())
);

-- Same names Postgres gave the unnamed indexes in the old schema.sql.
create index if not exists nodes_content_idx on public.nodes (content);
create index if not exists edges_from_id_idx on public.edges (from_id);
create index if not exists edges_to_id_idx on public.edges (to_id);

-- Keep the public (anon) REST API on Supabase closed; Engram connects as the
-- tables' owner, which row-level security does not restrict.
alter table public.nodes enable row level security;
alter table public.edges enable row level security;
