-- Engram database schema (PostgreSQL 13+)
-- Run this once in the Supabase SQL editor, or with psql, on a new database.

-- Nodes table
create table public.nodes (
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

-- Edges table
create table public.edges (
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

-- Optional: add indexes for performance
create index on public.nodes (content);
create index on public.edges (from_id);
create index on public.edges (to_id);