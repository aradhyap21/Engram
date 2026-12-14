-- Engram schema: entities (nodes) and facts (edges).
--
-- Written to be safe on an existing database: tables are created only when
-- missing, and columns that older versions of Engram did not have are added.
-- gen_random_uuid() is built into Postgres 13 and later.

create table if not exists nodes (
    id             uuid primary key default gen_random_uuid(),
    content        text not null,
    entity_type    text,
    canonical_name text,
    aliases        jsonb not null default '[]'::jsonb,
    embedding      jsonb,
    pending_review boolean not null default false,
    source_mention text,
    model_used     text,
    decided_at     timestamptz,
    reasoning      text,
    strength       double precision not null default 1.0,
    access_count   integer not null default 0,
    created_at     timestamptz not null default now()
);

alter table nodes add column if not exists entity_type    text;
alter table nodes add column if not exists canonical_name text;
alter table nodes add column if not exists aliases        jsonb default '[]'::jsonb;
alter table nodes add column if not exists embedding      jsonb;
alter table nodes add column if not exists pending_review boolean default false;
alter table nodes add column if not exists source_mention text;
alter table nodes add column if not exists model_used     text;
alter table nodes add column if not exists decided_at     timestamptz;
alter table nodes add column if not exists reasoning      text;
alter table nodes add column if not exists strength       double precision default 1.0;
alter table nodes add column if not exists access_count   integer default 0;
alter table nodes add column if not exists created_at     timestamptz default now();

create table if not exists edges (
    id           uuid primary key default gen_random_uuid(),
    from_id      uuid references nodes(id) on delete cascade,
    to_id        uuid references nodes(id) on delete cascade,
    relationship text,
    fact_text    text,
    valid_at     timestamptz,
    invalid_at   timestamptz,
    weight       double precision not null default 1.0,
    created_at   timestamptz not null default now()
);

alter table edges add column if not exists fact_text  text;
alter table edges add column if not exists valid_at   timestamptz;
alter table edges add column if not exists invalid_at timestamptz;
alter table edges add column if not exists weight     double precision default 1.0;
alter table edges add column if not exists created_at timestamptz default now();

create index if not exists nodes_content_idx      on nodes (lower(content));
create index if not exists nodes_pending_idx      on nodes (pending_review) where pending_review;
create index if not exists edges_from_idx         on edges (from_id);
create index if not exists edges_to_idx           on edges (to_id);
create index if not exists edges_active_relation  on edges (from_id, relationship) where invalid_at is null;
