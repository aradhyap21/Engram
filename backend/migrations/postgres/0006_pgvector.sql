-- Embeddings move from jsonb into a pgvector column, so similarity search
-- runs in the database (HNSW index) instead of loading every node.
--
-- The column has no fixed size because the embedding model is a setting
-- (backend/models.py). backend/memory.py creates one partial HNSW index per
-- embedding size the first time it searches with that size. Each embedding
-- records the model that made it, so a model change never compares vectors
-- from two models.
--
-- On Supabase the vector extension is available to the postgres user. On
-- other servers a superuser may need to run "create extension vector" first.

create extension if not exists vector;

alter table public.nodes add column if not exists embedding_model text;

alter table public.nodes alter column embedding type vector using (
    case
        when jsonb_typeof(embedding) = 'array' and jsonb_array_length(embedding) > 0
        then embedding::text::vector
    end
);
