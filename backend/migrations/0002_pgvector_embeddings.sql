-- Entity embeddings move from JSON to a pgvector column, so similarity
-- search runs in the database instead of loading every node into Python.
--
-- The column has no fixed dimension, because the embedding model is
-- configurable (ENGRAM_EMBEDDING_MODEL); queries compare only vectors of the
-- same dimension. The old JSON column is kept, read-only, for rollback.

create extension if not exists vector;

alter table nodes add column if not exists embedding_vec vector;

update nodes
   set embedding_vec = embedding::text::vector
 where embedding_vec is null
   and embedding is not null
   and jsonb_typeof(embedding) = 'array'
   and jsonb_array_length(embedding) > 0;
