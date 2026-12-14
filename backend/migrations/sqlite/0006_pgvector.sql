-- See the Postgres migration of the same name. SQLite keeps embeddings as
-- JSON text and searches them in Python (local development only).
ALTER TABLE nodes ADD COLUMN embedding_model TEXT;
