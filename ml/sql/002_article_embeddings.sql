BEGIN;

CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;

CREATE TABLE article_embeddings (
    job_id bigint PRIMARY KEY REFERENCES processing_jobs (id) ON DELETE CASCADE,
    embedding public.vector(384) NOT NULL,
    processed_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE VIEW current_article_embedding AS
SELECT j.article_id, j.article_revision, j.pipeline_version, e.embedding, e.processed_at
FROM article_embeddings AS e
JOIN processing_jobs AS j ON j.id = e.job_id
JOIN articles AS a ON a.id = j.article_id AND a.content_revision = j.article_revision
WHERE j.status = 'done';

COMMIT;
