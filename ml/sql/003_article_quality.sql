BEGIN;

CREATE TABLE article_quality (
    job_id bigint PRIMARY KEY REFERENCES processing_jobs (id) ON DELETE CASCADE,
    clickbait_score real NOT NULL CHECK (clickbait_score BETWEEN 0 AND 1),
    sensationalism_score real NOT NULL CHECK (sensationalism_score BETWEEN 0 AND 1),
    signals jsonb NOT NULL CHECK (jsonb_typeof(signals) = 'array'),
    processed_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE VIEW current_article_quality AS
SELECT j.article_id, j.article_revision, j.pipeline_version,
       q.clickbait_score, q.sensationalism_score, q.signals, q.processed_at
FROM article_quality AS q
JOIN processing_jobs AS j ON j.id = q.job_id
JOIN articles AS a ON a.id = j.article_id AND a.content_revision = j.article_revision
WHERE j.status = 'done';

COMMIT;
