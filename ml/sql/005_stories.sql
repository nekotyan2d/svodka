BEGIN;

ALTER TABLE articles ADD COLUMN IF NOT EXISTS published_at timestamptz;
ALTER TABLE articles ADD COLUMN IF NOT EXISTS fetched_at timestamptz NOT NULL DEFAULT clock_timestamp();
ALTER TABLE articles ADD COLUMN IF NOT EXISTS hidden boolean NOT NULL DEFAULT false;

CREATE TABLE stories (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    pipeline_version text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE story_memberships (
    job_id bigint PRIMARY KEY REFERENCES processing_jobs (id) ON DELETE CASCADE,
    story_id bigint NOT NULL REFERENCES stories (id),
    matched_article_id bigint REFERENCES articles (id) ON DELETE SET NULL,
    similarity real CHECK (similarity BETWEEN -1 AND 1),
    match_reason text NOT NULL
);

CREATE INDEX story_memberships_story ON story_memberships (story_id);
CREATE INDEX stories_pipeline_version ON stories (pipeline_version, id);
CREATE INDEX articles_story_time ON articles ((coalesce(published_at, fetched_at))) WHERE NOT hidden;

CREATE VIEW current_story_articles AS
SELECT s.id AS story_id, s.pipeline_version, a.id AS article_id, a.title, a.description,
       coalesce(a.published_at, a.fetched_at) AS story_time, m.matched_article_id,
       m.similarity, m.match_reason
FROM story_memberships AS m
JOIN stories AS s ON s.id = m.story_id
JOIN processing_jobs AS j ON j.id = m.job_id AND j.pipeline_version = s.pipeline_version
JOIN articles AS a ON a.id = j.article_id AND a.content_revision = j.article_revision
WHERE j.status = 'done' AND NOT a.hidden;

CREATE VIEW current_stories AS
SELECT s.story_id, s.pipeline_version, count(*) AS article_count,
       min(s.story_time) AS first_published_at, max(s.story_time) AS last_published_at
FROM current_story_articles AS s
GROUP BY s.story_id, s.pipeline_version;

CREATE VIEW current_story_previews AS
SELECT DISTINCT ON (s.story_id) s.story_id, s.pipeline_version, s.article_id
FROM current_story_articles AS s
LEFT JOIN LATERAL (
    SELECT clickbait_score, sensationalism_score FROM current_article_quality
    WHERE article_id = s.article_id ORDER BY processed_at DESC LIMIT 1
) AS q ON true
ORDER BY s.story_id,
         (least(length(s.description), 600) / 600.0 + coalesce(s.similarity, 1)
           - 0.3 * coalesce(greatest(q.clickbait_score, q.sensationalism_score), 0)) DESC,
         s.story_time DESC, s.article_id;

CREATE VIEW current_story_topics AS
SELECT s.story_id, s.pipeline_version AS stories_pipeline_version, t.registry_version,
       t.pipeline_version AS topics_pipeline_version, t.topic_id, count(*) AS article_count
FROM current_story_articles AS s
JOIN current_article_topics AS t ON t.article_id = s.article_id
GROUP BY s.story_id, s.pipeline_version, t.registry_version, t.pipeline_version, t.topic_id;

CREATE VIEW current_topic_candidate_support AS
SELECT r.registry_version, r.pipeline_version AS topics_pipeline_version,
       s.pipeline_version AS stories_pipeline_version, t.candidate,
       count(DISTINCT s.story_id) AS story_count,
       count(DISTINCT r.article_id) AS article_count
FROM topic_candidates AS t
JOIN current_article_topic_runs AS r ON r.job_id = t.job_id
JOIN current_story_articles AS s ON s.article_id = r.article_id
WHERE t.candidate_kind = 'new_phrase'
GROUP BY r.registry_version, r.pipeline_version, s.pipeline_version, t.candidate;

COMMIT;
