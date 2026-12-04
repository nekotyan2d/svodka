BEGIN;

CREATE TABLE article_contradictions (
    left_article_id bigint NOT NULL REFERENCES articles (id) ON DELETE CASCADE,
    left_revision bigint NOT NULL,
    right_article_id bigint NOT NULL REFERENCES articles (id) ON DELETE CASCADE,
    right_revision bigint NOT NULL,
    pipeline_version text NOT NULL,
    story_id bigint NOT NULL REFERENCES stories (id),
    status text NOT NULL CHECK (status IN ('consistent', 'possible_conflict', 'not_comparable', 'insufficient')),
    left_evidence text,
    right_evidence text,
    processed_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (left_article_id, left_revision, right_article_id, right_revision, pipeline_version),
    CHECK (left_article_id < right_article_id)
);

CREATE VIEW current_article_contradictions AS
SELECT c.*
FROM article_contradictions AS c
JOIN articles AS a ON a.id = c.left_article_id AND a.content_revision = c.left_revision AND NOT a.hidden
JOIN articles AS b ON b.id = c.right_article_id AND b.content_revision = c.right_revision AND NOT b.hidden
JOIN current_story_articles AS l ON l.article_id = a.id AND l.story_id = c.story_id
JOIN current_story_articles AS r ON r.article_id = b.id AND r.story_id = c.story_id;

COMMIT;
