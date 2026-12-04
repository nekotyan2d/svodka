BEGIN;

CREATE TABLE topic_registry_versions (
    registry_version text PRIMARY KEY,
    source_version text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE topics (
    registry_version text NOT NULL REFERENCES topic_registry_versions (registry_version),
    topic_id text NOT NULL,
    name text NOT NULL,
    description text NOT NULL,
    category_keys text[] NOT NULL,
    PRIMARY KEY (registry_version, topic_id)
);

CREATE TABLE topic_aliases (
    registry_version text NOT NULL,
    alias_key text NOT NULL,
    topic_id text NOT NULL,
    PRIMARY KEY (registry_version, alias_key),
    FOREIGN KEY (registry_version, topic_id) REFERENCES topics (registry_version, topic_id)
);

CREATE TABLE topic_relations (
    registry_version text NOT NULL,
    from_topic_id text NOT NULL,
    to_topic_id text NOT NULL,
    relation_type text NOT NULL CHECK (relation_type IN ('IS_A', 'RELATED_TO', 'APPLIED_TO')),
    PRIMARY KEY (registry_version, from_topic_id, to_topic_id, relation_type),
    FOREIGN KEY (registry_version, from_topic_id) REFERENCES topics (registry_version, topic_id),
    FOREIGN KEY (registry_version, to_topic_id) REFERENCES topics (registry_version, topic_id),
    CHECK (from_topic_id <> to_topic_id),
    CHECK (relation_type <> 'RELATED_TO' OR from_topic_id < to_topic_id)
);

CREATE TABLE article_topic_runs (
    job_id bigint PRIMARY KEY REFERENCES processing_jobs (id) ON DELETE CASCADE,
    registry_version text NOT NULL REFERENCES topic_registry_versions (registry_version),
    decision text NOT NULL CHECK (decision IN ('matched', 'unassigned')),
    UNIQUE (job_id, registry_version)
);

CREATE TABLE article_topics (
    job_id bigint NOT NULL,
    registry_version text NOT NULL,
    topic_id text NOT NULL,
    evidence text NOT NULL,
    PRIMARY KEY (job_id, topic_id),
    FOREIGN KEY (job_id, registry_version) REFERENCES article_topic_runs (job_id, registry_version) ON DELETE CASCADE,
    FOREIGN KEY (registry_version, topic_id) REFERENCES topics (registry_version, topic_id)
);

CREATE INDEX article_topics_lookup ON article_topics (registry_version, topic_id, job_id);

CREATE TABLE topic_candidates (
    job_id bigint NOT NULL REFERENCES article_topic_runs (job_id) ON DELETE CASCADE,
    candidate_kind text NOT NULL CHECK (candidate_kind IN ('catalog_topic', 'new_phrase')),
    candidate text NOT NULL,
    similarity real CHECK (similarity BETWEEN -1 AND 1),
    PRIMARY KEY (job_id, candidate_kind, candidate),
    CHECK ((candidate_kind = 'catalog_topic') = (similarity IS NOT NULL))
);

CREATE VIEW current_article_topic_runs AS
SELECT j.article_id, j.article_revision, j.pipeline_version, r.registry_version, r.job_id, r.decision
FROM article_topic_runs AS r
JOIN processing_jobs AS j ON j.id = r.job_id
JOIN articles AS a ON a.id = j.article_id AND a.content_revision = j.article_revision
WHERE j.status = 'done';

CREATE VIEW current_article_topics AS
SELECT r.*, t.topic_id, t.evidence
FROM current_article_topic_runs AS r
JOIN article_topics AS t ON t.job_id = r.job_id;

COMMIT;
