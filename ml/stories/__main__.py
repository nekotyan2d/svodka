import argparse
import hashlib
import logging
import os
from functools import partial
from pathlib import Path

from ml.embeddings.encoder import VERSION as EMBEDDING_VERSION
from ml.topics.review import REGISTRY, load_registry
from ml.topics.service import pipeline_version as topic_version
from ml.worker import queue
from psycopg2.extras import RealDictCursor

from .matcher import event_match

LOG = logging.getLogger(__name__)


def version_for(topics_version, enrichment_version=None):
    dependencies = [topics_version, EMBEDDING_VERSION]
    if enrichment_version:
        dependencies.append(enrichment_version)
    key = hashlib.sha256("\n".join(dependencies).encode()).hexdigest()[:16]
    return ("stories-v5-" if enrichment_version else "stories-v4-") + key


def event_candidates(cur, article_id, topics_version, version, enrichment_version=None):
    cur.execute("""
        WITH article_context AS (
            SELECT a.id, coalesce(a.published_at, a.fetched_at) AS story_time, e.embedding,
                   coalesce(g.event_country_codes, ARRAY[]::text[]) AS countries
            FROM articles AS a
            JOIN current_article_embedding AS e ON e.article_id = a.id AND e.pipeline_version = %s
            LEFT JOIN LATERAL (
                SELECT event_country_codes FROM current_article_enrichment
                WHERE article_id = a.id AND (%s::text IS NULL OR pipeline_version = %s)
                ORDER BY processed_at DESC LIMIT 1
            ) AS g ON true
            WHERE a.id = %s
        ), compatible_topics AS (
            SELECT t.topic_id, t.registry_version, true AS direct
            FROM current_article_topics AS t
            WHERE t.article_id = %s AND t.pipeline_version = %s
            UNION
            SELECT CASE WHEN rel.from_topic_id = t.topic_id THEN rel.to_topic_id ELSE rel.from_topic_id END,
                   t.registry_version, false
            FROM current_article_topics AS t JOIN topic_relations AS rel ON rel.registry_version = t.registry_version
                AND rel.relation_type = 'IS_A' AND t.topic_id IN (rel.from_topic_id, rel.to_topic_id)
            WHERE t.article_id = %s AND t.pipeline_version = %s
        )
        SELECT member.story_id, member.article_id, member.title,
               left(member.description, 300) AS description,
               1 - (candidate.embedding OPERATOR(public.<=>) ctx.embedding) AS similarity,
               related.direct, ctx.countries,
               coalesce(geo.event_country_codes, ARRAY[]::text[]) AS candidate_countries,
               cs.article_count AS story_size
        FROM article_context AS ctx
        JOIN current_story_articles AS member ON member.pipeline_version = %s AND member.article_id <> ctx.id
            AND member.story_time BETWEEN ctx.story_time - interval '72 hours' AND ctx.story_time + interval '72 hours'
        JOIN current_stories AS cs ON cs.story_id = member.story_id AND cs.pipeline_version = member.pipeline_version
        JOIN current_article_embedding AS candidate
            ON candidate.article_id = member.article_id AND candidate.pipeline_version = %s
        JOIN LATERAL (
            SELECT bool_or(c.direct) AS direct
            FROM current_article_topics AS t JOIN compatible_topics AS c
                ON c.topic_id = t.topic_id AND c.registry_version = t.registry_version
            WHERE t.article_id = member.article_id AND t.pipeline_version = %s
            HAVING count(*) > 0
        ) AS related ON true
        LEFT JOIN LATERAL (
            SELECT event_country_codes FROM current_article_enrichment
            WHERE article_id = member.article_id AND (%s::text IS NULL OR pipeline_version = %s)
            ORDER BY processed_at DESC LIMIT 1
        ) AS geo ON true
        ORDER BY similarity DESC, member.article_id LIMIT 24
    """, (EMBEDDING_VERSION, enrichment_version, enrichment_version, article_id, article_id, topics_version,
          article_id, topics_version, version, EMBEDDING_VERSION, topics_version,
          enrichment_version, enrichment_version))
    return cur.fetchall()


def store_story(cur, job_id, result):
    job, topics_version, version, enrichment_version = result
    cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s)::bigint)", (version,))
    with cur.connection.cursor(cursor_factory=RealDictCursor) as reader:
        candidates = event_candidates(reader, job["article_id"], topics_version, version, enrichment_version)
    agreed = {}
    for candidate in candidates:
        if event_match(job["title"], candidate["title"], candidate["similarity"], candidate["direct"],
                       candidate["countries"], candidate["candidate_countries"],
                       description=job["description"], candidate_description=candidate["description"]):
            agreed.setdefault(candidate["story_id"], []).append(candidate)
    match = next((members[0] for members in agreed.values()
                  if len(members) >= min(2, members[0]["story_size"])), None)
    if match is None:
        cur.execute("INSERT INTO stories (pipeline_version) VALUES (%s) RETURNING id", (version,))
        story_id, = cur.fetchone()
        matched_article_id, similarity, reason = None, None, "separate_event"
    else:
        story_id = match["story_id"]
        matched_article_id = match["article_id"]
        similarity = min(1.0, max(-1.0, match["similarity"]))
        reason = "direct_topic" if match["direct"] else "topic_hierarchy"
    cur.execute("""
        INSERT INTO story_memberships (job_id, story_id, matched_article_id, similarity, match_reason)
        VALUES (%s, %s, %s, %s, %s)
    """, (job_id, story_id, matched_article_id, similarity, reason))


def process_one(conn, topics_version, version, enrichment_version=None):
    enrichment_version = enrichment_version or None
    required_versions = (topics_version, EMBEDDING_VERSION)
    if enrichment_version:
        required_versions += (enrichment_version,)
    return queue.process_one(
        conn,
        lambda job: (job, topics_version, version, enrichment_version),
        store_story,
        required_versions=required_versions,
        version=version,
    )


def main():
    parser = argparse.ArgumentParser(description="Group related articles using the topic graph and event evidence.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--print-version", action="store_true")
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--enrichment-version", default=os.environ.get("STORY_ENRICHMENT_VERSION"),
                        help="wait for this enrichment version and use its geography")
    args = parser.parse_args()
    registry, _ = load_registry(args.registry)
    topics_version = topic_version(registry)
    version = version_for(topics_version, args.enrichment_version)
    if args.print_version:
        print(version)
        return
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        parser.error("set DATABASE_URL")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        queue.run(dsn, partial(process_one, topics_version=topics_version, version=version,
                               enrichment_version=args.enrichment_version),
                  args.once, "svodka-story-worker")
    except KeyboardInterrupt:
        LOG.info("Story worker stopped")


if __name__ == "__main__":
    main()
