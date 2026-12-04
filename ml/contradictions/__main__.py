import argparse
import hashlib
import logging
import os
from functools import partial
from pathlib import Path

from ml.stories.__main__ import version_for
from ml.topics.review import REGISTRY, load_registry
from ml.topics.service import pipeline_version as topic_version
from ml.worker import queue

from .checks import compare, extract_claims


def version_for_story(stories_version):
    return "contradictions-v1-" + hashlib.sha256(stories_version.encode()).hexdigest()[:16]


def store_comparisons(cur, job_id, result):
    job, stories_version, version, original = result
    cur.execute("""
        SELECT other.story_id, other.article_id, a.content_revision, other.title, other.description
        FROM current_story_articles AS own
        JOIN current_story_articles AS other ON other.story_id = own.story_id AND other.article_id <> own.article_id
        JOIN articles AS a ON a.id = other.article_id
        WHERE own.article_id = %s AND own.pipeline_version = %s
        ORDER BY abs(extract(epoch FROM other.story_time - own.story_time)), other.article_id
        LIMIT 5
    """, (job["article_id"], stories_version))
    for story_id, article_id, revision, title, description in cur.fetchall():
        left, right = (job["article_id"], job["article_revision"]), (article_id, revision)
        compared = extract_claims(title, description)
        if left > right:
            left, right = right, left
            status, left_text, right_text = compare(compared, original)
        else:
            status, left_text, right_text = compare(original, compared)
        cur.execute("""
            INSERT INTO article_contradictions (
                left_article_id, left_revision, right_article_id, right_revision,
                pipeline_version, story_id, status, left_evidence, right_evidence
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT DO NOTHING
        """, (*left, *right, version, story_id, status, left_text, right_text))


def process_one(conn, stories_version, version):
    return queue.process_one(
        conn,
        lambda job: (job, stories_version, version, extract_claims(job["title"], job["description"])),
        store_comparisons,
        required_versions=(stories_version,),
        version=version,
    )


def main():
    parser = argparse.ArgumentParser(description="Compare supported assertions in each news story.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--print-version", action="store_true")
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--enrichment-version", default=os.environ.get("STORY_ENRICHMENT_VERSION"),
                        help="use stories built with this enrichment version")
    args = parser.parse_args()
    registry, _ = load_registry(args.registry)
    stories_version = version_for(topic_version(registry), args.enrichment_version)
    version = version_for_story(stories_version)
    if args.print_version:
        print(version)
        return
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        parser.error("set DATABASE_URL")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        queue.run(dsn, partial(process_one, stories_version=stories_version, version=version),
                  args.once, "svodka-contradiction-worker")
    except KeyboardInterrupt:
        logging.getLogger(__name__).info("Contradiction worker stopped")


if __name__ == "__main__":
    main()
