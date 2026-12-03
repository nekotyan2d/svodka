"""Classify Russian RSS articles and enrich them through a PostgreSQL queue."""
import argparse
import json
import logging
import os
import time
from pathlib import Path

import psycopg2
from psycopg2.extras import Json, RealDictCursor

from .build_geonames import snapshot_id
from .paths import GEONAMES_SNAPSHOT, MODEL_DIR

NER_VERSION = "slovnet-news-v1"
GEO_VERSION = "geonames-rules-v2"
LEASE_SECONDS = 120
POLL_SECONDS = 2
LOG = logging.getLogger(__name__)


def pipeline_version(config, geo_snapshot_id):
    return f"{config['model_version']}+{NER_VERSION}+{GEO_VERSION}-{geo_snapshot_id}"


class Analyzer:
    def __init__(self, directory):
        from .classifier import load_predictor
        from .entities import EntityExtractor

        self.config = json.loads((directory / "encoder.json").read_text(encoding="utf8"))
        self.predict = load_predictor(directory)
        self.extract = EntityExtractor()
        self.version = pipeline_version(self.config, self.extract.gazetteer.snapshot_id)

    def __call__(self, title, description):
        categories, = self.predict([{"title": title, "description": description}])
        return dict(model_version=self.config["model_version"],
                    taxonomy_version=self.config["taxonomy_version"],
                    pipeline_version=self.version, categories=categories,
                    **self.extract(title, description))


def claim(conn, version):
    with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("""
            UPDATE processing_jobs AS j
            SET status = 'superseded', lease_until = NULL
            FROM articles AS a
            WHERE a.id = j.article_id AND a.content_revision <> j.article_revision
              AND j.pipeline_version = %s AND j.status IN ('pending', 'running')
        """, (version,))
        cur.execute("""
            UPDATE processing_jobs
            SET status = 'failed', lease_until = NULL, last_error = 'Lease expired on final attempt'
            WHERE pipeline_version = %s AND status = 'running'
              AND lease_until <= clock_timestamp() AND attempts >= max_attempts
        """, (version,))
        cur.execute("""
            WITH ready AS (
                SELECT j.id
                FROM processing_jobs AS j
                JOIN articles AS a ON a.id = j.article_id AND a.content_revision = j.article_revision
                WHERE j.pipeline_version = %s AND j.attempts < j.max_attempts
                  AND ((j.status = 'pending' AND j.available_at <= clock_timestamp())
                    OR (j.status = 'running' AND j.lease_until <= clock_timestamp()))
                ORDER BY j.available_at, j.id
                LIMIT 1
                FOR UPDATE OF j SKIP LOCKED
            )
            UPDATE processing_jobs AS j
            SET status = 'running', attempts = j.attempts + 1,
                lease_until = clock_timestamp() + %s * interval '1 second'
            FROM ready, articles AS a
            WHERE j.id = ready.id AND a.id = j.article_id AND a.content_revision = j.article_revision
            RETURNING j.id, j.article_id, j.article_revision, j.attempts, a.title, a.description
        """, (version, LEASE_SECONDS))
        return cur.fetchone()


def finish(conn, job, result):
    with conn, conn.cursor() as cur:
        cur.execute("SELECT content_revision FROM articles WHERE id = %s FOR SHARE", (job["article_id"],))
        article = cur.fetchone()
        if article is None:
            return False
        status = "done" if article[0] == job["article_revision"] else "superseded"
        cur.execute("""
            UPDATE processing_jobs SET status = %s, lease_until = NULL, last_error = NULL
            WHERE id = %s AND status = 'running' AND attempts = %s AND lease_until > clock_timestamp()
            RETURNING id
        """, (status, job["id"], job["attempts"]))
        if cur.fetchone() is None or status == "superseded":
            return False
        cur.execute("""
            INSERT INTO article_enrichments (
                job_id, model_version, taxonomy_version, categories, entities, locations, event_country_codes
            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        """, (job["id"], result["model_version"], result["taxonomy_version"],
              Json(result["categories"]), Json(result["entities"]), Json(result["locations"]),
              result["event_country_codes"]))
        return True


def fail(conn, job, error):
    delay = min(300, 2 ** min(job["attempts"], 9))
    with conn, conn.cursor() as cur:
        cur.execute("""
            UPDATE processing_jobs
            SET status = CASE WHEN attempts >= max_attempts THEN 'failed' ELSE 'pending' END,
                lease_until = NULL, last_error = %s,
                available_at = clock_timestamp() + %s * interval '1 second'
            WHERE id = %s AND status = 'running' AND attempts = %s AND lease_until > clock_timestamp()
        """, (f"{type(error).__name__}: {error}"[:1000], delay, job["id"], job["attempts"]))


def process_one(conn, analyze):
    job = claim(conn, analyze.version)
    if job is None:
        return False
    try:
        result = analyze(job["title"], job["description"])
    except Exception as error:
        LOG.exception("Analysis failed for job %s", job["id"])
        fail(conn, job, error)
        return True
    if not finish(conn, job, result):
        LOG.info("Discarded expired or superseded job %s", job["id"])
    return True


def run(dsn, analyze, once):
    while True:
        conn = None
        try:
            conn = psycopg2.connect(dsn, connect_timeout=5, application_name="svodka-news-worker")
            while True:
                processed = process_one(conn, analyze)
                if once:
                    return
                if not processed:
                    time.sleep(POLL_SECONDS)
        except psycopg2.OperationalError:
            if once:
                raise
            LOG.exception("PostgreSQL connection interrupted")
            time.sleep(POLL_SECONDS)
        finally:
            if conn is not None:
                conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="claim at most one job and exit")
    mode.add_argument("--title", help="inspect one article without PostgreSQL")
    mode.add_argument("--print-version", action="store_true")
    parser.add_argument("--description", default="")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    if not GEONAMES_SNAPSHOT.is_file():
        parser.error(f"{GEONAMES_SNAPSHOT} is missing. Run python -m ml.worker.build_geonames --mirror.")
    if args.print_version:
        config = json.loads((args.model_dir / "encoder.json").read_text(encoding="utf8"))
        with GEONAMES_SNAPSHOT.open("rb") as snapshot:
            print(pipeline_version(config, snapshot_id(snapshot)))
        return
    dsn = os.environ.get("DATABASE_URL")
    if args.title is None and not dsn:
        parser.error("set DATABASE_URL or provide --title for a local preview")
    analyze = Analyzer(args.model_dir)
    if args.title is not None:
        print(json.dumps(analyze(args.title, args.description), ensure_ascii=False))
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run(dsn, analyze, args.once)
    except KeyboardInterrupt:
        LOG.info("Worker stopped")


if __name__ == "__main__":
    main()
