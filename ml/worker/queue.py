"""PostgreSQL job leases and retries shared by the ML workers."""
import logging
import time

import psycopg2
from psycopg2.extras import RealDictCursor

LEASE_SECONDS = 120
POLL_SECONDS = 2
LOG = logging.getLogger(__name__)


def claim(conn, version, required_versions=()):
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
                  AND NOT EXISTS (
                    SELECT 1 FROM unnest(%s::text[]) AS needed(pipeline_version)
                    WHERE NOT EXISTS (
                        SELECT 1 FROM processing_jobs AS completed
                        WHERE completed.article_id = j.article_id AND completed.article_revision = j.article_revision
                          AND completed.pipeline_version = needed.pipeline_version AND completed.status = 'done'
                    )
                  )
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
        """, (version, list(required_versions), LEASE_SECONDS))
        return cur.fetchone()


def finish(conn, job, result, store_result):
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
        store_result(cur, job["id"], result)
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


def process_one(conn, analyze, store_result, required_versions=(), version=None):
    job = claim(conn, version or analyze.version, required_versions=required_versions)
    if job is None:
        return False
    try:
        result = analyze(job) if version is not None else analyze(job["title"], job["description"])
        completed = finish(conn, job, result, store_result)
    except Exception as error:
        LOG.exception("Processing failed for job %s", job["id"])
        fail(conn, job, error)
        return True
    if not completed:
        LOG.info("Discarded expired or superseded job %s", job["id"])
    return True


def run(dsn, process, once, application_name):
    while True:
        conn = None
        try:
            conn = psycopg2.connect(dsn, connect_timeout=5, application_name=application_name)
            while True:
                processed = process(conn)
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
