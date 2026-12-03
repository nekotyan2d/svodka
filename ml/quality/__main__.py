import argparse
import json
import logging
import os
from functools import partial

from ml.worker import queue
from psycopg2.extras import Json

from .scorer import VERSION, QualityScorer

LOG = logging.getLogger(__name__)


def store_quality(cur, job_id, result):
    cur.execute("""
        INSERT INTO article_quality (job_id, clickbait_score, sensationalism_score, signals)
        VALUES (%s, %s, %s, %s)
    """, (job_id, result["clickbait_score"], result["sensationalism_score"], Json(result["signals"])))


def main():
    parser = argparse.ArgumentParser(description="Assess clickbait and sensationalism in Russian RSS.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="process at most one available job")
    mode.add_argument("--title", help="inspect one article without PostgreSQL")
    mode.add_argument("--print-version", action="store_true")
    parser.add_argument("--description", default="")
    args = parser.parse_args()

    if args.print_version:
        print(VERSION)
        return
    scorer = QualityScorer()
    if args.title is not None:
        print(json.dumps({"pipeline_version": VERSION, **scorer(args.title, args.description)}, ensure_ascii=False))
        return

    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        parser.error("set DATABASE_URL or provide --title for a local preview")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    process = partial(queue.process_one, analyze=scorer, store_result=store_quality)
    try:
        queue.run(dsn, process, args.once, "svodka-quality-worker")
    except KeyboardInterrupt:
        LOG.info("Quality worker stopped")


if __name__ == "__main__":
    main()
