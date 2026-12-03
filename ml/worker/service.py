"""Classify Russian RSS articles and enrich them through a PostgreSQL queue."""
import argparse
import json
import logging
import os
from functools import partial
from pathlib import Path

from psycopg2.extras import Json

from . import queue
from .build_geonames import snapshot_id
from .paths import GEONAMES_SNAPSHOT, MODEL_DIR
from .queue import claim, fail

NER_VERSION = "slovnet-news-v1"
GEO_VERSION = "geonames-rules-v2"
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


def store_enrichment(cur, job_id, result):
    cur.execute("""
        INSERT INTO article_enrichments (
            job_id, model_version, taxonomy_version, categories, entities, locations, event_country_codes
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
    """, (job_id, result["model_version"], result["taxonomy_version"],
          Json(result["categories"]), Json(result["entities"]), Json(result["locations"]),
          result["event_country_codes"]))


def finish(conn, job, result):
    return queue.finish(conn, job, result, store_enrichment)


def process_one(conn, analyze):
    return queue.process_one(conn, analyze, store_enrichment)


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
        queue.run(dsn, partial(process_one, analyze=analyze), args.once, "svodka-news-worker")
    except KeyboardInterrupt:
        LOG.info("Worker stopped")


if __name__ == "__main__":
    main()
