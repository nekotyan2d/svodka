import argparse
import json
import logging
import os
from functools import partial

from ml.worker import queue

from .encoder import MODEL_DIR, VERSION, EmbeddingEncoder, download_model

LOG = logging.getLogger(__name__)


def store_embedding(cur, job_id, vector):
    cur.execute(
        "INSERT INTO article_embeddings (job_id, embedding) VALUES (%s, %s::public.vector)",
        (job_id, json.dumps(vector, allow_nan=False, separators=(",", ":"))),
    )


def main():
    parser = argparse.ArgumentParser(description="Generate article embeddings through the PostgreSQL queue.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="process at most one available job")
    mode.add_argument("--title", help="embed one article locally")
    mode.add_argument("--print-version", action="store_true")
    mode.add_argument("--download-model", action="store_true", help="download the pinned model into its local directory")
    parser.add_argument("--description", default="")
    args = parser.parse_args()

    if args.print_version:
        print(VERSION)
        return
    if args.download_model:
        print(download_model())
        return
    if not (MODEL_DIR / "model.safetensors").is_file():
        parser.error("model is missing. Run python -m ml.embeddings --download-model.")
    dsn = os.environ.get("DATABASE_URL")
    if args.title is None and not dsn:
        parser.error("set DATABASE_URL or provide --title for a local preview")

    encoder = EmbeddingEncoder()
    if args.title is not None:
        print(json.dumps({"pipeline_version": VERSION, "embedding": encoder(args.title, args.description)},
                         allow_nan=False))
        return

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    process = partial(queue.process_one, analyze=encoder, store_result=store_embedding)
    try:
        queue.run(dsn, process, args.once, "svodka-embedding-worker")
    except KeyboardInterrupt:
        LOG.info("Embedding worker stopped")


if __name__ == "__main__":
    main()
