"""Resolve RSS articles against an immutable version of the topic graph."""
import argparse
import hashlib
import json
import logging
import os
from contextlib import closing
from functools import partial
from pathlib import Path

from ml.embeddings.encoder import EmbeddingEncoder, MODEL_REVISION
from ml.worker import queue

from .bootstrap import PhraseExtractor, normalized_title
from .lexical import TopicMatcher
from .review import REGISTRY, load_registry


def registry_key(registry):
    content = json.dumps(registry, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return registry["registry_version"] + "-" + hashlib.sha256(content).hexdigest()[:16]


def pipeline_version(registry):
    return f"topics-v2-{registry_key(registry)}-e5-{MODEL_REVISION[:12]}"


def publish_registry(conn, registry, aliases):
    version = registry_key(registry)
    with conn, conn.cursor() as cur:
        cur.execute("""
            INSERT INTO topic_registry_versions (registry_version, source_version)
            VALUES (%s, %s) ON CONFLICT DO NOTHING RETURNING registry_version
        """, (version, registry["registry_version"]))
        if cur.fetchone() is None:
            return version
        cur.executemany("""
            INSERT INTO topics (registry_version, topic_id, name, description, category_keys)
            VALUES (%s, %s, %s, %s, %s)
        """, [(version, t["id"], t["name"], t["description"], t["category_keys"])
              for t in registry["topics"]])
        cur.executemany("""
            INSERT INTO topic_aliases (registry_version, alias_key, topic_id) VALUES (%s, %s, %s)
        """, [(version, alias, topic_id) for alias, topic_id in aliases.items()])
        relations = []
        for relation in registry["relations"]:
            left, right = relation["from"], relation["to"]
            if relation["type"] == "RELATED_TO":
                left, right = sorted((left, right))
            relations.append((version, left, right, relation["type"]))
        cur.executemany("""
            INSERT INTO topic_relations (registry_version, from_topic_id, to_topic_id, relation_type)
            VALUES (%s, %s, %s, %s)
        """, relations)
    return version


class TopicResolver:
    def __init__(self, registry, aliases, encoder=None):
        self.registry_version = registry_key(registry)
        self.version = pipeline_version(registry)
        self.topics = registry["topics"]
        self.aliases = aliases
        self.matcher = TopicMatcher(registry, aliases)
        self.encoder = encoder or EmbeddingEncoder()
        self.extractor = PhraseExtractor(morph=self.matcher.morph)
        self.queries = self.encoder.encode_queries([f"{t['name']}. {t['description']}" for t in self.topics],
                                                   max_tokens=96)

    def __call__(self, title, description):
        direct = self.matcher(title, description)
        text = f"{title}\n{description[:350]}"
        article = self.encoder.encode_passages([text], max_tokens=112)[0]
        similarities = (self.queries @ article).tolist()
        ranks = sorted(range(len(self.topics)), key=lambda index: -similarities[index])[:4]
        candidates = [
            ("catalog_topic", self.topics[i]["id"], min(1.0, max(-1.0, similarities[i])))
            for i in ranks if self.topics[i]["id"] not in direct
        ]
        phrases = self.extractor.phrases(title)
        possible_new = sorted({phrase for phrase in phrases if " " in phrase and
                               normalized_title(phrase) not in self.aliases},
                              key=lambda phrase: (-len(phrase.split()), phrase))[:4]
        candidates.extend(("new_phrase", phrase, None) for phrase in possible_new)
        return dict(registry_version=self.registry_version, direct=direct, candidates=candidates)


def store_topics(cur, job_id, result):
    version = result["registry_version"]
    direct = result["direct"]
    cur.execute("""
        INSERT INTO article_topic_runs (job_id, registry_version, decision) VALUES (%s, %s, %s)
    """, (job_id, version, "matched" if direct else "unassigned"))
    cur.executemany("""
        INSERT INTO article_topics (job_id, registry_version, topic_id, evidence) VALUES (%s, %s, %s, %s)
    """, [(job_id, version, topic_id, alias) for topic_id, alias in direct.items()])
    cur.executemany("""
        INSERT INTO topic_candidates (job_id, candidate_kind, candidate, similarity) VALUES (%s, %s, %s, %s)
    """, [(job_id, kind, candidate, score) for kind, candidate, score in result["candidates"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--title")
    mode.add_argument("--print-version", action="store_true")
    mode.add_argument("--import-registry", action="store_true")
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--description", default="")
    args = parser.parse_args()
    registry, aliases = load_registry(args.registry)
    if args.print_version:
        print(pipeline_version(registry))
        return
    dsn = os.environ.get("DATABASE_URL")
    if not dsn and args.title is None:
        parser.error("set DATABASE_URL or provide --title for a local preview")
    if args.title is None:
        with closing(queue.psycopg2.connect(dsn, connect_timeout=5)) as conn:
            version = publish_registry(conn, registry, aliases)
        if args.import_registry:
            print(version)
            return
    resolver = TopicResolver(registry, aliases)
    if args.title is not None:
        print(json.dumps(resolver(args.title, args.description), ensure_ascii=False))
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        queue.run(dsn, partial(queue.process_one, analyze=resolver, store_result=store_topics),
                  args.once, "svodka-topic-worker")
    except KeyboardInterrupt:
        logging.getLogger(__name__).info("Topic worker stopped")
