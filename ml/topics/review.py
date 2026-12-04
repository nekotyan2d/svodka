"""Build a held-out annotation sample with lexical evidence and E5 candidate ranks."""
import argparse
import json
from collections import defaultdict, deque
from graphlib import TopologicalSorter
from pathlib import Path

from ml.worker.classifier import LABELS

from .bootstrap import CACHE, normalized_title, read_jsonl, write_jsonl

REGISTRY = Path(__file__).resolve().parent / "data" / "registry.json"


def load_registry(path):
    registry = json.loads(path.read_text(encoding="utf-8"))
    topics = registry["topics"]
    ids = {topic["id"] for topic in topics}
    aliases = {}
    if len(ids) != len(topics):
        raise ValueError("Duplicate topic ID")
    for topic in topics:
        if not topic["description"].strip() or not set(topic["category_keys"]) <= set(LABELS):
            raise ValueError(f"Invalid description or categories for {topic['id']}")
        for alias in (topic["name"], *topic["aliases"]):
            key = normalized_title(alias)
            if not key or key in aliases:
                raise ValueError(f"Repeated or empty topic name or alias: {alias}")
            aliases[key] = topic["id"]
        for rule in topic.get("lexical_rules", ()):
            for field in ("mention", "context"):
                terms = rule.get(field)
                if not isinstance(terms, list) or not terms or not all(isinstance(t, str) and t.strip()
                                                                      for t in terms):
                    raise ValueError(f"Invalid lexical rule for {topic['id']}")
    dag = TopologicalSorter()
    seen = set()
    for link in registry["relations"]:
        left, kind, right = link["from"], link["type"], link["to"]
        if {left, right} - ids or left == right or kind not in {"IS_A", "RELATED_TO", "APPLIED_TO"}:
            raise ValueError(f"Invalid graph relation: {link}")
        pair = tuple(sorted((left, right))) if kind == "RELATED_TO" else (left, right)
        if (kind, pair) in seen:
            raise ValueError(f"Duplicate graph relation: {link}")
        seen.add((kind, pair))
        if kind == "IS_A":
            dag.add(left, right)
    tuple(dag.static_order())
    return registry, aliases


def balanced_pool(articles, limit):
    sources = defaultdict(deque)
    titles = set()
    for article in sorted(articles, key=lambda row: row["article_id"]):
        if article["title_group"] not in titles:
            titles.add(article["title_group"])
            sources[article["source"]].append(article)
    order = deque(sorted(sources))
    for _ in range(limit):
        if not order:
            break
        source = order.popleft()
        yield sources[source].popleft()
        if sources[source]:
            order.append(source)


def review_rows(articles, registry, aliases, sample_size):
    if not articles:
        return []
    from ml.embeddings.encoder import EmbeddingEncoder

    encoder = EmbeddingEncoder()
    topics = registry["topics"]
    queries = encoder.encode_queries([f"{t['name']}. {t['description']}" for t in topics], max_tokens=96)
    ranked = []
    for offset in range(0, len(articles), 12):
        batch = articles[offset:offset + 12]
        texts = [f"{row['title']}\n{row['description'][:350]}" for row in batch]
        similarities = (encoder.encode_passages(texts, max_tokens=112) @ queries.T).tolist()
        for row, scores in zip(batch, similarities, strict=True):
            title = " " + normalized_title(row["title"]) + " "
            exact = sorted({topic for term, topic in aliases.items() if f" {term} " in title})
            neighbors = sorted(range(len(topics)), key=lambda i: -scores[i])[:4]
            ranked.append({key: row[key] for key in ("article_id", "title", "source", "url", "published_at")}
                          | {"description_excerpt": row["description"][:220],
                             "alias_candidates": exact,
                             "embedding_candidates": [
                                 {"topic_id": topics[i]["id"], "cosine": round(scores[i], 4)} for i in neighbors],
                             "expected_topic_ids": None, "outside_registry": None, "insufficient_context": None})
    chosen = {}
    for topic in topics:
        matching = [row for row in ranked if topic["id"] in row["alias_candidates"]]
        if matching and len(chosen) < sample_size // 2:
            best = max(matching, key=lambda r: r["embedding_candidates"][0]["cosine"])
            chosen[best["article_id"]] = best
    for topic in topics:
        matching = [row for row in ranked if row["embedding_candidates"][0]["topic_id"] == topic["id"]]
        if matching and len(chosen) < sample_size * 2 // 3:
            best = max(matching, key=lambda r: r["embedding_candidates"][0]["cosine"])
            chosen[best["article_id"]] = best
    for row in ranked:
        if len(chosen) == sample_size:
            break
        chosen.setdefault(row["article_id"], row)
    return list(chosen.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CACHE / "bootstrap" / "corpus.jsonl")
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pool", type=int, default=160)
    parser.add_argument("--size", type=int, default=40)
    args = parser.parse_args()
    if not 0 < args.size <= args.pool:
        parser.error("--size must be positive and no larger than --pool")
    registry, aliases = load_registry(args.registry)
    holdout = [row for row in read_jsonl(args.corpus) if row["split"] == "holdout"]
    exact_matches = []
    for row in holdout:
        title = f" {normalized_title(row['title'])} "
        if any(f" {alias} " in title for alias in aliases):
            exact_matches.append(row)
    preferred = list(balanced_pool(exact_matches, args.pool // 3))
    title_groups = {row["title_group"] for row in preferred}
    remaining = (row for row in holdout if row["title_group"] not in title_groups)
    articles = preferred + list(balanced_pool(remaining, args.pool - len(preferred)))
    rows = review_rows(articles, registry, aliases, args.size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, rows)
    print(f"{len(registry['topics'])} topics, {len(registry['relations'])} relations, "
          f"{len(rows)} review rows from {len(articles)} held-out RSS articles")


if __name__ == "__main__":
    main()
