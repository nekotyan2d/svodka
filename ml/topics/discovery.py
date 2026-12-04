"""Build a review list from fresh RSS articles that received no topic."""

import argparse
import json
from pathlib import Path

from .bootstrap import group_phrases, normalized_title, prepare_corpus, rank_phrases
from .lexical import TopicMatcher
from .review import REGISTRY, load_registry


def build_report(articles, registry, aliases, limit):
    matcher = TopicMatcher(registry, aliases)
    unassigned = [row for row in articles if not matcher(row["title"], row["description"])]
    known = set(aliases) | {
        normalized_title(mention)
        for topic in registry["topics"]
        for rule in topic.get("lexical_rules", ())
        for mention in rule["mention"]
    }
    candidates = rank_phrases(unassigned, limit, excluded=known, multiword_only=True)
    return {
        "registry_version": registry["registry_version"],
        "article_count": len(articles),
        "unassigned_count": len(unassigned),
        "source_count": len({row["source"] for row in unassigned}),
        "candidates": candidates,
        "groups": group_phrases(candidates, 0.89),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True, help="RSS JSONL snapshot; repeatable")
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    articles, _ = prepare_corpus(args.input)
    report = json.dumps(build_report(articles, *load_registry(args.registry), args.limit), ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
