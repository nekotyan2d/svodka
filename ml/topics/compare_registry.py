"""Compare direct assignments of the original and expanded topic registries."""
import argparse
import json
from pathlib import Path

from .bootstrap import read_jsonl
from .evaluate import DATA, metrics
from .lexical import TopicMatcher, direct_topics
from .review import REGISTRY, load_registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=DATA / "registry_v2_review.jsonl")
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--topic", action="append", help="score only selected topic IDs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    _, old_aliases = load_registry(DATA / "registry_v1.json")
    registry, aliases = load_registry(args.registry)
    matcher = TopicMatcher(registry, aliases)
    all_rows = list(read_jsonl(args.review))
    rows = [row for row in all_rows if not row["insufficient_context"]]
    topic_filter = set(args.topic or ())
    if topic_filter:
        rows = [dict(row, expected_topic_ids=sorted(topic_filter & set(row["expected_topic_ids"]))) for row in rows]

    def scoped(assignments):
        return {key: value for key, value in assignments.items() if not topic_filter or key in topic_filter}

    def context(row):
        return scoped(matcher(row["title"], row["description_excerpt"]))

    result = dict(registry_version=registry["registry_version"], articles=len(all_rows), scored_articles=len(rows),
                  expected_assignments=sum(len(row["expected_topic_ids"]) for row in rows),
                  original_exact=metrics(rows, lambda row: scoped(direct_topics(row["title"], old_aliases))),
                  expanded_exact=metrics(rows, lambda row: scoped(direct_topics(row["title"], aliases))),
                  expanded_contextual=metrics(rows, context),
                  examples=[dict(article_id=row["article_id"], expected=row["expected_topic_ids"],
                                 predicted=context(row)) for row in rows])
    report = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
