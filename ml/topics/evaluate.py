"""Compare direct topic labels with the lexical and E5 review baselines."""
import argparse
import json
import math
from pathlib import Path

from .bootstrap import read_jsonl

DATA = Path(__file__).resolve().parent / "data"


def metrics(rows, predict):
    correct = extra = missed = exact = abstained = spurious_articles = 0
    for row in rows:
        expected = set(row["expected_topic_ids"])
        predicted = set(predict(row))
        correct += len(expected & predicted)
        extra += len(predicted - expected)
        missed += len(expected - predicted)
        exact += predicted == expected
        abstained += not predicted
        spurious_articles += bool(predicted) and not expected
    precision = correct / max(1, correct + extra)
    recall = correct / max(1, correct + missed)
    return dict(correct=correct, extra=extra, missed=missed,
                precision=round(precision, 4), recall=round(recall, 4),
                f1=round(2 * correct / max(1, 2 * correct + extra + missed), 4),
                exact_articles=exact, abstained_articles=abstained,
                spurious_articles=spurious_articles)


def e5_ids(row, k, min_score=-1.0):
    return [candidate["topic_id"] for candidate in row["embedding_candidates"][:k]
            if candidate["cosine"] >= min_score]


def alias_ids(row):
    return row["alias_candidates"]


def e5_top_one(row):
    return e5_ids(row, 1)


def e5_top_four(row):
    return e5_ids(row, 4)


def combined_candidates(row):
    return alias_ids(row) + e5_top_four(row)


def evaluate(rows, registry):
    topic_ids = {topic["id"] for topic in registry["topics"]}
    article_ids = set()
    for row in rows:
        article_id = row["article_id"]
        expected = row["expected_topic_ids"]
        if article_id in article_ids or not isinstance(expected, list) or len(expected) != len(set(expected)):
            raise ValueError(f"Duplicate article or invalid reference labels for {article_id}")
        if type(row["outside_registry"]) is not bool or type(row["insufficient_context"]) is not bool:
            raise ValueError(f"Missing annotation flags for {article_id}")
        referenced = set(expected) | set(combined_candidates(row))
        if referenced - topic_ids or any(not math.isfinite(item["cosine"])
                                         for item in row["embedding_candidates"]):
            raise ValueError(f"Unknown topic IDs or invalid score for {article_id}")
        article_ids.add(article_id)

    scored = [row for row in rows if not row["insufficient_context"]]
    distinct = {}
    for row in scored:
        distinct.setdefault(row.get("review_group") or row["article_id"], row)
    unique = list(distinct.values())
    return dict(
        registry_version=registry["registry_version"],
        articles=len(rows),
        insufficient_context=len(rows) - len(scored),
        scored_articles=len(scored),
        expected_assignments=sum(len(row["expected_topic_ids"]) for row in scored),
        without_registry_match=sum(not row["expected_topic_ids"] for row in scored),
        with_outside_topic=sum(row["outside_registry"] for row in scored),
        assignment=dict(aliases=metrics(scored, alias_ids), e5_top1=metrics(scored, e5_top_one)),
        candidate_retrieval=dict(e5_top4=metrics(scored, e5_top_four),
                                 aliases_plus_e5_top4=metrics(scored, combined_candidates)),
        diagnostic_e5_top1_thresholds={str(threshold): metrics(scored, lambda row: e5_ids(row, 1, threshold))
                                       for threshold in (0.80, 0.82, 0.84, 0.86)},
        known_story_deduplication=dict(
            scored_articles=len(unique),
            aliases=metrics(unique, alias_ids),
            e5_top1=metrics(unique, e5_top_one),
            aliases_plus_e5_top4=metrics(unique, combined_candidates),
        ),
    )


def verify_replay(rows, replay):
    replay_by_id = {row["article_id"]: row for row in replay}
    if len(replay_by_id) != len(rows):
        raise ValueError("The replay is a different sample")
    for row in rows:
        regenerated = replay_by_id.get(row["article_id"])
        if (regenerated is None or regenerated["alias_candidates"] != alias_ids(row)
                or e5_top_four(regenerated) != e5_top_four(row)
                or any(abs(left["cosine"] - right["cosine"]) > 0.0002 for left, right in
                       zip(row["embedding_candidates"], regenerated["embedding_candidates"], strict=True))):
            raise ValueError(f"Candidate replay differs for {row['article_id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=DATA / "review_sample.jsonl")
    parser.add_argument("--registry", type=Path, default=DATA / "registry_v1.json")
    parser.add_argument("--replay", type=Path, help="compare cached candidates against a regenerated sample")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = list(read_jsonl(args.review))
    if args.replay:
        verify_replay(rows, read_jsonl(args.replay))
    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    report = json.dumps(evaluate(rows, registry), ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
