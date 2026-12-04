"""Replay a small diagnostic set of story pairs using the local E5 encoder."""
import argparse
import json
from pathlib import Path

from ml.embeddings.encoder import EmbeddingEncoder
from ml.topics.bootstrap import read_jsonl, utc_date
from ml.topics.confirmation import CandidateRanker, accepted, load_confirmation
from ml.topics.evaluate import DATA
from ml.topics.lexical import TopicMatcher
from ml.topics.review import REGISTRY, load_registry

from .matcher import event_match


def topic_compatibility(left, right, hierarchy):
    if left & right:
        return "direct"
    if any(frozenset((a, b)) in hierarchy for a in left for b in right):
        return "hierarchy"
    return "none"


def counts(pairs, field):
    return {
        "true_positive": sum(pair[field] and pair["same_event"] for pair in pairs),
        "false_positive": sum(pair[field] and not pair["same_event"] for pair in pairs),
        "false_negative": sum(not pair[field] and pair["same_event"] for pair in pairs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", type=Path, default=DATA / "review_sample.jsonl")
    parser.add_argument("--pairs", type=Path, default=Path(__file__).parent / "data" / "event_pairs.jsonl")
    parser.add_argument("--topic-gate", action="store_true", help="evaluate the runtime topic and time gates")
    parser.add_argument("--topic-candidates", action="store_true", help="compare E5 topic proposals offline")
    parser.add_argument("--confirmation", type=Path, help="evaluate an offline topic confirmation model")
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--headlines-only", action="store_true", help="use v2 event evidence")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.topic_candidates or args.confirmation) and not args.topic_gate:
        parser.error("--topic-candidates and --confirmation require --topic-gate")
    articles = {row["article_id"]: row for row in read_jsonl(args.articles)}
    pairs = list(read_jsonl(args.pairs))
    needed = sorted({case[key] for case in pairs for key in ("left", "right")})
    encoder = EmbeddingEncoder()
    vectors = encoder.torch.cat([
        encoder.encode_passages([f"{articles[key]['title']}\n{articles[key]['description_excerpt']}"
                                 for key in needed[start:start + 12]])
        for start in range(0, len(needed), 12)
    ])
    by_id = dict(zip(needed, vectors, strict=True))
    if args.topic_gate:
        registry, aliases = load_registry(args.registry)
        matcher = TopicMatcher(registry, aliases)
        hierarchy = {frozenset((link["from"], link["to"])) for link in registry["relations"]
                     if link["type"] == "IS_A"}
        article_topics = {key: set(matcher(articles[key]["title"], articles[key]["description_excerpt"]))
                          for key in needed}
        if args.confirmation:
            confirmation = load_confirmation(args.confirmation, registry)
            if confirmation["threshold"] is not None:
                ranker = CandidateRanker(registry, aliases, encoder, confirmation.get("cross_encoders", ()))
                article_topics = {row["article_id"]: set(accepted(row, confirmation))
                                  for row in ranker.ranked([articles[key] for key in needed])}
        if args.topic_candidates:
            topics = registry["topics"]
            queries = encoder.encode_queries([f"{t['name']}. {t['description']}" for t in topics], max_tokens=96)
            passages = encoder.torch.cat([
                encoder.encode_passages([f"{articles[key]['title']}\n{articles[key]['description_excerpt'][:350]}"
                                         for key in needed[start:start + 12]], max_tokens=112)
                for start in range(0, len(needed), 12)
            ])
            similarities = (passages @ queries.T).tolist()
            proposals = {
                key: [topics[index]["id"] for index in sorted(range(len(topics)), key=scores.__getitem__,
                                                             reverse=True)[:4]]
                for key, scores in zip(needed, similarities, strict=True)
            }
    for pair in pairs:
        left, right = pair["left"], pair["right"]
        similarity = float(by_id[left] @ by_id[right])
        descriptions = {} if args.headlines_only else {
            "description": articles[left]["description_excerpt"],
            "candidate_description": articles[right]["description_excerpt"],
        }
        pair["predicted"] = event_match(articles[left]["title"], articles[right]["title"],
                                        similarity, True, [], [], **descriptions)
        pair["cosine"] = round(similarity, 4)
        if args.topic_gate:
            relation = topic_compatibility(article_topics[left], article_topics[right], hierarchy)
            a, b = [utc_date(articles[key]["published_at"]) for key in (left, right)]
            same_window = a is not None and b is not None and abs((a - b).total_seconds()) <= 72 * 3600
            pair["topic_relation"] = relation
            pair["time_window"] = same_window
            pair["with_topic_gate"] = (same_window and relation != "none" and
                                       event_match(articles[left]["title"], articles[right]["title"],
                                                   similarity, relation == "direct", [], [], **descriptions))
            if args.topic_candidates:
                for limit in (1, 4):
                    proposed_relation = topic_compatibility(
                        article_topics[left] | set(proposals[left][:limit]),
                        article_topics[right] | set(proposals[right][:limit]), hierarchy)
                    pair[f"graph_top{limit}"] = same_window and proposed_relation != "none"
                    pair[f"stories_top{limit}"] = pair[f"graph_top{limit}"] and event_match(
                        articles[left]["title"], articles[right]["title"], similarity,
                        proposed_relation == "direct", [], [], **descriptions)
    result = dict(pair_count=len(pairs), correct=sum(row["predicted"] == row["same_event"] for row in pairs),
                  pairs=pairs)
    if args.topic_gate:
        result["registry_version"] = registry["registry_version"]
        if args.confirmation:
            result["confirmation_threshold"] = confirmation["threshold"]
        result["positive_pairs"] = sum(pair["same_event"] for pair in pairs)
        for field in ("predicted", "with_topic_gate"):
            result[field] = counts(pairs, field)
        result["positive_without_compatible_topics"] = sum(
            pair["same_event"] and pair["topic_relation"] == "none" for pair in pairs
        )
        if args.topic_candidates:
            for pair in pairs:
                pair["graph_current"] = pair["time_window"] and pair["topic_relation"] != "none"
            for field in ("graph_current", "graph_top1", "graph_top4", "stories_top1", "stories_top4"):
                result[field] = counts(pairs, field)
            result["topic_evidence"] = {
                key: {"direct": sorted(article_topics[key]), "e5_top4": proposals[key]} for key in needed
            }
    report = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
