"""Replay whole stories with event facts confirmed across sources."""

import argparse
import json
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from ml.embeddings.linear import decision_score
from ml.topics.bootstrap import read_jsonl

from .category_fallback import DATA, extract_evidence, pair_evidence
from .claims import claim_fact_conflict
from .event_precision import guarded_acceptance
from .event_profile import confirmed_profile, conflict
from .precision_rules import object_conflict
from .train_event_match import FEATURES, MOSCOW, load_story_groups, simulate_stories, story_summary


SAMPLES = ("event_fit_stories", "event_precision_stories", "event_profile_stories")
MODES = ("strict", "previous", "pair_guarded", "story_guarded")
CLAIM_THRESHOLDS = (0.80, 0.84, 0.88)
CLAIM_THRESHOLD = 0.88


def score_pairs(labels, evidence, hierarchy, model):
    rows = []
    for left, right in combinations(labels, 2):
        a, b = evidence[left], evidence[right]
        pair = pair_evidence(dict(left=left, right=right, same_event=labels[left] == labels[right]),
                             a, b, hierarchy, include_features=True)
        if pair["learnable"]:
            pair["model_score"] = decision_score(pair["features"], model)
        pair["object_conflict"] = None
        pair["previous"] = guarded_acceptance(pair, model["threshold"])
        if pair["learnable"]:
            pair["object_conflict"] = object_conflict(a, b)
        pair["profile_conflict"] = conflict(a["profile"], b["profile"])
        pair["pair_guarded"] = guarded_acceptance(pair, model["threshold"]) and not pair["profile_conflict"]
        rows.append(pair)
    return rows


def evaluate_sample(articles, labels, evidence, hierarchy, model, include_claims=False):
    pairs = score_pairs(labels, evidence, hierarchy, model)
    rejected = []

    @lru_cache(maxsize=None)
    def profile_of(story):
        return confirmed_profile(evidence[key] for key in story)

    def compatible(key, story):
        mismatch = conflict(evidence[key]["profile"], profile_of(story))
        if mismatch:
            rejected.append({"article_id": key, "story_articles": story, "field": mismatch,
                             "same_event": all(labels[key] == labels[member] for member in story)})
        return not mismatch

    outcomes = {}
    for mode in MODES:
        aggregate = mode == "story_guarded"
        stories = simulate_stories(articles, pairs, "pair_guarded" if aggregate else mode,
                                   "category_route", compatible if aggregate else None)
        outcomes[mode] = story_summary(stories, labels) | {"stories": stories}
    result = {
        "article_count": len(articles),
        "reference_events": len(set(labels.values())),
        "positive_pairs": sum(pair["same_event"] for pair in pairs),
        "moscow_dates": sorted({str(evidence[key]["date"].astimezone(MOSCOW).date()) for key in articles}),
        "profiled_articles": sum(bool(evidence[key]["profile"]) for key in articles),
        "outcomes": outcomes,
        "rejected_by_story_profile": list(rejected),
        "removed_accepted_pairs": [
            {key: pair[key] for key in ("left", "right", "same_event", "object_conflict", "profile_conflict")}
            for pair in pairs if pair["previous"] and not pair["pair_guarded"]
        ],
    }
    if include_claims:
        comparisons = []
        for pair in pairs:
            a, b = evidence[pair["left"]], evidence[pair["right"]]
            if pair["pair_guarded"] and a["claim"] and b["claim"] and a["claim"][0] == b["claim"][0]:
                pair["claim_cosine"] = float(a["claim_vector"] @ b["claim_vector"])
                pair["claim_fact_conflict"] = claim_fact_conflict(a["claim_fact"], b["claim_fact"])
                comparisons.append({key: pair[key] for key in
                                    ("left", "right", "same_event", "claim_cosine", "claim_fact_conflict")}
                                   | {"claims": [a["claim"][1], b["claim"][1]],
                                      "action_objects": [a["claim_fact"], b["claim_fact"]]})
        result["claim_comparisons"] = comparisons
        result["claim_outcomes"] = {}
        for threshold in CLAIM_THRESHOLDS:
            for pair in pairs:
                pair["claim_guarded"] = pair["pair_guarded"] and pair.get("claim_cosine", 1.0) >= threshold
            stories = simulate_stories(articles, pairs, "claim_guarded", "category_route", compatible)
            result["claim_outcomes"][str(threshold)] = story_summary(stories, labels) | {
                "rejected_pairs": sum(comparison["claim_cosine"] < threshold for comparison in comparisons),
                "rejected_same_event_pairs": sum(comparison["same_event"] and comparison["claim_cosine"] < threshold
                                                 for comparison in comparisons),
            }
        for pair in pairs:
            pair["claim_action_guarded"] = (pair["pair_guarded"] and pair.get("claim_cosine", 1.0) >= CLAIM_THRESHOLD
                                           and not pair.get("claim_fact_conflict", False))
        stories = simulate_stories(articles, pairs, "claim_action_guarded", "category_route", compatible)
        result["claim_action_outcome"] = story_summary(stories, labels) | {
            "additional_rejections": [pair for pair in comparisons
                                      if pair["claim_cosine"] >= CLAIM_THRESHOLD and pair["claim_fact_conflict"]],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--claims", action="store_true", help="compare separately embedded assertions")
    args = parser.parse_args()
    model = json.loads((DATA / "event_match_model.json").read_text(encoding="utf-8"))
    if model["features"] != list(FEATURES):
        raise ValueError("Incompatible event model features")
    all_articles, samples = {}, {}
    for name in SAMPLES:
        articles = {row["article_id"]: row for row in read_jsonl(DATA / f"{name}_articles.jsonl")}
        if articles.keys() & all_articles.keys():
            raise ValueError(f"{name} shares articles with another replay")
        labels = load_story_groups(DATA / f"{name}_groups.jsonl", articles)
        all_articles.update(articles)
        samples[name] = (articles, labels)
    evidence, hierarchy = extract_evidence(all_articles, include_actions=True, include_profiles=True,
                                           include_claims=args.claims)
    report = {"model_threshold": model["threshold"], "samples": {
        name: evaluate_sample(articles, labels, evidence, hierarchy, model, include_claims=args.claims)
        for name, (articles, labels) in samples.items()
    }}
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
