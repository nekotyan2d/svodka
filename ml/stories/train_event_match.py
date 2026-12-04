"""Fit an offline classifier for category-routed story pairs and replay whole stories."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from ml.embeddings.linear import decision_score, fit_binary
from ml.topics.bootstrap import read_jsonl, utc_date
from ml.topics.rerank import select_threshold

from .category_fallback import DATA, extract_evidence, load_samples, pair_evidence
from .evaluate import counts


TRAIN = ("fall", "validation", "event_blind")
CALIBRATION = "holdout"
TEST = "category_recent"
STORY_SAMPLE = "event_fit_stories"
MOSCOW = ZoneInfo("Europe/Moscow")
FEATURES = (
    "cosine", "headline_overlap", "text_overlap", "shared_entities", "different_entities",
    "shared_event_city", "different_event_cities", "shared_headline_figure", "shared_actions",
)


def load_story_groups(path, articles):
    labels = {}
    for row in read_jsonl(path):
        key = row["article_id"]
        if key in labels or key not in articles:
            raise ValueError(f"Duplicate or unknown article in story labels: {key}")
        labels[key] = row["event"]
    if set(labels) != set(articles):
        raise ValueError("Whole-story replay requires one reference event per article")
    return labels


def simulate_stories(articles, pairs, accepted, route, compatible=None):
    pair_by_ids = {frozenset((pair["left"], pair["right"])): pair for pair in pairs}
    assigned = {}
    stories = []
    for key in sorted(articles, key=lambda key: (utc_date(articles[key]["published_at"]), key)):
        related = [(other, pair_by_ids[frozenset((key, other))]) for other in assigned
                   if pair_by_ids[frozenset((key, other))][route]]
        related.sort(key=lambda item: (-item[1]["cosine"], item[0]))
        agreements = defaultdict(int)
        for other, pair in related[:24]:
            if pair[accepted]:
                agreements[assigned[other]] += 1
        story = next((story for story, count in agreements.items()
                      if count >= min(2, len(stories[story]))
                      and (compatible is None or compatible(key, tuple(stories[story])))), None)
        if story is None:
            story = len(stories)
            stories.append([])
        assigned[key] = story
        stories[story].append(key)
    return stories


def story_summary(stories, labels):
    predicted = {article: index for index, story in enumerate(stories) for article in story}
    pairs = [dict(same_event=labels[a] == labels[b], grouped=predicted[a] == predicted[b])
             for a, b in combinations(labels, 2)]
    reference = defaultdict(set)
    for article_id, event in labels.items():
        reference[event].add(predicted[article_id])
    return dict(counts(pairs, "grouped"), story_count=len(stories),
                merged_stories=sum(len({labels[key] for key in story}) > 1 for story in stories),
                fragmented_events=sum(len(story_ids) > 1 for story_ids in reference.values()))


def accepted_at(pair, threshold):
    return pair["baseline"] or (threshold is not None and pair["learnable"] and pair["model_score"] >= threshold)


def calibrate(pairs):
    return select_threshold(((pair["model_score"], pair["same_event"]) for pair in pairs if pair["learnable"]),
                            minimum_precision=1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    articles, groups = load_samples((*TRAIN, CALIBRATION, TEST))
    story_articles = {row["article_id"]: row for row in read_jsonl(DATA / f"{STORY_SAMPLE}_articles.jsonl")}
    if articles.keys() & story_articles.keys():
        raise ValueError("Whole-story replay shares articles with another sample")
    labels = load_story_groups(DATA / f"{STORY_SAMPLE}_groups.jsonl", story_articles)
    groups[STORY_SAMPLE] = [dict(left=a, right=b, same_event=labels[a] == labels[b])
                            for a, b in combinations(labels, 2)]
    articles.update(story_articles)
    def publication_day(key):
        return utc_date(articles[key]["published_at"]).astimezone(MOSCOW).date()

    test_day = min(publication_day(pair[key])
                   for name in (TEST, STORY_SAMPLE) for pair in groups[name] for key in ("left", "right"))
    for name in (*TRAIN, CALIBRATION):
        groups[name] = [pair for pair in groups[name] if all(
            publication_day(pair[key]) < test_day for key in ("left", "right"))]
    evidence, hierarchy = extract_evidence(articles, include_actions=True)
    rows = {name: [pair_evidence(pair, evidence[pair["left"]], evidence[pair["right"]], hierarchy,
                                include_features=True) for pair in pairs] for name, pairs in groups.items()}
    training = [pair for name in TRAIN for pair in rows[name]]
    eligible = [pair for pair in training if pair["learnable"]]
    model = fit_binary([pair["features"] for pair in eligible], [pair["same_event"] for pair in eligible], torch)
    model["features"] = FEATURES
    for pairs in rows.values():
        for pair in pairs:
            if pair["learnable"]:
                pair["model_score"] = decision_score(pair["features"], model)
    threshold = calibrate(rows[CALIBRATION])
    model["threshold"] = threshold
    report = {"training_samples": TRAIN, "calibration_sample": CALIBRATION, "held_out_from_moscow_date": str(test_day),
              "threshold": threshold, "fit_pairs": len(eligible),
              "fit_positive_pairs": sum(pair["same_event"] for pair in eligible), "pair_results": {}}
    for name, pairs in {"training": training, **{name: rows[name] for name in (CALIBRATION, TEST, STORY_SAMPLE)}}.items():
        for pair in pairs:
            pair["learned"] = accepted_at(pair, threshold)
        report["pair_results"][name] = {
            "pair_count": len(pairs),
            "positive_pairs": sum(pair["same_event"] for pair in pairs),
            "category_pairs": sum(pair["learnable"] for pair in pairs),
            **{field: counts(pairs, field) for field in ("baseline", "strict", "learned")},
            "pairs": pairs,
        }
    report["story_results"] = {}
    for variant, route in (("baseline", "graph_route"), ("strict", "category_route"), ("learned", "category_route")):
        stories = simulate_stories(story_articles, rows[STORY_SAMPLE], variant, route)
        report["story_results"][variant] = story_summary(stories, labels) | {"stories": stories}
    if args.model:
        args.model.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
