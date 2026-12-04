"""Compare object checks and expanded calibration for the previous event model offline."""

import argparse
import json
from itertools import combinations
from pathlib import Path

from ml.embeddings.linear import decision_score
from ml.topics.bootstrap import read_jsonl, utc_date

from .category_fallback import DATA, extract_evidence, load_samples, pair_evidence
from .evaluate import counts
from .precision_rules import object_conflict
from .train_event_match import (
    CALIBRATION, FEATURES, MOSCOW, STORY_SAMPLE, TEST, TRAIN, calibrate, load_story_groups,
    simulate_stories, story_summary,
)


EXTRA_CALIBRATION = "event_precision_calibration"
NEW_STORIES = "event_precision_stories"
VARIANTS = ("baseline", "strict", "previous", "guarded", "recalibrated")


def guarded_acceptance(pair, threshold):
    return pair["baseline"] or (pair["learnable"] and not pair["object_conflict"]
                                and threshold is not None and pair["model_score"] >= threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DATA / "event_match_model.json")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    model = json.loads(args.model.read_text(encoding="utf-8"))
    if model["features"] != list(FEATURES):
        raise ValueError("Incompatible event model features")
    articles, groups = load_samples((CALIBRATION, EXTRA_CALIBRATION, TEST))
    story_inputs = {}
    for name in (STORY_SAMPLE, NEW_STORIES):
        story_articles = {row["article_id"]: row for row in read_jsonl(DATA / f"{name}_articles.jsonl")}
        if articles.keys() & story_articles.keys():
            raise ValueError(f"{name} shares articles with another sample")
        labels = load_story_groups(DATA / f"{name}_groups.jsonl", story_articles)
        story_inputs[name] = (story_articles, labels)
        articles.update(story_articles)
        groups[name] = [dict(left=a, right=b, same_event=labels[a] == labels[b]) for a, b in combinations(labels, 2)]

    def day(key):
        return utc_date(articles[key]["published_at"]).astimezone(MOSCOW).date()

    test_start = min(day(pair[key]) for name in (TEST, STORY_SAMPLE, NEW_STORIES)
                     for pair in groups[name] for key in ("left", "right"))
    for name in (CALIBRATION, EXTRA_CALIBRATION):
        groups[name] = [pair for pair in groups[name] if all(day(pair[key]) < test_start for key in ("left", "right"))]
    fit_ids = {row["article_id"] for name in TRAIN for row in read_jsonl(DATA / f"{name}_articles.jsonl")}
    if fit_ids & articles.keys():
        raise ValueError("Calibration or test shares articles with model training")
    evidence, hierarchy = extract_evidence(articles, include_actions=True)
    replays = {}
    for name, pairs in groups.items():
        rows = []
        for pair in pairs:
            left, right = evidence[pair["left"]], evidence[pair["right"]]
            row = pair_evidence(pair, left, right, hierarchy, include_features=True)
            row["object_conflict"] = object_conflict(left, right) if row["learnable"] else None
            if row["learnable"]:
                row["model_score"] = decision_score(row["features"], model)
            row["previous"] = row["baseline"] or (row["learnable"] and model["threshold"] is not None
                                                 and row["model_score"] >= model["threshold"])
            row["guarded"] = guarded_acceptance(row, model["threshold"])
            rows.append(row)
        replays[name] = rows
    calibration = replays[CALIBRATION] + replays[EXTRA_CALIBRATION]
    threshold = calibrate([row for row in calibration if not row["object_conflict"]])
    report = {"previous_threshold": model["threshold"], "recalibrated_threshold": threshold,
              "held_out_from_moscow_date": str(test_start), "pair_results": {}, "story_results": {}}
    for name, rows in {"calibration": calibration, TEST: replays[TEST], STORY_SAMPLE: replays[STORY_SAMPLE],
                       NEW_STORIES: replays[NEW_STORIES]}.items():
        for row in rows:
            row["recalibrated"] = guarded_acceptance(row, threshold)
        report["pair_results"][name] = {
            "pair_count": len(rows),
            "positive_pairs": sum(row["same_event"] for row in rows),
            "eligible_for_calibration": sum(row["learnable"] and not row["object_conflict"] for row in rows),
            **{variant: counts(rows, variant) for variant in VARIANTS},
            "pairs": rows,
        }
    for name, (story_articles, labels) in story_inputs.items():
        report["story_results"][name] = {}
        for variant in VARIANTS:
            route = "graph_route" if variant == "baseline" else "category_route"
            stories = simulate_stories(story_articles, replays[name], variant, route)
            report["story_results"][name][variant] = story_summary(stories, labels) | {"stories": stories}
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
