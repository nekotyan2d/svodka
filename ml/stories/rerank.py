"""Compare offline second-pass event matching against frozen v5 replays."""

import argparse
import json
from pathlib import Path

from ml.topics.bootstrap import read_jsonl
from ml.topics.rerank import MODELS, score_text_pairs, select_threshold

from .evaluate import counts
from .matcher import conflicting_titles


DATA = Path(__file__).parent / "data"


def load_sample(name):
    articles = {row["article_id"]: row for row in read_jsonl(DATA / f"{name}_articles.jsonl")}
    pairs = json.loads((DATA / f"{name}_metrics_v5.json").read_text(encoding="utf-8"))["pairs"]
    return articles, pairs


def prepare_pairs(calibration_names, test_name):
    by_name = {}
    eligible = []
    model_input = []
    calibration_ids = set()
    for name in (*calibration_names, test_name):
        articles, pairs = load_sample(name)
        used_ids = {pair[key] for pair in pairs for key in ("left", "right")}
        if name == test_name and calibration_ids & used_ids:
            raise ValueError("Calibration and test pairs share article IDs")
        calibration_ids.update(used_ids)
        by_name[name] = pairs
        for pair in pairs:
            if pair["with_topic_gate"] or not pair["time_window"] or pair["topic_relation"] == "none":
                continue
            left, right = (articles[pair[key]] for key in ("left", "right"))
            if conflicting_titles(left["title"], right["title"]):
                continue
            eligible.append(pair)
            for premise, target in ((left, right), (right, left)):
                text = f'{premise["title"]}\n{premise["description_excerpt"][:350]}'.strip()
                model_input.append((text, target["title"]))
    return by_name, eligible, model_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", required=True, help="sample stem in the story data directory")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    calibration_names = ("fall", "holdout", "validation")
    if args.test in calibration_names:
        parser.error("test must be separate from the calibration samples")
    samples, eligible, model_input = prepare_pairs(calibration_names, args.test)
    calibration = [pair for name in calibration_names for pair in samples[name]]
    test = samples[args.test]
    result = {
        "calibration_samples": calibration_names,
        "test_sample": args.test,
        "test_pairs": len(test),
        "test_graph_misses": sum(row["same_event"] and row["topic_relation"] == "none" for row in test),
        "baseline_calibration": counts(calibration, "with_topic_gate"),
        "baseline_test": counts(test, "with_topic_gate"),
    }
    for model in ("nli", "minilm"):
        if model_input:
            scores, elapsed = score_text_pairs(model_input, model, MODELS[model][2])
            for index, pair in enumerate(eligible):
                forward, reverse = scores[index * 2:index * 2 + 2]
                pair[f"{model}_score"] = max(forward, reverse) if model == "nli" else (forward + reverse) / 2
        else:
            elapsed = 0.0
        score_field = f"{model}_score"
        threshold = select_threshold(
            ((pair[score_field], pair["same_event"]) for pair in calibration if score_field in pair),
            minimum_precision=1.0,
        )
        for pair in (*calibration, *test):
            accepted = threshold is not None and score_field in pair and pair[score_field] >= threshold
            pair[model] = pair["with_topic_gate"] or accepted
        result[model] = dict(threshold=threshold, scoring_seconds=elapsed, calibration=counts(calibration, model),
                             test=counts(test, model))
    result["test_decisions"] = test
    report = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
