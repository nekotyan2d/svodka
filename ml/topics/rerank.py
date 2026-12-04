"""Evaluate whether contextual reranking can accept extra topic assignments."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from .bootstrap import CACHE, read_jsonl
from .evaluate import DATA, alias_ids, combined_candidates, e5_top_one, metrics

MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "sentencepiece.bpe.model", "spm.model", "added_tokens.json")
MODELS = {
    "minilm": ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
               "1427fd652930e4ba29e8149678df786c240d8825", CACHE / "reranker"),
    "nli": ("MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
            "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c", CACHE / "nli"),
}
MIN_EXTRA_PRECISION = 0.90


def score_text_pairs(pairs, variant, model_dir):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.float32).eval()
    entailment = None
    if variant == "nli":
        entailment = next(index for label, index in model.config.label2id.items() if label.lower() == "entailment")
    scores = []
    started = perf_counter()
    with torch.inference_mode():
        for start in range(0, len(pairs), 16):
            batch = pairs[start:start + 16]
            inputs = tokenizer([pair[0] for pair in batch], [pair[1] for pair in batch], padding=True,
                               truncation="only_second" if entailment is None else "only_first",
                               max_length=192, return_tensors="pt")
            output = model(**inputs).logits
            scores.extend((output.flatten() if entailment is None
                           else torch.softmax(output, dim=-1)[:, entailment]).tolist())
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Non-finite score in cross-encoder output")
    return [round(score, 6) for score in scores], round(perf_counter() - started, 3)


def score_candidates(rows, topics, variant, model_dir):
    pairs = []
    for row in rows:
        article = f"{row['title']}\n{row['description_excerpt']}".strip()
        for topic_id in dict.fromkeys(combined_candidates(row)):
            topic = topics[topic_id]
            if variant == "nli":
                first, second = article, f"Тема публикации — {topic['name']}."
            else:
                first, second = f"{topic['name']}. {topic['description']}", article
            pairs.append((row["article_id"], topic_id, first, second))
    scores, elapsed = score_text_pairs([(first, second) for _, _, first, second in pairs], variant, model_dir)
    logits = defaultdict(dict)
    for (article_id, topic_id, _, _), score in zip(pairs, scores, strict=True):
        logits[article_id][topic_id] = score
    return logits, len(pairs), elapsed


def select_threshold(examples, minimum_precision=MIN_EXTRA_PRECISION):
    """Choose one cutoff for scores of candidate pairs missing an exact alias."""
    examples = sorted(examples, reverse=True)
    correct = total = 0
    best = None
    best_correct = 0
    for index, (score, expected) in enumerate(examples):
        correct += expected
        total += 1
        if index + 1 < len(examples) and examples[index + 1][0] == score:
            continue
        if correct > best_correct and correct / total >= minimum_precision:
            best, best_correct = score, correct
    return best


def proposals(row, logits):
    return {topic: score for topic, score in logits[row["article_id"]].items() if topic not in alias_ids(row)}


def group_id(row):
    return row.get("review_group") or row["article_id"]


def cross_validated_predictions(rows, logits):
    examples_by_group = defaultdict(list)
    for row in rows:
        examples_by_group[group_id(row)].extend(
            (score, topic in row["expected_topic_ids"]) for topic, score in proposals(row, logits).items()
        )
    threshold_by_group = {
        group: select_threshold(
            example for other, examples in examples_by_group.items() if other != group for example in examples
        ) for group in examples_by_group
    }

    predictions = {}
    for row in rows:
        threshold = threshold_by_group[group_id(row)]
        candidates = proposals(row, logits)
        accepted = [topic for topic, score in sorted(candidates.items()) if threshold is not None and score >= threshold]
        predictions[row["article_id"]] = (threshold, accepted)
    return predictions


def analyze(rows, logits, report):
    predictions = cross_validated_predictions(rows, logits)

    def added(row):
        return predictions[row["article_id"]][1]

    def top_one(row):
        candidates = logits[row["article_id"]]
        return sorted(candidates, key=lambda key: (-candidates[key], key))[:1]

    report.update(
        articles=len(rows),
        groups=len({group_id(row) for row in rows}),
        min_extra_precision=MIN_EXTRA_PRECISION,
        aliases=metrics(rows, alias_ids),
        e5_top1=metrics(rows, e5_top_one),
        reranker_top1=metrics(rows, top_one),
        aliases_plus_reranker=metrics(rows, lambda row: alias_ids(row) + added(row)),
        articles_with_accepted_extras=[
            dict(article_id=row["article_id"], threshold=predictions[row["article_id"]][0],
                 accepted=added(row), expected=row["expected_topic_ids"])
            for row in rows if added(row)
        ],
        scored_topics=[
            dict(article_id=row["article_id"], expected=row["expected_topic_ids"], aliases=alias_ids(row),
                 ranked=[dict(topic_id=topic, score=score) for topic, score in
                         sorted(logits[row["article_id"]].items(), key=lambda item: (-item[1], item[0]))])
            for row in rows
        ],
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=DATA / "review_sample.jsonl")
    parser.add_argument("--registry", type=Path, default=DATA / "registry_v1.json")
    parser.add_argument("--model", choices=MODELS, default="minilm")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--download-model", action="store_true")
    args = parser.parse_args()
    model_id, revision, model_dir = MODELS[args.model]
    if args.download_model:
        from huggingface_hub import snapshot_download

        print(snapshot_download(model_id, revision=revision, local_dir=model_dir, allow_patterns=MODEL_FILES))
        return
    if not (model_dir / "model.safetensors").exists():
        parser.error("download the pinned model with --download-model")
    rows = [row for row in read_jsonl(args.review) if not row["insufficient_context"]]
    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    topics = {topic["id"]: topic for topic in registry["topics"]}
    logits, pair_count, elapsed = score_candidates(rows, topics, args.model, model_dir)
    report = analyze(rows, logits, dict(registry_version=registry["registry_version"],
                                       model=model_id, revision=revision,
                                       score_kind="logit" if args.model == "minilm" else "entailment_probability",
                                       pair_count=pair_count, cpu_seconds=elapsed))
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "scored_topics"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
