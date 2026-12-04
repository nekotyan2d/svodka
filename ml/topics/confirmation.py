"""Fit and evaluate a topic candidate classifier with dated calibration and test splits."""

import argparse
import json
import math
from pathlib import Path

from ml.embeddings.encoder import EmbeddingEncoder
from ml.embeddings.linear import decision_score, fit_binary

from .bootstrap import GENERIC, read_jsonl
from .evaluate import DATA, metrics
from .lexical import TopicMatcher
from .rerank import MODELS, score_text_pairs, select_threshold
from .review import REGISTRY, load_registry
from .service import pipeline_version


FEATURES = ("cosine", "gap_from_top", "rank", "title_name_overlap", "text_topic_overlap")
TOP_K = 6
MIN_CALIBRATION_CONFIRMATIONS = 3


class CandidateRanker:
    def __init__(self, registry, aliases, encoder, cross_encoders=()):
        self.encoder = encoder
        self.cross_encoders = cross_encoders
        self.matcher = TopicMatcher(registry, aliases)
        self.topics = registry["topics"]
        descriptions = [f"{topic['name']}. {topic['description']}" for topic in self.topics]
        self.queries = encoder.encode_queries(descriptions, max_tokens=96)
        self.names = [self.words(" ".join([topic["name"], *topic["aliases"]])) for topic in self.topics]
        self.vocabularies = [self.words(topic["description"]) | names
                             for topic, names in zip(self.topics, self.names, strict=True)]

    def words(self, text):
        return {word for word in self.matcher.normalize(text).split() if len(word) >= 4 and word not in GENERIC}

    def rank(self, rows):
        for offset in range(0, len(rows), 16):
            batch = rows[offset:offset + 16]
            texts = [f"{row['title']}\n{row['description_excerpt'][:350]}" for row in batch]
            similarities = (self.encoder.encode_passages(texts, max_tokens=112) @ self.queries.T).tolist()
            for row, text, scores in zip(batch, texts, similarities, strict=True):
                direct = self.matcher(row["title"], row["description_excerpt"])
                title_words, text_words = self.words(row["title"]), self.words(text)
                ordered = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:TOP_K]
                candidates = {}
                for rank, i in enumerate(ordered, start=1):
                    topic_id = self.topics[i]["id"]
                    if topic_id in direct:
                        continue
                    candidates[topic_id] = (
                        scores[i], scores[ordered[0]] - scores[i], rank,
                        len(self.names[i] & title_words) / max(1, len(self.names[i])),
                        len(self.vocabularies[i] & text_words) / max(1, len(self.vocabularies[i])),
                    )
                yield row | {"direct": sorted(direct), "candidates": candidates}

    def ranked(self, rows):
        ranked = list(self.rank(rows))
        if not self.cross_encoders:
            return ranked
        topics = {topic["id"]: topic for topic in self.topics}
        candidates = [(row, topic_id) for row in ranked for topic_id in row["candidates"]]
        for variant in self.cross_encoders:
            pairs = []
            for row, topic_id in candidates:
                article = f"{row['title']}\n{row['description_excerpt'][:350]}"
                topic = topics[topic_id]
                if variant == "nli":
                    pairs.append((article, f"Тема публикации — {topic['name']}."))
                else:
                    pairs.append((f"{topic['name']}. {topic['description']}", article))
            scores, _ = score_text_pairs(pairs, variant, MODELS[variant][2])
            for (row, topic_id), score in zip(candidates, scores, strict=True):
                row["candidates"][topic_id] += (score,)
        return ranked


def examples(rows):
    return [(features, topic_id in row["expected_topic_ids"]) for row in rows
            for topic_id, features in row["candidates"].items()]


def fit(rows, torch):
    features, targets = zip(*examples(rows), strict=True)
    return fit_binary(features, targets, torch)


def best_confirmation(candidates, model):
    return max(((topic_id, decision_score(values, model)) for topic_id, values in candidates.items()),
               key=lambda item: item[1], default=(None, -math.inf))


def accepted(row, model):
    topic, score = best_confirmation(row["candidates"], model)
    threshold = model["threshold"]
    return row["direct"] + ([topic] if topic and threshold is not None and score >= threshold else [])


def load_confirmation(path, registry):
    model = json.loads(path.read_text(encoding="utf-8"))
    expected_features = [*FEATURES, *model.get("cross_encoders", ())]
    if model["features"] != expected_features or model["pipeline_version"] != pipeline_version(registry):
        raise ValueError("Topic confirmation weights were trained for a different pipeline")
    return model


def dated_splits(rows, registry):
    sections = {name: [] for name in ("train", "calibration", "test")}
    ids = set()
    topics = {topic["id"] for topic in registry["topics"]}
    for row in rows:
        if row["article_id"] in ids or set(row["expected_topic_ids"]) - topics:
            raise ValueError(f"Repeated article or unknown topic: {row['article_id']}")
        ids.add(row["article_id"])
        if not row["insufficient_context"]:
            sections[row["split"]].append(row)
    dates = [[row["published_at"][:10] for row in section] for section in sections.values()]
    if not all(dates) or any(max(a) >= min(b) for a, b in zip(dates, dates[1:])):
        raise ValueError("Training, calibration and test must cover increasing, disjoint dates")
    return sections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=DATA / "confirmation_review.jsonl")
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--cross-encoder", action="append", choices=tuple(MODELS), default=[])
    args = parser.parse_args()
    registry, aliases = load_registry(args.registry)
    sections = dated_splits(read_jsonl(args.review), registry)
    encoder = EmbeddingEncoder()
    cross_encoders = list(dict.fromkeys(args.cross_encoder))
    ranker = CandidateRanker(registry, aliases, encoder, cross_encoders)
    all_ranked = ranker.ranked([row for rows in sections.values() for row in rows])
    ranked = {name: [row for row in all_ranked if row["split"] == name] for name in sections}
    model = fit(ranked["train"], encoder.torch)
    model["features"] = [*FEATURES, *cross_encoders]
    model["cross_encoders"] = cross_encoders
    model["pipeline_version"] = pipeline_version(registry)
    choices = [(score, topic in row["expected_topic_ids"]) for row in ranked["calibration"]
               for topic, score in (best_confirmation(row["candidates"], model),) if topic]
    threshold = select_threshold(choices, minimum_precision=0.90)
    if threshold is not None and sum(score >= threshold for score, _ in choices) < MIN_CALIBRATION_CONFIRMATIONS:
        threshold = None
    model["threshold"] = threshold
    report = {"registry_version": registry["registry_version"], "features": model["features"],
              "threshold": threshold, "splits": {}}
    for name, rows in ranked.items():
        report["splits"][name] = {
            "articles": len(rows),
            "dates": [min(row["published_at"][:10] for row in rows), max(row["published_at"][:10] for row in rows)],
            "expected_assignments": sum(len(row["expected_topic_ids"]) for row in rows),
            "lexical": metrics(rows, lambda row: row["direct"]),
            "candidate_recall": metrics(rows, lambda row: row["direct"] + list(row["candidates"]))["recall"],
            "with_confirmation": metrics(rows, lambda row: accepted(row, model)),
            "decisions": [{"article_id": row["article_id"], "expected": row["expected_topic_ids"],
                           "lexical": row["direct"], "with_confirmation": accepted(row, model)} for row in rows],
        }
    if args.model:
        args.model.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
