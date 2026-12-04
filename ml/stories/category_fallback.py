"""Replay a category-level path through the topic graph without changing the worker."""

import argparse
import json
import re
from pathlib import Path

from ml.embeddings.encoder import EmbeddingEncoder
from ml.topics.bootstrap import normalized_title, read_jsonl, utc_date
from ml.topics.lexical import TopicMatcher
from ml.topics.review import REGISTRY, load_registry
from ml.worker.classifier import load_predictor
from ml.worker.entities import EVENT_WORDS, EntityExtractor
from ml.worker.paths import MODEL_DIR

from .claims import action_and_object, headline_claim
from .evaluate import counts, topic_compatibility
from .event_profile import article_profile, region_codes
from .matcher import conflicting_titles, event_match, figure_set, title_terms
from .precision_rules import named_airports, statement


DATA = Path(__file__).parent / "data"
CALIBRATION = ("fall", "holdout", "validation")
THRESHOLDS = (0.90, 0.92, 0.94, 0.96, 0.98)
QUANTITY = re.compile(r"\b\d+(?:[,.]\d+)?\s+(?:тыс|млн|млрд|трлн)\b", re.I)


def event_anchors(title, enrichment):
    named = {(entity["kind"], normalized_title(entity["normalized"])) for entity in enrichment["entities"]
             if entity["kind"] in {"person", "organization"}}
    city = {place["geonames_id"] for place in enrichment["locations"]
            if place["role"] == "event" and place["geonames_id"]
            and place.get("feature_code", "").startswith("PPL")}
    figures = figure_set(title) | {value.casefold().replace(",", ".") for value in QUANTITY.findall(title)}
    return {"entity": named, "event_city": city, "headline_figure": figures}


def load_samples(names):
    articles, groups = {}, {}
    seen = set()
    for name in names:
        pairs = list(read_jsonl(DATA / f"{name}_pairs.jsonl"))
        needed = {pair[key] for pair in pairs for key in ("left", "right")}
        if seen & needed:
            raise ValueError(f"{name} shares articles with another sample")
        seen.update(needed)
        articles.update((row["article_id"], row) for row in read_jsonl(DATA / f"{name}_articles.jsonl")
                        if row["article_id"] in needed)
        groups[name] = pairs
    return articles, groups


def extract_evidence(articles, *, include_actions=False, include_profiles=False, include_claims=False):
    keys = sorted(articles)
    rows = [articles[key] for key in keys]
    classify = load_predictor()
    categories = classify([{"title": row["title"], "description": row["description_excerpt"]} for row in rows])
    extract = EntityExtractor()
    regions = region_codes(extract.gazetteer) if include_profiles else {}
    enrichments = [extract(row["title"], row["description_excerpt"]) for row in rows]
    encoder = EmbeddingEncoder()
    embeddings = encoder.torch.cat([
        encoder.encode_passages([f"{row['title']}\n{row['description_excerpt']}" for row in rows[i:i + 16]])
        for i in range(0, len(rows), 16)
    ])
    registry, aliases = load_registry(REGISTRY)
    matcher = TopicMatcher(registry, aliases)
    hierarchy = {frozenset((link["from"], link["to"])) for link in registry["relations"] if link["type"] == "IS_A"}
    evidence = {}
    for key, row, labels, enrichment, vector in zip(keys, rows, categories, enrichments, embeddings, strict=True):
        headline, excerpt = row["title"], row["description_excerpt"]
        evidence[key] = dict(row, categories=set(labels), countries=set(enrichment["event_country_codes"]),
                             anchors=event_anchors(headline, enrichment), vector=vector,
                             topics=set(matcher(headline, excerpt)), terms=title_terms(f"{headline} {excerpt[:300]}"),
                             date=utc_date(row["published_at"]))
        if include_actions:
            evidence[key]["actions"] = set(extract.lemmas(headline.casefold())) & EVENT_WORDS
            evidence[key]["headline_airports"] = named_airports(headline, excerpt)
            evidence[key]["statement"] = statement(headline, enrichment["entities"])
        if include_profiles:
            evidence[key]["profile"] = article_profile(headline, excerpt, enrichment["locations"], regions)
        if include_claims:
            claim = headline_claim(headline, enrichment["entities"])
            evidence[key]["claim"] = claim
            evidence[key]["claim_fact"] = action_and_object(claim[1], extract.morph) if claim else None
    if include_claims:
        claimed = [row for row in evidence.values() if row["claim"]]
        for offset in range(0, len(claimed), 16):
            batch = claimed[offset:offset + 16]
            vectors = encoder.encode_passages([row["claim"][1] for row in batch], max_tokens=96)
            for row, vector in zip(batch, vectors, strict=True):
                row["claim_vector"] = vector
    return evidence, hierarchy


def pair_evidence(pair, left, right, hierarchy, *, include_features=False):
    similarity = float(left["vector"] @ right["vector"])
    topic = topic_compatibility(left["topics"], right["topics"], hierarchy)
    dates = left["date"], right["date"]
    window = all(dates) and abs((dates[0] - dates[1]).total_seconds()) <= 72 * 3600
    common = left["categories"] & right["categories"]
    graph = window and topic != "none"
    fallback = window and not graph and bool(common)
    match_args = (left["title"], right["title"], similarity)
    countries = (left["countries"], right["countries"])
    descriptions = dict(description=left["description_excerpt"], candidate_description=right["description_excerpt"])
    baseline = graph and event_match(*match_args, topic == "direct", *countries, **descriptions)
    strict = fallback and event_match(*match_args, False, *countries, **descriptions)
    anchors = sorted(kind for kind, values in left["anchors"].items() if values & right["anchors"][kind])
    shared = len(left["terms"] & right["terms"])
    conflict = (all(countries) and not countries[0] & countries[1]) or conflicting_titles(left["title"], right["title"])
    supported = fallback and bool(anchors) and shared >= 3 and shared / len(left["terms"] | right["terms"]) >= 0.17
    result = dict(pair, topic_relation=topic, shared_categories=sorted(common), shared_anchors=anchors,
                  cosine=similarity, graph_route=graph, category_route=graph or fallback, baseline=baseline,
                  strict=baseline or strict, supported=supported and not conflict)
    if include_features:
        left_title = title_terms(left["title"])
        right_title = title_terms(right["title"])
        left_entities = left["anchors"]["entity"]
        right_entities = right["anchors"]["entity"]
        left_cities = left["anchors"]["event_city"]
        right_cities = right["anchors"]["event_city"]
        result["learnable"] = fallback and not conflict
        result["features"] = (
            similarity,
            len(left_title & right_title) / max(1, len(left_title | right_title)),
            shared / max(1, len(left["terms"] | right["terms"])),
            len(left_entities & right_entities),
            bool(left_entities and right_entities and left_entities.isdisjoint(right_entities)),
            bool(left_cities & right_cities),
            bool(left_cities and right_cities and left_cities.isdisjoint(right_cities)),
            bool(left["anchors"]["headline_figure"] & right["anchors"]["headline_figure"]),
            len(left["actions"] & right["actions"]),
        )
    return result


def accepted_at(pair, threshold):
    return pair["baseline"] or (threshold is not None and pair["supported"] and pair["cosine"] >= threshold)


def choose_threshold(pairs):
    eligible = []
    for threshold in THRESHOLDS:
        added = [pair for pair in pairs if not pair["baseline"] and accepted_at(pair, threshold)]
        if added and all(pair["same_event"] for pair in added):
            eligible.append((len(added), threshold))
    return max(eligible)[1] if eligible else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="append", default=[], help="test sample stem; repeatable")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    tests = tuple(args.test or ["event_blind"])
    if len(set(tests)) != len(tests) or set(tests) & set(CALIBRATION):
        parser.error("test samples must be distinct from each other and from calibration")
    articles, groups = load_samples((*CALIBRATION, *tests))
    evidence, hierarchy = extract_evidence(articles)
    replays = {name: [pair_evidence(pair, evidence[pair["left"]], evidence[pair["right"]], hierarchy)
                      for pair in pairs] for name, pairs in groups.items()}
    calibration = [pair for name in CALIBRATION for pair in replays[name]]
    threshold = choose_threshold(calibration)
    config = json.loads((MODEL_DIR / "encoder.json").read_text(encoding="utf-8"))
    report = {"category_model": config["model_version"], "calibration_samples": CALIBRATION,
              "candidate_thresholds": THRESHOLDS, "anchor_threshold": threshold, "samples": {}}
    for name, pairs in {"calibration": calibration, **{name: replays[name] for name in tests}}.items():
        for pair in pairs:
            pair["anchor"] = accepted_at(pair, threshold)
        report["samples"][name] = {
            "pair_count": len(pairs),
            "positive_pairs": sum(pair["same_event"] for pair in pairs),
            **{field: counts(pairs, field) for field in ("graph_route", "category_route", "baseline", "strict", "anchor")},
            "pairs": pairs,
        }
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
