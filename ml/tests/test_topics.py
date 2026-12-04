import json
import tempfile
import unittest
from graphlib import CycleError
from pathlib import Path

from ml.topics.bootstrap import PhraseExtractor, canonical_url, normalized_title, prepare_corpus
from ml.topics.confirmation import accepted, dated_splits
from ml.topics.discovery import build_report
from ml.topics.evaluate import evaluate
from ml.topics.lexical import TopicMatcher
from ml.topics.rerank import cross_validated_predictions, select_threshold
from ml.topics.review import REGISTRY, load_registry


class TopicBootstrapTests(unittest.TestCase):
    def test_confirmation_abstains_or_promotes_only_one_candidate(self):
        row = dict(direct=["football"], candidates={"volleyball": (0.25,), "tennis": (0.75,)})
        model = dict(means=[0], scales=[1], weights=[1], bias=0, threshold=None)
        self.assertEqual(accepted(row, model), ["football"])
        self.assertEqual(accepted(row, {**model, "threshold": 0.8}), ["football"])
        self.assertEqual(accepted(row, {**model, "threshold": 0.2}), ["football", "tennis"])

    def test_confirmation_keeps_training_calibration_and_test_dates_separate(self):
        registry, _ = load_registry(REGISTRY)
        rows = [dict(article_id=split, split=split, published_at=f"2026-12-0{index}",
                     expected_topic_ids=[], insufficient_context=False)
                for index, split in enumerate(("train", "calibration", "test"), start=1)]
        self.assertEqual(dated_splits(rows, registry)["test"], [rows[2]])
        rows[2]["published_at"] = rows[1]["published_at"]
        with self.assertRaisesRegex(ValueError, "disjoint dates"):
            dated_splits(rows, registry)

    def test_word_forms_need_topic_context(self):
        registry, aliases = load_registry(REGISTRY)
        matcher = TopicMatcher(registry, aliases)
        self.assertIn("graphics-cards", matcher("Новый драйвер для видеокарт", ""))
        self.assertNotIn("smartphones", matcher("В смартфоне обвиняемого нашли улики", ""))
        self.assertNotIn("depression", matcher("Область перешагнула экономическую депрессию", ""))
        self.assertIn("university-admissions", matcher("Изменились правила приёма в вузы", ""))

    def test_sport_election_and_science_award_context(self):
        matcher = TopicMatcher(*load_registry(REGISTRY))
        cases = [
            ("tennis", "Результаты матчей US Open среди женщин", "", True),
            ("tennis", "Гольфист выиграл заключительный раунд US Open", "", False),
            ("tennis", "Чемпионка по настольному теннису выступила в школе", "", False),
            ("volleyball", "Сборная вышла в полуфинал", "Матч чемпионата Европы по волейболу завершился.", True),
            ("volleyball", "Две команды Суперлиги встретились в финале", "", False),
            ("political-elections", "ЦИК опубликовал итоги голосования", "", True),
            ("political-elections", "Началось голосование за лучшую игру года", "", False),
            ("scientific-awards", "Нобелевскую премию по физике присудили за изучение нейтрино", "", True),
            ("scientific-awards", "Нобелевскую премию по литературе получил новый автор", "", False),
        ]
        for topic, title, description, expected in cases:
            with self.subTest(topic=topic, title=title):
                self.assertEqual(topic in matcher(title, description), expected)

    def test_discovery_uses_unassigned_headlines_from_distinct_sources(self):
        publication = [
            ("one.example", "Открылась муниципальная ярмарка"),
            ("two.example", "Началась муниципальная ярмарка"),
            ("three.example", "Началась муниципальная ярмарка"),
            ("one.example", "Новая благотворительная ярмарка"),
            ("one.example", "Состоялась благотворительная ярмарка"),
            ("two.example", "Умные очки представили на молодежной ярмарке"),
        ]
        rows = [
            dict(article_id=str(i), source=source, url=f"https://{source}/{i}",
                 title=title, description="", title_group=normalized_title(title))
            for i, (source, title) in enumerate(publication)
        ]
        report = build_report(rows, *load_registry(REGISTRY), 10)
        candidates = {row["phrase"]: row for row in report["candidates"]}
        self.assertEqual(report["unassigned_count"], 5)
        self.assertEqual(candidates["муниципальная ярмарка"]["source_count"], 2)
        self.assertEqual(candidates["муниципальная ярмарка"]["unique_headlines"], 2)
        self.assertNotIn("благотворительная ярмарка", candidates)
        self.assertNotIn("умные очки", candidates)

    def test_phrase_normalization_keeps_agreement(self):
        extractor = PhraseExtractor()
        self.assertIn("президентские выборы", extractor.phrases("К президентским выборам"))
        self.assertIn("ключевая ставка", extractor.phrases("Изменения ключевой ставки"))

    def test_deduplication_preserves_query_and_numbers_in_titles(self):
        self.assertEqual(canonical_url("http://www.example.org/item/?id=2&utm_source=rss#news"),
                         "https://example.org/item?id=2")
        self.assertNotEqual(normalized_title("ЦБ снизил ставку до 10%"), normalized_title("ЦБ снизил ставку до 11%"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            rows = [
                {"title": "Ставка", "url": "https://example.org/item?utm_source=rss"},
                {"title": "Ставка", "url": "https://example.org/item", "description": "Уточнение"},
            ]
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            corpus, _ = prepare_corpus([path])
        self.assertEqual(len(corpus), 1)
        self.assertEqual(corpus[0]["description"], "Уточнение")

    def test_registry_rejects_a_hierarchy_cycle(self):
        registry, _ = load_registry(REGISTRY)
        registry["relations"].append({"from": "artificial-intelligence", "type": "IS_A", "to": "generative-ai"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "registry.json"
            path.write_text(json.dumps(registry), encoding="utf-8")
            with self.assertRaises(CycleError):
                load_registry(path)

    def test_evaluation_distinguishes_outside_registry_from_unknown_context(self):
        registry = {"registry_version": "test", "topics": [{"id": "metro"}, {"id": "astronomy"}]}
        common = dict(outside_registry=True, embedding_candidates=[{"topic_id": "astronomy", "cosine": 0.84}])
        rows = [
            dict(common, article_id="1", expected_topic_ids=["metro"], alias_candidates=["metro"],
                 insufficient_context=False),
            dict(common, article_id="2", expected_topic_ids=[], alias_candidates=[],
                 insufficient_context=False),
            dict(common, article_id="3", expected_topic_ids=[], alias_candidates=[],
                 insufficient_context=True),
        ]
        result = evaluate(rows, registry)
        self.assertEqual(result["scored_articles"], 2)
        self.assertEqual(result["assignment"]["aliases"]["correct"], 1)
        self.assertEqual(result["assignment"]["e5_top1"]["extra"], 2)
        self.assertEqual(result["assignment"]["e5_top1"]["spurious_articles"], 1)
        self.assertEqual(result["candidate_retrieval"]["aliases_plus_e5_top4"]["missed"], 0)

    def test_rerank_cutoff_respects_score_ties(self):
        examples = [(3.0, True), (2.0, True), (2.0, False)]
        self.assertEqual(select_threshold(examples), 3.0)
        self.assertIsNone(select_threshold([(2.0, True), (2.0, False)]))

    def test_rerank_holds_out_related_articles_together(self):
        rows = [
            dict(article_id="a", review_group="story", expected_topic_ids=["metro"], alias_candidates=[]),
            dict(article_id="b", review_group="story", expected_topic_ids=["metro"], alias_candidates=[]),
            dict(article_id="c", expected_topic_ids=[], alias_candidates=[]),
        ]
        predictions = cross_validated_predictions(rows, {"a": {"metro": 3.0}, "b": {"metro": 3.0},
                                                        "c": {"metro": 1.0}})
        self.assertEqual(predictions, {"a": (None, []), "b": (None, []), "c": (3.0, [])})

    def test_hierarchy_prunes_ancestors_even_without_lexical_rules(self):
        registry = {
            "registry_version": "test-v1",
            "topics": [
                {"id": "ai", "name": "Искусственный интеллект", "aliases": [], "description": "desc",
                 "category_keys": ["technology"]},
                {"id": "llm", "name": "Языковые модели", "aliases": [], "description": "desc",
                 "category_keys": ["technology"]},
            ],
            "relations": [{"from": "llm", "type": "IS_A", "to": "ai"}],
        }
        aliases = {"искусственный интеллект": "ai", "языковые модели": "llm"}
        matcher = TopicMatcher(registry, aliases)
        self.assertEqual(set(matcher("Искусственный интеллект и языковые модели", "")), {"llm"})
