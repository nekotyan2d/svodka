import unittest

from ml.stories.matcher import event_match
from ml.stories.evaluate import topic_compatibility
from ml.stories.category_fallback import accepted_at, choose_threshold
from ml.stories.precision_rules import named_airports, object_conflict, statement
from ml.stories.train_event_match import simulate_stories, story_summary


class EventMatcherTests(unittest.TestCase):
    def test_explicit_airport_names_distinguish_operational_updates_in_one_city(self):
        sheremetyevo = named_airports("Шереметьево продолжает работать по расписанию", "")
        other = named_airports("Внуково принимает и отправляет рейсы", "")
        both = named_airports("Шереметьево и Внуково возобновили прием рейсов", "")
        self.assertEqual(named_airports("Жуковский отметил юбилей города", ""), set())
        self.assertEqual(object_conflict({"headline_airports": sheremetyevo, "statement": None},
                                         {"headline_airports": other, "statement": None}), "different_airports")
        self.assertIsNone(object_conflict({"headline_airports": sheremetyevo, "statement": None},
                                          {"headline_airports": both, "statement": None}))

    def test_statement_check_uses_the_speaker_before_the_action(self):
        appeal = "Петров призвал Конгресс прекратить расследование против Сидорова"
        report = "Глава Acme заявил, что не передавал документы"
        speakers = [
            {"field": "title", "kind": "person", "normalized": "Петров", "start": 0, "end": 6},
            {"field": "title", "kind": "person", "normalized": "Сидоров", "start": 55, "end": 63},
        ]
        organization = [{"field": "title", "kind": "organization", "normalized": "Acme", "start": 6, "end": 10}]
        first = {"headline_airports": set(), "statement": statement(appeal, speakers)}
        second = {"headline_airports": set(), "statement": statement(report, organization)}
        self.assertEqual(first["statement"], ("request", {"петров"}))
        self.assertEqual(second["statement"], ("testimony", {"acme"}))
        self.assertEqual(object_conflict(first, second), "different_statement_actors")
        self.assertIsNone(object_conflict(first, {"headline_airports": set(), "statement": ("testimony", {"петров"})}))

    def test_category_anchor_threshold_requires_gain_without_added_errors(self):
        baseline = dict(same_event=True, baseline=True, supported=False, cosine=0.89)
        missed = dict(same_event=True, baseline=False, supported=True, cosine=0.95)
        different = dict(same_event=False, baseline=False, supported=True, cosine=0.93)
        threshold = choose_threshold([baseline, missed, different])
        self.assertEqual(threshold, 0.94)
        self.assertTrue(accepted_at(missed, threshold))
        self.assertFalse(accepted_at(different, threshold))
        self.assertIsNone(choose_threshold([baseline, different]))

    def test_story_replay_requires_two_members_to_confirm_a_later_article(self):
        articles = {key: {"published_at": f"2026-12-03T0{i}:00:00+00:00"}
                    for i, key in enumerate(("a", "b", "c"))}
        pairs = [
            dict(left=a, right=b, category_route=True, learned=accepted, cosine=0.95)
            for a, b, accepted in (("a", "b", True), ("a", "c", False), ("b", "c", True))
        ]
        stories = simulate_stories(articles, pairs, "learned", "category_route")
        self.assertEqual(stories, [["a", "b"], ["c"]])
        report = story_summary(stories, {"a": "event-1", "b": "event-1", "c": "event-2"})
        self.assertEqual(report["true_positive"], 1)
        self.assertEqual(report["merged_stories"], 0)
        self.assertEqual(report["fragmented_events"], 0)

    def test_graph_gate_accepts_a_direct_hierarchy_neighbor(self):
        graph = {frozenset(("metro", "public-transport"))}
        self.assertEqual(topic_compatibility({"metro"}, {"metro"}, graph), "direct")
        self.assertEqual(topic_compatibility({"public-transport"}, {"metro"}, graph), "hierarchy")
        self.assertEqual(topic_compatibility({"football"}, {"metro"}, graph), "none")
        self.assertEqual(topic_compatibility(set(), {"metro"}, graph), "none")

    def test_graph_related_topics_need_stronger_event_evidence(self):
        headline = "Собянин рассказал об открытии метро в Химках"
        alternate = "Собянин назвал сроки открытия метро в Химках"
        self.assertTrue(event_match(headline, alternate, 0.88, True, ["RU"], ["RU"]))
        self.assertFalse(event_match(headline, alternate, 0.88, False, ["RU"], ["RU"]))
        self.assertFalse(event_match(headline, alternate, 0.99, True, ["RU"], ["BY"]))

    def test_different_rate_decisions_stay_apart(self):
        self.assertFalse(event_match("Центробанк снизил ключевую ставку до 10%",
                                     "Центробанк снизил ключевую ставку до 11%",
                                     0.99, True, [], []))

    def test_description_evidence_requires_a_direct_topic_and_high_similarity(self):
        headline = "Пассажиры получили новый маршрут"
        alternate = "Поезда начнут останавливаться у вокзала"
        snippet = "Мэрия подтвердила открытие новой пересадочной станции возле северного вокзала."
        snippets = dict(description=snippet, candidate_description=snippet)
        self.assertTrue(event_match(headline, alternate, 0.96, True, [], [], **snippets))
        self.assertFalse(event_match(headline, alternate, 0.93, True, [], [], **snippets))
        self.assertFalse(event_match(headline, alternate, 0.96, False, [], [], **snippets))
        self.assertFalse(event_match(headline + " 10%", alternate + " 11%",
                                     0.96, True, [], [], **snippets))

    def test_conflicting_airports_and_magnitudes_stay_apart(self):
        self.assertFalse(event_match("Аэропорт Нижнекамска приостановил работу",
                                     "Аэропорт Тамбова приостановил работу", 0.97, True, [], []))
        self.assertFalse(event_match("В Чечне произошло землетрясение магнитудой 3.0",
                                     "Землетрясение магнитудой 5,5 произошло у Северных Курил",
                                     0.97, True, [], []))
        self.assertTrue(event_match("В Чечне произошло землетрясение магнитудой 3.0",
                                    "В Чечне произошло землетрясение магнитудой 3",
                                    0.97, True, [], []))

    def test_shared_identifier_corroborates_similar_titles(self):
        headline = "Правительство утвердило правила работы базы IMEI в России"
        alternate = "В России утвердили государственную базу IMEI, телефонам ограничат доступ к сетям"
        self.assertTrue(event_match(headline, alternate, 0.88, True, [], []))
        self.assertFalse(event_match(headline, alternate.replace("IMEI", "ДАННЫХ"), 0.84, True, [], []))

    def test_explicit_milestones_distinguish_events_with_a_shared_topic(self):
        summaries = "US Open — 2026, женщины: результаты матчей "
        pairs = [
            (summaries + "4 сентября", summaries + "6 сентября"),
            ("Сборная Польши вышла в финал ЧЕ по волейболу",
             "Сборная Финляндии стала последним полуфиналистом ЧЕ по волейболу"),
            ("Болсонару хочет аннулировать результаты выборов президента в Бразилии",
             "Лула обошёл Болсонару на выборах президента в Бразилии"),
        ]
        for title, alternate in pairs:
            with self.subTest(title=title):
                self.assertFalse(event_match(title, alternate, 0.99, True, [], []))
                self.assertFalse(event_match(alternate, title, 0.99, True, [], []))
                self.assertTrue(event_match(title, title, 0.99, True, [], []))
