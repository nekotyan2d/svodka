import unittest

from ml.stories.matcher import event_match
from ml.stories.evaluate import topic_compatibility
from ml.stories.category_fallback import accepted_at, choose_threshold
from ml.stories.claims import action_and_object, claim_fact_conflict, headline_claim
from ml.stories.event_profile import article_profile, confirmed_profile, conflict
from ml.stories.precision_rules import named_airports, object_conflict, statement
from ml.stories.train_event_match import simulate_stories, story_summary


class EventMatcherTests(unittest.TestCase):
    def test_action_and_object_separate_forecasts_and_preserve_paraphrases(self):
        from pymorphy3 import MorphAnalyzer

        morph = MorphAnalyzer()
        revenue = action_and_object("до 80% выручки Tesla будут приносить человекоподобные роботы", morph)
        paraphrase = action_and_object("роботам 80 процентов выручки Tesla", morph)
        vehicle = action_and_object("в будущем роботы смогут построить летающую машину каждому", morph)
        synonym = action_and_object("производитель обещает создать новый автомобиль", morph)
        self.assertEqual(revenue, ("financial_forecast", "business_metric", "выручка"))
        self.assertEqual(vehicle, ("artifact_creation", "vehicle", "машина"))
        self.assertEqual(synonym, ("artifact_creation", "vehicle", "автомобиль"))
        self.assertFalse(claim_fact_conflict(revenue, paraphrase))
        self.assertFalse(claim_fact_conflict(vehicle, synonym))
        self.assertTrue(claim_fact_conflict(revenue, vehicle))
        self.assertIsNone(action_and_object("компания рассказала о роботах и выручке", morph))
        self.assertFalse(claim_fact_conflict(revenue, None))

    def test_headline_claim_keeps_the_action_and_removes_attribution(self):
        speaker = [{"field": "title", "kind": "person", "text": "Ле Пен", "start": 0, "end": 6}]
        self.assertEqual(
            headline_claim("Ле Пен пообещала остановить финансирование Украины в случае победы на выборах", speaker),
            ("пен", "остановить финансирование Украины"),
        )
        self.assertEqual(
            headline_claim("Ле Пен при победе на выборах намерена призвать Зеленского к переговорам", speaker),
            ("пен", "намерена призвать Зеленского к переговорам"),
        )
        self.assertIsNone(headline_claim("В Париже пообещали рассмотреть предложение", []))

    def test_forecast_profile_uses_target_and_explicit_forecast_date(self):
        headline = "Минус 7 градусов прогнозируют в Коми 4 декабря"
        locations = [{"field": "title", "geonames_id": 1, "start": headline.index("Коми"),
                      "feature_code": "ADM1"}]
        profile = article_profile(headline, "", locations, {1: "RU.11"})
        self.assertEqual(profile, {"forecast_region": {"RU.11"}, "forecast_date": {"4 декабря"}})
        self.assertEqual(conflict(profile, {"forecast_region": {"RU.13"}}), "forecast_region")
        self.assertIsNone(conflict(profile, {"forecast_date": {"4 декабря"}}))
        combined = "Депутат предложил законопроект и подал в отставку"
        self.assertEqual(article_profile(combined, "", [], {}), {})

    def test_confirmed_profile_blocks_a_link_through_members_without_an_object(self):
        articles = {
            key: {"published_at": f"2026-12-03T0{i}:00:00+00:00", "source": key,
                  "profile": {"airport": frozenset({airport})} if airport else {}}
            for i, (key, airport) in enumerate((
                ("a", "шереметьево"), ("b", "шереметьево"), ("c", None),
                ("d", None), ("e", "внуково"),
            ))
        }
        pairs = [
            {"left": a, "right": b, "route": True, "accepted": b != "e" or a in {"c", "d"}, "cosine": 0.95}
            for i, a in enumerate(articles) for b in list(articles)[i + 1:]
        ]

        def compatible(key, members):
            profile = confirmed_profile(articles[member] for member in members)
            return conflict(articles[key]["profile"], profile) is None

        self.assertEqual(simulate_stories(articles, pairs, "accepted", "route"), [list(articles)])
        self.assertEqual(simulate_stories(articles, pairs, "accepted", "route", compatible),
                         [["a", "b", "c", "d"], ["e"]])
        self.assertEqual(confirmed_profile([articles["a"], articles["a"]]), {})
        self.assertEqual(confirmed_profile([articles["a"], articles["b"], articles["e"]]), {})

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
