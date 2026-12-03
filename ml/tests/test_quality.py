import unittest

from ml.quality.scorer import QualityScorer


class QualityScorerTests(unittest.TestCase):
    scorer = QualityScorer()

    def test_informative_question_extreme_event_and_abbreviations(self):
        examples = (
            "Как получить налоговый вычет в 2026 году?",
            "Землетрясение магнитудой 7,1 произошло у берегов Японии",
            "МЧС и ГИБДД предупредили водителей об ограничениях",
        )
        for title in examples:
            with self.subTest(title=title):
                result = self.scorer(title, "")
                self.assertEqual(result["clickbait_score"], 0)
                self.assertEqual(result["sensationalism_score"], 0)

    def test_the_two_indicators_are_independent(self):
        clickbait = self.scorer("Пассажиры увидели вспышку. Вот что произошло дальше", "")
        self.assertGreater(clickbait["clickbait_score"], 0.5)
        self.assertEqual(clickbait["sensationalism_score"], 0)

        sensational = self.scorer("СЕНСАЦИОННОЕ ОТКРЫТИЕ УДИВИЛО УЧЁНЫХ!!!", "")
        self.assertEqual(sensational["clickbait_score"], 0)
        self.assertGreater(sensational["sensationalism_score"], 0.5)

    def test_weighting_deduplication_and_bounds(self):
        teaser = "Вы не поверите"
        title_only = self.scorer(teaser, "")
        description_only = self.scorer("", teaser)
        self.assertEqual(description_only["clickbait_score"] * 2, title_only["clickbait_score"])
        self.assertEqual(self.scorer(teaser, teaser), title_only)
        self.assertEqual(title_only["signals"], [{"id": "direct_teaser", "field": "title"}])
        self.assertEqual(self.scorer(teaser + ", вот что произошло", "")["clickbait_score"], 1.0)

    def test_generic_detail_teaser_only_counts_in_the_headline(self):
        headline = "Названы причины нестабильной работы домашнего Wi-Fi"
        self.assertEqual(self.scorer(headline, "")["clickbait_score"], 0.2)
        self.assertEqual(self.scorer(headline + ": помехи от соседних сетей", "")["clickbait_score"], 0)
        result = self.scorer("Раскрываем результаты замеров",
                             headline + ". Эта статья о том, что из этого вышло.")
        self.assertEqual(result["clickbait_score"], 0)
