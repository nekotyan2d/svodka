import unittest

from ml.contradictions.checks import compare, extract_claims


class ContradictionTests(unittest.TestCase):
    def test_comparable_values_and_dates(self):
        first = "19 декабря 2026 года Банк России установил ключевую ставку на уровне 10%."
        second = first.replace("10%", "11%")
        claims = extract_claims("Банк России сообщил решение по ключевой ставке", first)
        self.assertEqual(compare(claims, extract_claims("", second))[0], "possible_conflict")
        self.assertEqual(compare(claims, extract_claims("", first.replace("10%", "10,0%")))[0], "consistent")
        self.assertEqual(compare(claims, extract_claims("", second.replace("19 декабря", "20 декабря")))[0],
                         "not_comparable")

    def test_forecast_and_unbound_number_are_insufficient(self):
        forecast = "Банк России может снизить 19 декабря 2026 года ключевую ставку до 10%."
        unbound = "Банк России 19 декабря 2026 года опубликовал доклад о ключевой ставке и росте прибыли на 10%."
        self.assertEqual(extract_claims("", forecast), {})
        self.assertEqual(extract_claims("", unbound), {})
