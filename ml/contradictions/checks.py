import re
from datetime import date
from decimal import Decimal
from itertools import chain

import ml.worker
from razdel import sentenize

MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
RUSSIAN_DATE = re.compile(r"\b(\d{1,2}) (" + "|".join(MONTHS) + r") (20\d{2})\b", re.I)
RUSSIA = re.compile(r"\b(?:банк[аеоуом]* россии|цб рф|росси[ия]|российск\w*)\b", re.I)
UNCERTAIN = re.compile(r"\b(?:не|может|могут|мог\w*|прогноз\w*|ожида\w*|предлаг\w*|планиру\w*)\b", re.I)
METRIC = {
    "key_rate": re.compile(r"\bключев\w* ставк\w*\b", re.I),
    "annual_inflation": re.compile(r"\bгодов\w* инфляци\w*\b", re.I),
}
PERCENT = re.compile(r"\b(\d+(?:[,.]\d+)?)\s*%")
BOUND_VALUE = re.compile(
    r"^(?:\s*[:—–]|\s+(?:до|на уровне|равн\w*|составил\w*"
    r"|выросл\w* до|снизил\w* до|установлен\w* на уровне))"
    r"\s*(\d+(?:[,.]\d+)?)\s*%", re.I
)


def extract_claims(title, description):
    claims = {}
    ambiguous = set()
    for row in chain(sentenize(title), sentenize(description)):
        sentence = " ".join(row.text.split())
        dates = list(RUSSIAN_DATE.finditer(sentence))
        values = PERCENT.findall(sentence)
        if len(dates) != 1 or len(values) != 1 or UNCERTAIN.search(sentence) or not RUSSIA.search(sentence):
            continue
        match = dates[0]
        try:
            day = date(int(match[3]), MONTHS.index(match[2].lower()) + 1, int(match[1]))
        except ValueError:
            continue
        metrics = [(kind, found) for kind, pattern in METRIC.items() if (found := pattern.search(sentence))]
        if len(metrics) != 1:
            continue
        kind, found = metrics[0]
        bound = BOUND_VALUE.match(sentence[found.end():])
        if not bound:
            continue
        key = (kind, day)
        value = Decimal(bound[1].replace(",", "."))
        if key in claims and claims[key][0] != value:
            ambiguous.add(key)
        claims[key] = (value, sentence[:360])
    return {key: claim for key, claim in claims.items() if key not in ambiguous}


def compare(left, right):
    if not left or not right:
        return "insufficient", None, None
    shared = sorted(left.keys() & right.keys())
    if not shared:
        return "not_comparable", None, None
    conflict = next((key for key in shared if left[key][0] != right[key][0]), None)
    if conflict:
        return "possible_conflict", left[conflict][1], right[conflict][1]
    return "consistent", left[shared[0]][1], right[shared[0]][1]
