import re
from decimal import Decimal

from ml.topics.bootstrap import normalized_title

TOKEN = re.compile(r"[^\W\d_]+")
RATE_OR_SCORE = re.compile(r"\b\d+(?:[,.]\d+)?\s*%|\b\d+\s*:\s*\d+\b")
NAMED_IDENTIFIER = re.compile(r"\b([А-Яа-яЁё]{3,})\s+([A-Z][A-Z0-9]{2,9})\b")
EARTHQUAKE_MAGNITUDE = re.compile(r"\bмагнитуд\w*\s+(\d+(?:[,.]\d+)?)", re.I)
NAMED_AIRPORT = re.compile(r"\b[Аа]эропорт[а-яё]*\s+[«\"]?([А-ЯЁ][а-яё]{3,})")
DAILY_MATCH_RESULTS = re.compile(
    r"\bрезультат\w*\s+матч\w*\s+(\d{1,2})\s+"
    r"(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\b", re.I
)
ADVANCED_ROUND = re.compile(
    r"\b(?:выш\w+\s+в\s+|стал\w*\s+(?:последн\w+\s+)?)(полуфинал|финал)(?:ист\w*)?\b", re.I
)
ELECTION = re.compile(r"\bвыбор(?:ы|ов|ах|ам|ами)\b", re.I)
RESULT_CHALLENGE = re.compile(r"\b(?:аннулир|оспор|отмен)\w+\s+(?:результат|итог)\w*\b", re.I)
RESULT_WINNER = re.compile(r"\b(?:победил|выиграл|обош[её]л)\w*\b", re.I)
STOP_WORDS = {"котор", "стать", "будет", "свой", "после", "среди", "также", "между", "может", "около"}


def title_terms(title):
    return {word[:5] for word in TOKEN.findall(normalized_title(title))
            if len(word) >= 5 and word[:5] not in STOP_WORDS}


def figure_set(title):
    return {re.sub(r"\s+", "", value).replace(",", ".") for value in RATE_OR_SCORE.findall(title)}


def identifiers(title):
    return {(name.casefold()[:3], identifier) for name, identifier in NAMED_IDENTIFIER.findall(title)}


def conflicting_milestones(title, candidate_title):
    a, b = title.casefold(), candidate_title.casefold()
    for pattern in (DAILY_MATCH_RESULTS, ADVANCED_ROUND):
        left, right = set(pattern.findall(a)), set(pattern.findall(b))
        if left and right and left.isdisjoint(right):
            return True
    if ELECTION.search(a) and ELECTION.search(b):
        for challenge, result in ((a, b), (b, a)):
            if (RESULT_CHALLENGE.search(challenge)
                    and RESULT_WINNER.search(result) and not RESULT_CHALLENGE.search(result)):
                return True
    return False


def conflicting_titles(title, candidate_title):
    own_numbers, candidate_numbers = figure_set(title), figure_set(candidate_title)
    if own_numbers and candidate_numbers and not own_numbers & candidate_numbers:
        return True
    own_magnitudes = {Decimal(value.replace(",", ".")) for value in EARTHQUAKE_MAGNITUDE.findall(title)}
    other_magnitudes = {Decimal(value.replace(",", ".")) for value in EARTHQUAKE_MAGNITUDE.findall(candidate_title)}
    if own_magnitudes and other_magnitudes and own_magnitudes.isdisjoint(other_magnitudes):
        return True
    own_airports = {value.casefold()[:5] for value in NAMED_AIRPORT.findall(title)}
    other_airports = {value.casefold()[:5] for value in NAMED_AIRPORT.findall(candidate_title)}
    if own_airports and other_airports and own_airports.isdisjoint(other_airports):
        return True
    return conflicting_milestones(title, candidate_title)


def event_match(title, candidate_title, similarity, direct_topic, country_codes, candidate_codes,
                *, description="", candidate_description=""):
    if country_codes and candidate_codes and not set(country_codes) & set(candidate_codes):
        return False
    if conflicting_titles(title, candidate_title):
        return False
    own, other = title_terms(title), title_terms(candidate_title)
    shared = len(own & other)
    overlap = shared / max(1, len(own | other))
    minimum_similarity, minimum_overlap = (0.86, 0.25) if direct_topic else (0.90, 0.32)
    if direct_topic and identifiers(title) & identifiers(candidate_title):
        minimum_overlap = 0.12
    if shared >= 2 and similarity >= minimum_similarity and overlap >= minimum_overlap:
        return True
    if not (direct_topic and similarity >= 0.94 and description and candidate_description):
        return False
    own = title_terms(f"{title} {description[:300]}")
    other = title_terms(f"{candidate_title} {candidate_description[:300]}")
    shared = len(own & other)
    return shared >= 7 and shared / len(own | other) >= 0.30
