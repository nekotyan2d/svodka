import re
import unicodedata

VERSION = "quality-ru-rss-rules-v1"

CLICKBAIT_RULES = {
    "direct_teaser": re.compile(
        r"\b(?:вы не поверите|вы (?:будете|точно будете) в шоке|ответ вас удивит"
        r"|это (?:вас удивит|изменит вашу жизнь)|никто не ожидал такого)\b"
    ),
    "withheld_outcome": re.compile(
        r"\b(?:что (?:произошло|случилось|было) дальше|вот что (?:произошло|случилось|оказалось)"
        r"|вот чем (?:вс[её] закончилось|это закончилось))\b"
    ),
    "secret_promise": re.compile(
        r"\b(?:вам (?:этого )?не расскажут|врачи скрывают|секрет,? о котором молчат"
        r"|один простой трюк|до этого додумались единицы)\b"
    ),
}
WITHHELD_DETAIL = re.compile(
    r"\b(?:назва(?:л[аи]?|н[аы]) (?:\w+ )?причин[уы]"
    r"|признал(?:ся|ась|ись),? что (?:его|е[её]|их) (?:восхищает|удивляет|поразило))\b"
)

SENSATIONAL_RULES = {
    "shock_language": re.compile(r"\b(?:шокирующ\w*|поверг\w* в шок|весь мир в шоке|шок[- ]контент)\b"),
    "dramatic_language": re.compile(
        r"\b(?:сенсационн\w*|скандальн\w*|умопомрачительн\w*|ошеломительн\w*"
        r"|невероятн\w*|оглушительн\w*|невообразим\w*)\b"
    ),
    "repeated_punctuation": re.compile(r"(?:[!?]\s*){2,}"),
}
WORDS = re.compile(r"[^\W\d_]+")
WEIGHTS = {
    "direct_teaser": 0.65,
    "withheld_outcome": 0.55,
    "secret_promise": 0.50,
    "withheld_detail": 0.20,
    "shock_language": 0.45,
    "dramatic_language": 0.35,
    "repeated_punctuation": 0.25,
    "uppercase_headline": 0.25,
}


class QualityScorer:
    version = VERSION

    def __call__(self, title, description):
        scores = {"clickbait_score": 0.0, "sensationalism_score": 0.0}
        signals = []
        seen = set()
        for field, raw, multiplier in (("title", title, 1.0), ("description", description, 0.5)):
            text = " ".join(unicodedata.normalize("NFKC", raw).split())
            lowered = text.casefold()
            matches = {
                "clickbait_score": [key for key, pattern in CLICKBAIT_RULES.items() if pattern.search(lowered)],
                "sensationalism_score": [key for key, pattern in SENSATIONAL_RULES.items() if pattern.search(lowered)],
            }
            if field == "title":
                detail = WITHHELD_DETAIL.search(lowered)
                if detail and not re.search(r":|\s[—–]\s", lowered[detail.end():]):
                    matches["clickbait_score"].append("withheld_detail")
                words = [word for word in WORDS.findall(text) if len(word) >= 3]
                if len(words) >= 4 and sum(word.isupper() for word in words) / len(words) >= 0.75:
                    matches["sensationalism_score"].append("uppercase_headline")
            for score, keys in matches.items():
                for key in keys:
                    if key not in seen:
                        seen.add(key)
                        scores[score] += WEIGHTS[key] * multiplier
                        signals.append({"id": key, "field": field})
        return {key: round(min(1.0, value), 4) for key, value in scores.items()} | {"signals": signals}
