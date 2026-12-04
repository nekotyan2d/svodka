"""Conservative headline checks for the experimental category fallback."""

import re

from ml.topics.bootstrap import normalized_title


AIRPORTS = re.compile(r"\b(шереметьево|внуково|домодедово|пулково|жуковский)\b", re.I)
FLIGHT_CONTEXT = re.compile(
    r"\b(?:аэропорт\w*|авиагаван\w*|рейс\w*|вылет\w*|посадк\w*|"
    r"приём\w*|прием\w*|возобнов\w*|огранич\w*|приостанавлива\w*)\b|по расписанию", re.I
)
SPEECH_ACT = re.compile(
    r"\b(?:(?P<request>призвал\w*|попросил\w*|потребовал\w*)|"
    r"(?P<testimony>отверг\w*|опроверг\w*|отрицал\w*|признал\w*)|"
    r"(?P<report>заявил\w*|сообщил\w*|рассказал\w*))\b", re.I
)
REPRESENTATIVE_TITLE = re.compile(r"\b(?:глава|гендиректор|директор|руководитель|представитель)\s*$", re.I)


def named_airports(title, description):
    if not FLIGHT_CONTEXT.search(f"{title} {description[:160]}"):
        return set()
    return {match.casefold() for match in AIRPORTS.findall(title)}


def statement(title, entities):
    act = SPEECH_ACT.search(title)
    if act is None:
        return None
    kind = act.lastgroup
    if kind == "report":
        if not re.match(r"[ ,:«\"]{0,6}(?:что\s+)?не\s", title[act.end():], re.I):
            return None
        kind = "testimony"
    speakers = set()
    for entity in entities:
        if entity["field"] != "title" or entity["end"] > act.start():
            continue
        if entity["kind"] == "person":
            tokens = normalized_title(entity["normalized"]).split()
            if tokens:
                speakers.add(tokens[-1])
        elif entity["kind"] == "organization" and REPRESENTATIVE_TITLE.search(title[:entity["start"]]):
            speakers.add(normalized_title(entity["normalized"]))
    return (kind, speakers) if speakers else None


def object_conflict(left, right):
    a, b = left["headline_airports"], right["headline_airports"]
    if a and b and a.isdisjoint(b):
        return "different_airports"
    a, b = left["statement"], right["statement"]
    if a and b and {a[0], b[0]} == {"request", "testimony"} and a[1].isdisjoint(b[1]):
        return "different_statement_actors"
    return None
