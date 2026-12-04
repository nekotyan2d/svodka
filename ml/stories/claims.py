"""Extract the main assertion from a directly attributed headline."""

import re

from ml.topics.bootstrap import normalized_title


ATTRIBUTION = re.compile(
    r"(?P<attribution>:\s*|\b(?:счита(?:ет|ют)|заявил[аи]?|сообщил[аи]?|рассказал[аи]?|назвал[аи]?|"
    r"предсказал[аи]?|пообещал[аи]?|отверг(?:ла|ли)?|признал[аи]?|уверен[а]?)\b)|"
    r"(?P<predicate>\b(?:намерен[аы]?|остановит|прекратит|сократит|планирует)\b)", re.I
)
CONDITION = re.compile(r"\s+(?:в случае (?:победы|избрания)|при победе)\b.*$", re.I)
PERCENT = re.compile(r"\d+(?:[,.]\d+)?\s*(?:%|процент\w*\b)", re.I)
WORDS = re.compile(r"[^\W\d_]+")
METRICS = {"выручка", "доход", "прибыль", "оборот"}
FUNDING = {"финансирование", "помощь", "поддержка"}
FUNDING_ACTIONS = {"остановить", "прекратить", "сократить", "выделить", "увеличить"}
NEGOTIATION_ACTIONS = {"призвать", "начать", "возобновить", "предложить", "провести"}
BUILD_ACTIONS = {"построить", "создать", "изготовить", "разработать", "выпустить"}
ARTIFACT_KIND = {
    "автомобиль": "vehicle", "аэромобиль": "vehicle", "машина": "vehicle",
    "робот": "robot", "андроид": "robot", "гуманоид": "robot",
}


def headline_claim(title, entities):
    head = title.split(" // ", 1)[0]
    match = ATTRIBUTION.search(head)
    if not match:
        return None
    names = [normalized_title(entity["text"]).split() for entity in entities
             if entity["field"] == "title" and entity["kind"] == "person"
             and entity["end"] <= match.start() and entity["start"] <= 45]
    if not names or not names[-1]:
        return None
    start = match.start() if match.lastgroup == "predicate" else match.end()
    claim = CONDITION.sub("", head[start:]).lstrip(" ,:«\"")
    claim = re.sub(r"^что\s+", "", claim, flags=re.I)
    return (names[-1][-1], claim) if len(normalized_title(claim).split()) >= 3 else None


def action_and_object(text, morph):
    forms = [morph.parse(word)[0] for word in WORDS.findall(text.casefold())]
    words = {form.normal_form for form in forms}
    facts = set()
    if PERCENT.search(text) and words & METRICS:
        facts.add(("financial_forecast", "business_metric", " / ".join(sorted(words & METRICS))))
    if words & FUNDING_ACTIONS and ("финансирование" in words or ("финансовый" in words and words & FUNDING)):
        facts.add(("funding_decision", "funding", "финансирование"))
    if words & NEGOTIATION_ACTIONS and words & {"переговоры", "переговор"}:
        facts.add(("diplomatic_action", "negotiations", "переговоры"))
    for index, word in enumerate(forms):
        if word.normal_form not in BUILD_ACTIONS or word.tag.POS not in {"VERB", "INFN"}:
            continue
        for target in forms[index + 1:index + 5]:
            if target.tag.POS in {"VERB", "INFN", "CONJ"}:
                break
            if target.tag.POS == "NOUN":
                kind = ARTIFACT_KIND.get(target.normal_form)
                if kind and any(form.normal_form == target.normal_form and form.tag.case == "accs"
                                for form in morph.parse(target.word)):
                    facts.add(("artifact_creation", kind, target.normal_form))
                break
    return next(iter(facts)) if len(facts) == 1 else None


def claim_fact_conflict(left, right):
    return bool(left and right and left[:2] != right[:2])
