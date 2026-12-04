"""Extract named mentions and conservative event geography from Russian RSS."""
import gzip
import json
import re
from collections import defaultdict
from importlib.metadata import distribution
from typing import NamedTuple

from babel import Locale
from geonamescache import GeonamesCache
from navec import Navec
from pymorphy3 import MorphAnalyzer
from razdel import sentenize, tokenize
from slovnet import NER

from .build_geonames import ADMIN_LEVELS, snapshot_id
from .paths import GEONAMES_SNAPSHOT

COUNTRY_ALIASES = {
    "РФ": "RU", "Российская Федерация": "RU", "Белоруссия": "BY", "Республика Беларусь": "BY",
    "США": "US", "Соединённые Штаты Америки": "US", "Соединённое Королевство": "GB",
    "КНР": "CN", "ОАЭ": "AE", "КНДР": "KP", "ФРГ": "DE", "Чехия": "CZ",
}
KINDS = {"PER": "person", "ORG": "organization", "LOC": "location"}
LOCATIVE = re.compile(
    r"(?:^|\W)(?:в|во|на|под|около|возле)\s+"
    r"(?:(?P<rural>пос[её]л(?:ке|ок|ка|ку|ком)|сел[оеау]|селом|деревн\w*|станиц\w*|аул\w*)\s+"
    r"|город(?:е|а|у|ом)?\s+)?[«\"(]*$",
    re.I,
)
TOPIC = re.compile(r"(?:ситуаци\w*|обстановк\w*|событи\w*|интерес\w*)\s*$", re.I)
EVENT_WORDS = set("""
    произойти начаться пройти проходить состояться случиться прогреметь вспыхнуть
    открыться закрыться открыть закрыть заработать запустить построить провести
    найти обнаружить задержать арестовать эвакуировать сгореть обрушиться столкнуться
    пострадать погибнуть атаковать ударить отключить восстановить завершиться
    победить выиграть проголосовать собраться выступить принять встретиться
    заблокировать перекрыть отменить объявить ввести вырасти снизиться
    пожар взрыв авария наводнение землетрясение матч выставка фестиваль концерт
    забастовка митинг голосование заседание переговоры обрушение отключение открытие дтп
""".split())
REPORTING_WORDS = {"заявить", "сообщить", "рассказать", "пояснить", "объяснить", "прокомментировать"}
ADMIN_NOUNS = {"область", "край", "район", "округ", "республика"}


def key(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold().replace("ё", "е")))


class Place(NamedTuple):
    id: int
    country: str
    code: str
    kind: str
    name: str
    population: int


class Gazetteer:
    def __init__(self, path=GEONAMES_SNAPSHOT):
        source = GeonamesCache()
        countries = source.get_countries()
        names = Locale.parse("ru").territories
        self.countries = {
            key(alias): (entry["geonameid"], code, names[code] if code in names else entry["name"])
            for code, entry in countries.items()
            for alias in (entry["name"], names.get(code, entry["name"]))
        }
        for alias, code in COUNTRY_ALIASES.items():
            self.countries[key(alias)] = (countries[code]["geonameid"], code, names[code])
        self.places = defaultdict(list)
        with path.open("rb") as snapshot:
            self.snapshot_id = snapshot_id(snapshot)
            snapshot.seek(0)
            with gzip.open(snapshot, "rt", encoding="utf-8") as file:
                for line in file:
                    *fields, aliases = json.loads(line)
                    place = Place(*fields)
                    for alias in {key(value) for value in (place.name, *aliases)} - {""}:
                        self.places[alias].append(place)

    def qualified_options(self, options, following):
        qualifier = re.match(r"^\s*(?:\(([^()]+)\)|,\s*([^,.!?]+)(?:[,.!?]|$))", following)
        if not qualifier:
            return options
        name = key(qualifier[1] or qualifier[2])
        country = self.countries.get(name)
        if country:
            return [place for place in options if place.country == country[1]]
        regions = {place.code for place in self.places.get(name, ()) if place.kind in ADMIN_LEVELS}
        if len(regions) == 1:
            region, = regions
            return [place for place in options if place.code == region or place.code.startswith(region + ".")]
        return options

    def resolve(self, text, normalized, following, rural=False):
        for name in dict.fromkeys((key(text), key(normalized))):
            if name in self.countries:
                place_id, code, canonical = self.countries[name]
                return dict(geonames_id=place_id, country_code=code, name=canonical,
                            resolution="resolved")
            options = self.places.get(name, ())
            if not options:
                continue
            options = self.qualified_options(options, following)
            if not options:
                break
            if rural:
                options = [place for place in options if place.kind.startswith("PPL") and place.kind != "PPLC"]
                if not options:
                    break
            else:
                capitals = [place for place in options if place.kind == "PPLC"]
                if len(capitals) == 1:
                    capital = capitals[0]
                    # Preserve conflicts with sizable towns, including other countries' capitals.
                    if all(place == capital or place.kind == "PPL" and 0 <= place.population <= 500
                           or place.country == capital.country and place.kind in ADMIN_LEVELS
                           for place in options):
                        options = capitals
            if len(options) == 1:
                place = options[0]
                return dict(geonames_id=place.id, country_code=place.country, name=place.name,
                            resolution="resolved", feature_code=place.kind)
            codes = {option.country for option in options}
            return dict(geonames_id=None, country_code=next(iter(codes)) if len(codes) == 1 else None,
                        name=normalized, resolution="ambiguous")
        return dict(geonames_id=None, country_code=None, name=normalized, resolution="unknown")


class EntityExtractor:
    def __init__(self):
        data = distribution("natasha").locate_file("natasha/data")
        self.ner = NER.load(data / "model/slovnet_ner_news_v1.tar")
        self.ner.navec(Navec.load(data / "emb/navec_news_v1_1B_250K_300d_100q.tar"))
        self.morph = MorphAnalyzer()
        self.gazetteer = Gazetteer()

    def normalize(self, text, location=False):
        words = []
        cursor = 0
        tokens = list(tokenize(text))
        admin_gender = None
        if location and len(tokens) > 1:
            head = self.morph.parse(tokens[-1].text)[0]
            if head.normal_form in ADMIN_NOUNS:
                admin_gender = head.tag.gender
        def inflect_word(word):
            if word.isupper():
                return word
            form = self.morph.parse(word)[0]
            grammemes = {"nomn"}
            if admin_gender and form.tag.POS == "ADJF":
                grammemes.update((admin_gender, "sing"))
            nominative = form.inflect(grammemes)
            value = nominative.word if nominative else form.normal_form
            return value.capitalize() if word[0].isupper() else value

        for token in tokens:
            words.append(text[cursor:token.start])
            original = token.text
            if re.fullmatch(r"[А-Яа-яЁё]+", original):
                words.append(inflect_word(original))
            elif re.fullmatch(r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)+", original):
                raw_parts = original.split("-")
                parts = []
                for idx, part in enumerate(raw_parts):
                    after_preposition = idx > 0 and raw_parts[idx - 1].islower() and len(raw_parts[idx - 1]) <= 3
                    if (part.islower() and len(part) <= 3) or after_preposition:
                        parts.append(part)
                    else:
                        parts.append(inflect_word(part))
                words.append("-".join(parts))
            else:
                words.append(original)
            cursor = token.stop
        words.append(text[cursor:])
        return "".join(words)

    def lemmas(self, text):
        return [self.morph.parse(token.text)[0].normal_form for token in tokenize(text)
                if token.text.isalpha()]

    def is_event_place(self, before, after, locative):
        if not locative or TOPIC.search(before[:locative.start()].rstrip()):
            return False
        left = self.lemmas(before[-110:])
        right = self.lemmas(after[:110])
        # A leading place followed by an attribution is often the source of the report.
        if REPORTING_WORDS.intersection(right[:3]):
            return False
        return bool(EVENT_WORDS.intersection(left + right))

    def __call__(self, title, description):
        entities, places, countries = [], [], set()
        for field, text in (("title", title), ("description", description)):
            if not text.strip():
                continue
            sentences = list(sentenize(text))
            sentence_index = 0
            for span in self.ner(text).spans:
                kind = KINDS.get(span.type)
                if kind is None:
                    continue
                surface = text[span.start:span.stop]
                normalized = self.normalize(surface, location=kind == "location")
                entity = dict(field=field, start=span.start, end=span.stop, kind=kind,
                              text=surface, normalized=normalized)
                entities.append(entity)
                if kind != "location":
                    continue
                while sentence_index + 1 < len(sentences) and sentences[sentence_index].stop <= span.start:
                    sentence_index += 1
                sentence = sentences[sentence_index]
                before, after = text[sentence.start:span.start], text[span.stop:sentence.stop]
                locative = LOCATIVE.search(before)
                rural = bool(locative and locative["rural"])
                place = self.gazetteer.resolve(surface, normalized, after, rural)
                role = "event" if self.is_event_place(before, after, locative) else "mention"
                if role == "event" and place["country_code"]:
                    countries.add(place["country_code"])
                places.append(dict(field=field, start=span.start, end=span.stop, role=role, **place))
        return dict(entities=entities, locations=places, event_country_codes=sorted(countries))
