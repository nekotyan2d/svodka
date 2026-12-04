"""Extract comparable event facts and confirm them across a story's sources."""

import re
from collections import defaultdict

from ml.worker.entities import LOCATIVE

from .precision_rules import named_airports


FORECAST = re.compile(r"\b(?:погод\w*|синоптик\w*|прогнозир\w*|похолода\w*|потепле\w*|голол[её]д\w*)\b", re.I)
DAY = re.compile(
    r"\b([1-9]|[12]\d|3[01])\s+"
    r"(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\b", re.I
)
PROPOSAL = re.compile(r"\bпредложил[аи]?\b", re.I)
RESIGNATION = re.compile(r"\b(?:подал[аи]?|уш[её]л|ушл[аи]|уходит)\s+в\s+отставку\b", re.I)
AIRPORT_CITY = re.compile(r"\bаэропорт\w*\s+[«\"]?$", re.I)
FORECAST_TARGET = re.compile(r"\bнакро\w+\s*$", re.I)


def region_codes(gazetteer):
    regions = {}
    for places in gazetteer.places.values():
        for place in places:
            parts = place.code.split(".")
            if len(parts) >= 2 and parts[1] and parts[1] != "00":
                regions[place.id] = ".".join(parts[:2])
    return regions


def article_profile(title, description, locations, regions):
    facts = {}
    headline_locations = [place for place in locations if place["field"] == "title" and place["geonames_id"]]
    airports = named_airports(title, description)
    if airports:
        facts["airport"] = frozenset(airports)
    airport_cities = {place["geonames_id"] for place in headline_locations
                      if place.get("feature_code", "").startswith("PPL") and AIRPORT_CITY.search(title[:place["start"]])}
    if airport_cities:
        facts["airport_city"] = frozenset(airport_cities)
    acts = {kind for kind, pattern in (("proposal", PROPOSAL), ("resignation", RESIGNATION)) if pattern.search(title)}
    if len(acts) == 1:
        facts["public_action"] = frozenset(acts)
    is_forecast = FORECAST.search(title) or (DAY.search(title) and FORECAST.search(description[:160]))
    if is_forecast:
        places = [place for place in headline_locations if not title[:place["start"]].strip()
                  or LOCATIVE.search(title[:place["start"]]) or FORECAST_TARGET.search(title[:place["start"]])]
        for key, values in (
            ("forecast_region", {regions[place["geonames_id"]] for place in places if place["geonames_id"] in regions}),
            ("forecast_city", {place["geonames_id"] for place in places if place.get("feature_code", "").startswith("PPL")}),
            ("forecast_date", {f"{int(day)} {month.casefold()}" for day, month in DAY.findall(title)}),
        ):
            if values:
                facts[key] = frozenset(values)
    return facts


def conflict(left, right):
    return next((key for key, values in left.items() if key in right and values.isdisjoint(right[key])), None)


def confirmed_profile(members):
    supports = defaultdict(lambda: defaultdict(set))
    for article in members:
        for key, value in article["profile"].items():
            supports[key][value].add(article["source"])
    return {key: value for key, options in supports.items() if len(options) == 1
            for value, sources in options.items() if len(sources) >= 2}
