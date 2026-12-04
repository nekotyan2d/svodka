"""Prepare a deduplicated RSS corpus and propose topic phrases for human review."""
import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import ml.worker  # Also exposes locally installed Python dependencies.
from pymorphy3 import MorphAnalyzer

from ml.embeddings.encoder import EmbeddingEncoder

DATASETS = Path(__file__).resolve().parents[1] / "training" / "datasets"
CACHE = Path(__file__).resolve().parent / ".cache"
WORDS = re.compile(r"[A-Za-zА-Яа-яЁё]+(?:[-–][A-Za-zА-Яа-яЁё]+)*")
TRACKING = {"fbclid", "gclid", "yclid"}
ACRONYMS = {"ИИ", "ЦБ", "ВВП", "ММА", "НХЛ", "КХЛ", "LLM", "GPU", "AI", "IT", "API", "SSD"}
GENERIC = set("""
    год день время месяц число рубль доллар процент миллион миллиард цена новый первый следующий
    второй раз случай эксперт специалист исследователь учёный человек пользователь россия россиянин
    работа дело система процесс результат эффект способ пример аналог модель версия серия часть
    выпуск начало конец момент помощь условие оценка учёт база основа устройство интерес польза
    компания проект рынок страна область город уровень сторона метод сообщение новость причина
    мир москва данные статья информация ссылка запись источник настоящее автор материал команда
    использование решение проблема вопрос ответ место рамка размер вариант участник житель
    ситуация уровень действие явление возможность появление отличие причина тысяча сентябрь октябрь
    ноябрь декабрь минута секунда совет часть направление вывод срок форма половина встреча
    ученый глава развитие ребенок связь экран жизнь производство регион машина летие сотрудник
""".split())
NAME_TAGS = {"Name", "Surn", "Patr", "Geox"}


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def canonical_url(value):
    parts = urlsplit(value)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return None
    host = parts.hostname.lower().removeprefix("www.")
    query = [(key, val) for key, val in parse_qsl(parts.query, keep_blank_values=True)
             if not key.casefold().startswith("utm_") and key.casefold() not in TRACKING]
    return urlunsplit(("https", host, parts.path.rstrip("/"), urlencode(query), ""))


def normalized_title(value):
    return " ".join(re.findall(r"[^\W_]+", value.casefold().replace("ё", "е")))


def prepare_corpus(paths):
    articles = {}
    sources = {}
    for path in paths:
        count = 0
        for row in read_jsonl(path):
            title = (row.get("title") or "").strip()
            url = canonical_url(row.get("url") or "")
            if not url or not title or row.get("source") == "synthetic":
                continue
            count += 1
            source = urlsplit(url).hostname
            description = (row.get("description") or "").strip()[:600]
            article = articles.setdefault(url, dict(
                article_id="rss-" + hashlib.sha256(url.encode()).hexdigest()[:16],
                source=source, source_feed=row.get("source_feed"), url=url, title=title,
                description=description, published_at=row.get("published_at"),
                title_group=normalized_title(title)))
            if not article["description"]:
                article["description"] = description
            if not article["published_at"]:
                article["published_at"] = row.get("published_at")
            if row.get("source_feed"):
                article["source_feed"] = row["source_feed"]
        sources[path.name] = count
    corpus = list(articles.values())
    return corpus, sources


def utc_date(value):
    try:
        date = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None
    return date.replace(tzinfo=timezone.utc) if date.tzinfo is None else date.astimezone(timezone.utc)


class PhraseExtractor:
    def __init__(self, morph=None):
        self.morph = morph or MorphAnalyzer()
        self.parse = lru_cache(maxsize=50_000)(self._parse)

    def _parse(self, word):
        if word in ACRONYMS:
            return word, None
        if len(word) < 3 or not re.search(r"[а-яё]", word, re.I):
            return None, None
        form = self.morph.parse(word.casefold())[0]
        if form.tag.POS not in {"NOUN", "ADJF"} or NAME_TAGS & form.tag.grammemes:
            return None, None
        return form.normal_form.replace("ё", "е"), form

    def phrases(self, text):
        tokens = list(WORDS.finditer(text))
        parsed = [self.parse(token.group()) for token in tokens]
        phrases = set()
        for index, (lemma, head) in enumerate(parsed):
            if not lemma or lemma.casefold() in GENERIC:
                continue
            if head is None or head.tag.POS == "NOUN":
                if head is None or len(lemma) >= 5:
                    phrases.add(lemma)
            if head is None or head.tag.POS != "NOUN":
                continue
            singular = head.inflect({"nomn", "sing"}) is not None
            grammar = {"nomn", "sing" if singular else "plur"}
            if singular and head.tag.gender:
                grammar.add(head.tag.gender)
            left = index
            while left > max(index - 2, 0) and text[tokens[left - 1].end():tokens[left].start()].isspace():
                adjective = parsed[left - 1][1]
                if adjective is None or adjective.tag.POS != "ADJF" or parsed[left - 1][0] in GENERIC:
                    break
                left -= 1
                prefix = []
                for _, adj in parsed[left:index]:
                    form = adj.inflect(grammar)
                    prefix.append((form.word if form else adj.normal_form).replace("ё", "е"))
                phrases.add(" ".join([*prefix, lemma]))
            if index + 1 < len(tokens) and text[tokens[index].end():tokens[index + 1].start()].isspace():
                dependent, noun = parsed[index + 1]
                if noun and noun.tag.POS == "NOUN" and noun.tag.case == "gent" and dependent not in GENERIC:
                    genitive = noun.inflect({"gent", "sing"})
                    if genitive:
                        phrases.add(lemma + " " + genitive.word.replace("ё", "е"))
                elif dependent in ACRONYMS:
                    phrases.add(lemma + " " + dependent)
        return phrases


def rank_phrases(articles, limit, *, excluded=(), multiword_only=False):
    extractor = PhraseExtractor()
    evidence = defaultdict(dict)
    excluded = set(excluded)
    for row in articles:
        title_phrases = extractor.phrases(row["title"])
        for phrase in title_phrases | extractor.phrases(row["description"][:350]):
            if (multiword_only and " " not in phrase) or normalized_title(phrase) in excluded:
                continue
            occurrences = evidence[phrase]
            key = row["title_group"]
            in_title = phrase in title_phrases
            if key not in occurrences or (in_title and not occurrences[key][1]):
                occurrences[key] = (row, in_title)
    ranked = []
    for phrase, occurrences in evidence.items():
        rows = list(occurrences.values())
        sources = Counter(row["source"] for row, _ in rows)
        headlines = sum(in_title for _, in_title in rows)
        multiword = " " in phrase
        if len(rows) < (2 if multiword else 4) or len(sources) < 2:
            continue
        weight = (2 * headlines + len(rows)) * len(sources) ** 0.5
        if not multiword:
            weight *= 0.28
        examples = []
        for row, _ in sorted(rows, key=lambda x: (not x[1], sources[x[0]["source"]], x[0]["url"])):
            if row["source"] not in {example["source"] for example in examples}:
                examples.append({key: row[key] for key in ("article_id", "title", "source", "url")})
            if len(examples) == 4:
                break
        ranked.append(dict(phrase=phrase, unique_headlines=len(rows), source_count=len(sources),
                           headline_mentions=headlines, weight=round(weight, 4), examples=examples,
                           supporting_ids=sorted(row["article_id"] for row, _ in rows)))
    return sorted(ranked, key=lambda x: (-x["weight"], x["phrase"]))[:limit]


def group_phrases(candidates, threshold):
    if not candidates:
        return []
    encoder = EmbeddingEncoder()
    vectors = encoder.torch.cat([
        encoder.encode_passages([row["phrase"] for row in candidates[i:i + 32]], max_tokens=48)
        for i in range(0, len(candidates), 32)
    ])
    similarities = (vectors @ vectors.T).tolist()
    terms = [set(normalized_title(row["phrase"]).split()) for row in candidates]
    evidence = [set(row["supporting_ids"]) for row in candidates]
    used = set()
    groups = []
    for index, candidate in enumerate(candidates):
        if index in used:
            continue
        neighbors = []
        for i in range(index + 1, len(candidates)):
            if i in used or similarities[index][i] < threshold:
                continue
            shared = len(evidence[index] & evidence[i])
            multiword = len(terms[index]) > 1 and len(terms[i]) > 1
            if terms[index] & terms[i] or (multiword and shared >= 2
                                           and shared / len(evidence[index] | evidence[i]) >= 0.15):
                neighbors.append({"phrase": candidates[i]["phrase"], "cosine": round(similarities[index][i], 4),
                                  "shared_articles": shared, "index": i})
        neighbors = sorted(neighbors, key=lambda row: -row["cosine"])[:6]
        for neighbor in neighbors:
            used.add(neighbor.pop("index"))
        groups.append({"anchor": candidate["phrase"], "review_status": "unreviewed",
                       "neighbors": neighbors})
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", help="override the default archive inputs")
    parser.add_argument("--rss", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=CACHE / "bootstrap")
    parser.add_argument("--limit", type=int, default=250)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    archive_paths = args.input or [DATASETS / "audit-1000/sample.jsonl", *sorted(DATASETS.glob("*.jsonl"))]
    paths = [*archive_paths, *args.rss]
    articles, counts = prepare_corpus(paths)
    dates = sorted(date for row in articles if (date := utc_date(row["published_at"])))
    if len(dates) < 2:
        parser.error("at least two dated articles are required")
    latest = dates[-1]
    cutoff = dates[-math.ceil(len(dates) / 4)]
    holdout = {row["title_group"] for row in articles
               if (date := utc_date(row["published_at"])) and date >= cutoff}
    for row in articles:
        row["split"] = ("holdout" if row["title_group"] in holdout else
                        "undated" if utc_date(row["published_at"]) is None else "discovery")
    candidates = rank_phrases([row for row in articles if row["split"] == "discovery"], args.limit)
    groups = group_phrases(candidates, 0.89)
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "corpus.jsonl", articles)
    write_jsonl(args.output / "candidates.jsonl", candidates)
    write_jsonl(args.output / "groups.jsonl", groups)
    stats = dict(input_rows=counts, corpus_size=len(articles), splits=dict(Counter(row["split"] for row in articles)),
                 latest=latest.isoformat(), holdout_from=cutoff.isoformat(), source_count=len({r["source"] for r in articles}),
                 candidate_count=len(candidates), semantic_groups=sum(bool(g["neighbors"]) for g in groups))
    (args.output / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
