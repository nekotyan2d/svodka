"""Take one bounded snapshot of public RSS feeds for topic discovery."""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree

FEEDS = {
    "habr.com": "https://habr.com/ru/rss/news/",
    "ixbt.com": "https://www.ixbt.com/export/news.rss",
    "3dnews.ru": "https://3dnews.ru/news/rss/",
    "vc.ru": "https://vc.ru/rss/all",
    "lenta.ru": "https://lenta.ru/rss/news",
    "rbc.ru": "https://rssexport.rbc.ru/rbcnews/news/30/full.rss",
    "ria.ru": "https://ria.ru/export/rss2/archive/index.xml",
    "tass.ru": "https://tass.ru/rss/v2.xml",
    "interfax.ru": "https://www.interfax.ru/rss.asp",
    "kommersant.ru": "https://www.kommersant.ru/RSS/news.xml",
    "nplus1.ru": "https://nplus1.ru/rss",
    "championat.com": "https://www.championat.com/xml/rss_all.xml",
    "rg.ru": "https://rg.ru/xml/index.xml",
    "aif.ru": "https://aif.ru/rss/news.php",
    "mk.ru": "https://www.mk.ru/rss/index.xml",
}
MAX_BYTES = 5 * 1024 * 1024


class PlainText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def plain(text):
    parser = PlainText()
    parser.feed(text or "")
    parser.close()
    return " ".join(" ".join(parser.parts).split())


def publication_date(value):
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
    return parsed.astimezone(timezone.utc).isoformat() if parsed.tzinfo else None


def fetch(feed):
    source, endpoint = feed
    stats = {"source": source, "feed_url": endpoint}
    try:
        request = Request(endpoint, headers={"User-Agent": "Svodka RSS topic research"})
        with urlopen(request, timeout=12) as response:
            payload = response.read(MAX_BYTES + 1)
        if len(payload) > MAX_BYTES or re.search(rb"<!DOCTYPE", payload, re.I):
            raise ValueError("Oversized feed or a DTD declaration")
        document = ElementTree.fromstring(payload)
        rows = []
        for item in document.findall("./channel/item")[:100]:
            title = plain(item.findtext("title"))
            url = (item.findtext("link") or "").strip()
            if not title or urlsplit(url).scheme not in {"http", "https"} or not urlsplit(url).hostname:
                continue
            rows.append(dict(source=source, source_feed=endpoint, title=title, url=url,
                             description=plain(item.findtext("description"))[:600],
                             published_at=publication_date(item.findtext("pubDate") or "")))
        return rows, stats | {"items": len(rows)}
    except (OSError, ValueError, ElementTree.ParseError) as error:
        return [], stats | {"items": 0, "error": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(fetch, FEEDS.items()))
    with args.output.open("w", encoding="utf-8") as file:
        for rows, _ in results:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = [stats for _, stats in results]
    args.output.with_suffix(".sources.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
