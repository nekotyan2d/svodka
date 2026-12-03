"""Build the worker's offline index from official GeoNames exports."""
import argparse
import gzip
import hashlib
import io
import json
import re
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

from .paths import ASSETS_DIR, GEONAMES_SNAPSHOT, PACKAGE_DIR

EXPORT = "https://download.geonames.org/export/dump/"
MIRROR = "https://huggingface.co/datasets/yuiseki/geonames/resolve/main/raw/20261001/"
ADMIN_FILES = ("admin1CodesASCII.txt", "admin2Codes.txt")
CYRILLIC = re.compile(r"[А-Яа-яЁё]")
OBSOLETE = {"PPLH", "PPLQ", "PPLW"}
ADMIN_LEVELS = {"ADM1", "ADM2"}
CITY_SEATS = {"PPLC", "PPLA", "PPLA2", "PPLA3", "PPLA4"}


def snapshot_id(file):
    return hashlib.file_digest(file, "sha256").hexdigest()[:12]


def load_places(source):
    places = {}
    for level, filename in enumerate(ADMIN_FILES, start=1):
        with (source / filename).open(encoding="utf-8") as file:
            for line in file:
                code, name, _, place_id = line.rstrip("\r\n").split("\t")
                places[int(place_id)] = [code.split(".")[0], code, f"ADM{level}", name, 0, []]

    with ZipFile(source / "allCountries.zip") as archive, archive.open("allCountries.txt") as payload:
        for line in io.TextIOWrapper(payload, encoding="utf-8"):
            fields = line.rstrip("\r\n").split("\t")
            place_id, name, _, aliases, _, _, feature_class, kind, country = fields[:9]
            if not country or (kind not in ADMIN_LEVELS and (feature_class != "P" or kind in OBSOLETE)):
                continue
            population = int(fields[14] or 0)
            if feature_class == "P" and country != "RU" and kind not in CITY_SEATS and population <= 500:
                continue
            hierarchy = [country, *fields[10:12]]
            code = ".".join(hierarchy[:2 if kind == "ADM1" else 3]).rstrip(".")
            russian_names = sorted({alias for alias in aliases.split(",") if CYRILLIC.search(alias)})
            places[int(place_id)] = [country, code, kind, name, population, russian_names]
    return places


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=PACKAGE_DIR / ".cache" / "geonames")
    download = parser.add_mutually_exclusive_group()
    download.add_argument("--download", action="store_true", help="download the current GeoNames exports")
    download.add_argument("--mirror", action="store_true", help="download the archived 2026-10-01 GeoNames exports")
    args = parser.parse_args()
    if args.download or args.mirror:
        args.source_dir.mkdir(parents=True, exist_ok=True)
        base_url = MIRROR if args.mirror else EXPORT
        for name in ("allCountries.zip", *ADMIN_FILES):
            print(f"Downloading {name}", flush=True)
            destination = args.source_dir / name
            with NamedTemporaryFile(dir=args.source_dir, delete=False) as temporary:
                partial = Path(temporary.name)
            try:
                with urlopen(base_url + name, timeout=30) as response, partial.open("wb") as file:
                    copyfileobj(response, file, length=1024 * 1024)
                    length = response.getheader("Content-Length")
                    if length and file.tell() != int(length):
                        raise ValueError(f"Incomplete download of {name}")
                partial.replace(destination)
            finally:
                partial.unlink(missing_ok=True)

    places = load_places(args.source_dir)
    if len(places) < 100_000:
        raise ValueError(f"Incomplete GeoNames export: {len(places)} places")
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=ASSETS_DIR, delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        with temp_path.open("wb") as target, gzip.GzipFile(filename="", fileobj=target, mode="wb", mtime=0) as zipped:
            for place_id, place in sorted(places.items()):
                row = json.dumps([place_id, *place], ensure_ascii=False, separators=(",", ":"))
                zipped.write((row + "\n").encode("utf-8"))
        temp_path.replace(GEONAMES_SNAPSHOT)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"{GEONAMES_SNAPSHOT}: {len(places):,} places")


if __name__ == "__main__":
    main()
