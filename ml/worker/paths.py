from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PACKAGE_DIR / "assets"
MODEL_DIR = ASSETS_DIR / "model"
GEONAMES_SNAPSHOT = ASSETS_DIR / "geonames.jsonl.gz"
