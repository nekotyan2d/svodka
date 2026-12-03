"""Scripts and data for training the Svodka classifier."""
import sys
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parent
DATASETS_DIR = TRAINING_DIR / "datasets"
CHECKPOINTS_DIR = TRAINING_DIR / "checkpoints"
RUNS_DIR = TRAINING_DIR / "runs"

local_dependencies = TRAINING_DIR / ".deps"
if local_dependencies.is_dir():
    sys.path.insert(0, str(local_dependencies))
