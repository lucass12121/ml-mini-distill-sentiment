import pathlib

# Paths
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT_ROOT / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

# Defaults
DEFAULT_DATASET = "sst2"  # "sst2" or "imdb"
DEFAULT_TEACHER = "bert-base-uncased"
SEED = 42
