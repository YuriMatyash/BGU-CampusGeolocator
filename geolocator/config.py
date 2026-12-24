"""Project paths and environment variables.

Values are read from real environment variables first, then from a `.env`
file in the project root (see `.env.example`).
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"


def _load_env_file(path=ENV_FILE):
    """Minimal .env loader: KEY=VALUE lines, '#' comments, optional quotes."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)  # real env vars win


_load_env_file()


def _path_from_env(name, default):
    path = Path(os.environ.get(name) or default).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


DATASET_DRIVE_URL = os.environ.get("DATASET_DRIVE_URL", "")
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
DATASET_DIR = _path_from_env("DATASET_DIR", PROJECT_ROOT / "dataset")
RAW_DATASET_DIR = _path_from_env("RAW_DATASET_DIR", PROJECT_ROOT / "raw_dataset")
IMAGES_DIR = DATASET_DIR / "images"
GT_CSV = DATASET_DIR / "gt.csv"
GT_EXTENDED_CSV = DATASET_DIR / "gt_extended.csv"
SPLITS_CSV = PROJECT_ROOT / "splits.csv"
RUNS_DIR = PROJECT_ROOT / "runs"


def resolve_gt_csv(gt_csv=None):
    """Prefer gt_extended.csv when present alongside gt.csv, falling back to gt.csv."""
    path = Path(gt_csv) if gt_csv is not None else GT_CSV
    if path.name == "gt.csv":
        extended = path.with_name("gt_extended.csv")
        if extended.is_file():
            return extended
    return path
