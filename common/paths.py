"""Where things live. Every step reads and writes through these paths."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"            # organisers' files (never edited)
PROCESSED_DIR = REPO_ROOT / "data" / "processed"  # outputs of each step, read by the next
OUTPUTS_DIR = REPO_ROOT / "outputs"              # plots and large tables (git-ignored)
RESULTS_DIR = REPO_ROOT / "results"              # small summary tables (tracked in git)

TRAIN_CLEAN = PROCESSED_DIR / "train_clean.parquet"
ENV_INFO = PROCESSED_DIR / "env_info.parquet"
TEST_TEMPLATE = PROCESSED_DIR / "test_template.parquet"


def find_raw_file(pattern: str, raw_dir: Path = RAW_DIR, required: bool = True) -> Path | None:
    """Find a raw file by pattern anywhere under raw_dir (sub-folders allowed)."""
    matches = sorted(raw_dir.rglob(pattern))
    if matches:
        return matches[0]
    if required:
        raise FileNotFoundError(f"No file matching '{pattern}' under {raw_dir}")
    return None
