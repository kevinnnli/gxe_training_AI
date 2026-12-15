"""Where things live. Every step reads and writes through these paths.

Scripts take --raw-dir / --out-dir (defaults below), so nothing is tied to one machine.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"              # organisers' files: read-only, never edited
PROCESSED_DIR = REPO_ROOT / "data" / "processed"  # outputs of each step, read by the next
OUTPUTS_DIR = REPO_ROOT / "outputs"               # plots and large tables (git-ignored)
RESULTS_DIR = REPO_ROOT / "results"               # small summary tables (tracked in git)
DOCS_DIR = REPO_ROOT / "docs"
DATA_REPORT = DOCS_DIR / "data_report.md"         # every data script writes a section here

# Outputs of steps 0-2. Later steps depend on these exact names.
MANIFEST = "manifest.json"
TEMPLATE_KEYS = "template_keys.parquet"
YIELD_CLEAN = "yield_clean.parquet"
ENV_TRIAL_INFO = "env_trial_info.parquet"
DNA_RAW01 = "dna_raw01.parquet"
DNA_STD = "dna_std.parquet"
DNA_SNP_INFO = "dna_snp_info.parquet"
ENV_META = "env_meta.parquet"
ENV_META_FULL = "env_meta_full.parquet"
ENV_SOIL = "env_soil.parquet"
WEATHER_DAILY = "weather_daily.parquet"
ENV_EC = "env_ec.parquet"
ENV_TABLE = "env_table.parquet"


def add_step_folder(name: str) -> None:
    """Numbered folders (01_loaders, ...) are not importable packages; put one on sys.path."""
    import sys
    p = str(REPO_ROOT / name)
    if p not in sys.path:
        sys.path.insert(0, p)
