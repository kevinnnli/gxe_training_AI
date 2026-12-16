"""Every organisers' file the pipeline knows, how to find it, and what it should contain.

Files are found by a case-insensitive name PATTERN anywhere under data/raw/ (sub-folders such as
Training_Data/ and Testing_Data/ are fine), so the organisers' names work as they are.
Expected counts come from the organisers' README (COMPETITION_DATA_README.docx).
"""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from pathlib import Path

from common.paths import RAW_DIR

IGNORED_NAMES = {".gitkeep", "readme.md"}


@dataclass(frozen=True)
class RawFile:
    key: str
    pattern: str
    description: str
    rows: int | None = None     # expected data rows
    envs: int | None = None     # expected unique Env
    hybrids: int | None = None  # expected unique Hybrid
    required: bool = False      # step 0 fails without it
    countable: bool = True      # small enough to count rows/Envs in step 0


RAW_FILES: list[RawFile] = [
    RawFile("trait", "*Training_Trait*", "plot yields 2014-2025", 203_185, 321, 6_203, required=True),
    RawFile("train_meta", "*Training_Meta*", "field info 2014-2025 (no planting date)", envs=320),
    RawFile("train_soil", "*Training_Soil*", "soil 2015-2025", envs=224),
    RawFile("train_weather_full", "*Training_Weather*full*", "daily weather, whole year", envs=317),
    RawFile("train_weather_seasons", "*Training_Weather*season*", "daily weather, season only", envs=317),
    RawFile("dna_numeric", "*Genotype*numeric*", "DNA, 2,425 SNPs (the one we use)", hybrids=6_277,
            required=True),
    RawFile("dna_vcf_2k", "*Genotype*2kSites.vcf", "DNA as VCF (not needed now)", countable=False),
    RawFile("dna_vcf_400k", "*Genotype*400kSites*", "DNA, 400k SNPs (not needed now)", countable=False),
    RawFile("train_ec", "*Training_EC*", "crop-model covariates 2014-2025", envs=285),
    RawFile("template", "*Submission_Template*", "2026 rows to predict", 9_489, 27, 489, required=True),
    RawFile("test_meta", "*Testing_Meta*", "field info 2026 (has planting date)", envs=27),
    RawFile("test_soil", "*Testing_Soil*", "soil 2026 (14 of 27 Envs)", envs=14),
    RawFile("test_weather_full", "*Testing_Weather*full*", "daily weather 2026, whole year", envs=27),
    RawFile("test_weather_seasons", "*Testing_Weather*season*", "daily weather 2026, season only", envs=27),
    RawFile("test_ec", "*Testing_EC*", "crop-model covariates 2026 (26 of 27)", envs=26),
]
BY_KEY = {f.key: f for f in RAW_FILES}


def all_raw_files(raw_dir: Path = RAW_DIR) -> list[Path]:
    """Every file under raw_dir (recursive), except README/.gitkeep."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return []
    return sorted(p for p in raw_dir.rglob("*") if p.is_file() and p.name.lower() not in IGNORED_NAMES)


def matches(f: RawFile, name: str) -> bool:
    return fnmatch.fnmatch(name.lower(), f.pattern.lower())


def find(key: str, raw_dir: Path = RAW_DIR, required: bool = False) -> Path | None:
    """Path of one registered file, or None. With several matches the first (sorted) wins."""
    f = BY_KEY[key]
    hits = [p for p in all_raw_files(raw_dir) if matches(f, p.name)]
    if not hits:
        if required:
            raise FileNotFoundError(f"No file matching '{f.pattern}' ({f.description}) under {raw_dir}")
        return None
    return hits[0]
