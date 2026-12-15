"""Every raw data file the pipeline knows about, and the one place that reads them.

Used by 00_data_loader (to import and check the files) and by every later step (to load them).
Each file is found by a name PATTERN, so organisers' file names and sub-folders work as-is.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from common.names import canonical_hybrid
from common.paths import RAW_DIR, find_raw_file


@dataclass(frozen=True)
class RawFile:
    key: str
    pattern: str
    description: str
    used_by: str              # which pipeline steps need it
    required_columns: tuple[str, ...] = ()
    required_for_start: bool = False  # the pipeline cannot start without it


RAW_FILES: list[RawFile] = [
    RawFile("trait", "*Training_Trait_Data*.csv", "plot yields 2014-2025", "1 cleaner onward",
            ("Env", "Year", "Hybrid", "Yield_Mg_ha", "Stand_Count_plants", "Date_Planted",
             "Date_Harvested", "Field_Location"), required_for_start=True),
    RawFile("genotype", "*2kSites_numeric*.txt", "DNA: hybrids x 2,425 SNPs", "3 DNA onward"),
    RawFile("train_meta", "*Training_Meta_Data*.csv", "field info 2014-2025", "6 farm features", ("Env",)),
    RawFile("train_soil", "*Training_Soil_Data*.csv", "soil 2015-2025", "6 farm features", ("Env",)),
    RawFile("train_weather", "*Training_Weather_Data*seasons_only*.csv", "daily weather 2014-2025",
            "6 farm features", ("Env", "Date")),
    RawFile("train_ec", "*Training_EC_Data*.csv", "crop-model covariates 2014-2025",
            "6 farm features", ("Env",)),
    RawFile("template", "*Submission_Template_2026*.csv", "rows to predict in 2026", "9 submission",
            ("Env", "Hybrid", "Yield_Mg_ha")),
    RawFile("test_meta", "*Testing_Meta_Data_2026*.csv", "field info 2026", "6 farm features", ("Env",)),
    RawFile("test_soil", "*Testing_Soil_Data_2026*.csv", "soil 2026", "6 farm features", ("Env",)),
    RawFile("test_weather", "*Testing_Weather_Data_2026*.csv", "daily weather 2026", "6 farm features",
            ("Env", "Date")),
    RawFile("test_ec", "*Testing_EC_Data_2026*.csv", "crop-model covariates 2026", "6 farm features", ("Env",)),
]
BY_KEY = {f.key: f for f in RAW_FILES}


def path_of(key: str, raw_dir: Path = RAW_DIR, required: bool = True) -> Path | None:
    return find_raw_file(BY_KEY[key].pattern, raw_dir, required=required)


# ------------------------------------------------------------------------------------------
# Loaders
# ------------------------------------------------------------------------------------------
def load_csv(key: str, raw_dir: Path = RAW_DIR, **kwargs) -> pd.DataFrame:
    """Read a CSV and check it has the columns the pipeline relies on."""
    path = path_of(key, raw_dir)
    df = pd.read_csv(path, low_memory=False, **kwargs)
    missing = [c for c in BY_KEY[key].required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns {missing}")
    return df


def load_trait(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return load_csv("trait", raw_dir)


def load_genotypes(raw_dir: Path = RAW_DIR, path: Path | None = None) -> pd.DataFrame:
    """TASSEL numeric file -> DataFrame (rows = canonical hybrid names, columns = SNPs).

    Layout: line 1 '<Numeric>', line 2 '<Marker>' + SNP names, then one line per hybrid.
    Values 0 / 0.5 / 1 (0/1/2 coding is rescaled); 'NA' becomes NaN. Duplicate names after
    canonicalising (A/B vs B/A) are averaged."""
    path = path or path_of("genotype", raw_dir)
    with open(path) as fh:
        first = fh.readline().strip()
    skip = 1 if first.startswith("<Numeric>") else 0
    g = pd.read_csv(path, sep="\t", skiprows=skip, index_col=0, na_values=["NA", "N", "?"])
    g.index.name = None
    g = g.astype(np.float32)
    if np.nanmax(g.to_numpy()) > 1.5:
        g = g / 2
    g.index = [canonical_hybrid(h) for h in g.index]
    if g.index.duplicated().any():
        g = g.groupby(level=0).mean()
    return g


# ------------------------------------------------------------------------------------------
# Checks
# ------------------------------------------------------------------------------------------
def check_file(f: RawFile, raw_dir: Path = RAW_DIR) -> dict:
    """Find one file and validate it. Returns a row for the status table."""
    path = find_raw_file(f.pattern, raw_dir, required=False)
    row = {"key": f.key, "file": path.name if path else f.pattern, "used_by": f.used_by,
           "present": path is not None, "ok": False, "details": "missing"}
    if path is None:
        return row
    try:
        if f.key == "genotype":
            g = load_genotypes(path=path)
            vals = {float(v) for v in np.unique(g.to_numpy()[~np.isnan(g.to_numpy())]).round(2)}
            row["details"] = (f"{g.shape[0]:,} hybrids x {g.shape[1]:,} SNPs, "
                              f"{np.isnan(g.to_numpy()).mean():.1%} missing, values {sorted(vals)[:5]}")
            row["ok"] = g.shape[0] > 0 and vals <= {0.0, 0.5, 1.0}
        else:
            head = pd.read_csv(path, nrows=5)
            missing = [c for c in f.required_columns if c not in head.columns]
            if missing:
                row["details"] = f"missing columns {missing}"
                return row
            with open(path, "rb") as fh:
                n = sum(1 for _ in fh) - 1
            envs = pd.read_csv(path, usecols=["Env"])["Env"].nunique() if "Env" in head.columns else 0
            row["details"] = f"{n:,} rows, {envs:,} Envs, {len(head.columns)} columns"
            row["ok"] = n > 0
    except Exception as exc:  # report any unreadable file instead of crashing the check
        row["details"] = f"unreadable: {exc}"
    return row


def check_all(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return pd.DataFrame([check_file(f, raw_dir) for f in RAW_FILES])
