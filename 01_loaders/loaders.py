"""STEP 1 - Loaders: one function per file type, each returns a pandas DataFrame.

Loaders ONLY read, standardise keys, add helper columns and convert types. They never drop rows
or change values, except that unparseable values become NaN (and are counted).
Weather's -999 "missing" code also becomes NaN (counted).

Every loader adds, where the columns exist:
    Env (spaces stripped), Location, Year           (Year from the file; checked against the Env)
    Hybrid_orig_str, Hybrid_clean, Hybrid_canon, Parent1, Parent2, Parent1_orig, Parent2_orig
Notes about parsing (failed numbers, Year disagreements, ...) are in df.attrs["notes"].
Column names stay as in the file; snake_case(name) from common.keys gives a safe version and
the mapping is written to docs/data_report.md by --report.

    python 01_loaders/loaders.py --report     # load everything, write the key-matching report
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import raw_files as rf  # noqa: E402
from common.keys import (clean_name, hybrid_key_columns, location_of, multi_slash, norm,  # noqa: E402
                         snake_case, year_of)
from common.paths import RAW_DIR  # noqa: E402
from common.report import md_table, write_section  # noqa: E402

TRAIT_COLUMNS = [
    "Env", "Year", "Field_Location", "Experiment", "Replicate", "Block", "Plot", "Range", "Pass",
    "Hybrid", "Hybrid_orig_name", "Hybrid_Parent1", "Hybrid_Parent2", "Plot_Area_ha", "Date_Planted",
    "Date_Harvested", "Stand_Count_plants", "Pollen_DAP_days", "Silk_DAP_days", "Plant_Height_cm",
    "Ear_Height_cm", "Root_Lodging_plants", "Stalk_Lodging_plants", "Yield_Mg_ha", "Grain_Moisture",
    "Twt_kg_m3"]
TRAIT_NUMERIC = ["Year", "Replicate", "Block", "Plot", "Range", "Pass", "Plot_Area_ha",
                 "Stand_Count_plants", "Pollen_DAP_days", "Silk_DAP_days", "Plant_Height_cm",
                 "Ear_Height_cm", "Root_Lodging_plants", "Stalk_Lodging_plants", "Yield_Mg_ha",
                 "Grain_Moisture", "Twt_kg_m3"]
WEATHER_VARS = ["T2M", "T2M_MIN", "T2M_MAX", "ALLSKY_SFC_SW_DWN", "PS", "RH2M", "T2MDEW", "T2MWET",
                "WS2M", "ALLSKY_SFC_PAR_TOT", "QV2M", "GWETTOP", "GWETROOT", "GWETPROF",
                "ALLSKY_SFC_SW_DNI", "PRECTOTCORR"]
EC_STAGES = ["GerEme", "EmeEnJ", "EnJFlo", "FloFla", "FlaFlw", "FlwStG", "StGEnG", "EnGMat", "MatHar"]
SOIL_TEXT_HINTS = ("env", "labid", "date", "depth", "comment")
MIN_SNPS = 2000


# ------------------------------------------------------------------------------------------
# Shared pieces
# ------------------------------------------------------------------------------------------
def _notes(df: pd.DataFrame) -> list[str]:
    return df.attrs.setdefault("notes", [])


def to_numeric(df: pd.DataFrame, cols, label: str = "") -> pd.DataFrame:
    """pd.to_numeric(errors="coerce") and count NON-EMPTY values that failed to parse."""
    for c in cols:
        if c not in df.columns or pd.api.types.is_numeric_dtype(df[c]):
            continue
        raw = df[c]
        conv = pd.to_numeric(raw, errors="coerce")
        nonempty = raw.notna() & (raw.astype(str).str.strip() != "")
        bad = int((nonempty & conv.isna()).sum())
        if bad:
            examples = ", ".join(map(repr, raw[nonempty & conv.isna()].astype(str).unique()[:3]))
            _notes(df).append(f"{label}{c}: {bad:,} values could not be read as numbers (e.g. {examples})")
        df[c] = conv
    return df


def parse_dates(s: pd.Series) -> pd.Series:
    """Dates written as M/D/YY or M/D/YYYY (both occur), else any common format."""
    out = pd.to_datetime(s, format="%m/%d/%y", errors="coerce")
    todo = out.isna() & s.notna()
    if todo.any():
        out[todo] = pd.to_datetime(s[todo], format="%m/%d/%Y", errors="coerce")
    todo = out.isna() & s.notna()
    if todo.any():
        out[todo] = pd.to_datetime(s[todo], format="mixed", errors="coerce")
    return out


def add_env_keys(df: pd.DataFrame, label: str = "") -> pd.DataFrame:
    """Env stripped; Location; Year (kept from the file if present, checked against the Env)."""
    if "Env" not in df.columns:
        return df
    df["Env"] = df["Env"].where(df["Env"].isna(), df["Env"].astype(str).str.strip())
    uniq = df["Env"].dropna().unique()
    loc = {e: location_of(e) for e in uniq}
    yr = {e: year_of(e) for e in uniq}
    df["Location"] = df["Env"].map(loc)
    env_year = df["Env"].map(yr).astype("Int64")
    if "Year" in df.columns:
        file_year = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
        bad = int(((file_year != env_year) & file_year.notna() & env_year.notna()).sum())
        if bad:
            _notes(df).append(f"{label}Year column disagrees with the Env year in {bad:,} rows")
        df["Year"] = file_year.fillna(env_year)
    else:
        df["Year"] = env_year
    return df


def add_hybrid_keys(df: pd.DataFrame, col: str = "Hybrid") -> pd.DataFrame:
    keys = hybrid_key_columns(df[col])
    for c in keys.columns:
        df[c] = keys[c]
    return df


def find_col(df: pd.DataFrame, prefix: str) -> str | None:
    """First column whose name starts with `prefix` (ignoring case, spaces, punctuation).
    Long organiser headers such as 'Weather_Station_Latitude (in decimal numbers NOT DMS)'."""
    p = norm(prefix)
    for c in df.columns:
        if norm(c).startswith(p):
            return c
    return None


def find_cols(df: pd.DataFrame, prefix: str) -> list[str]:
    p = norm(prefix)
    return [c for c in df.columns if norm(c).startswith(p)]


def _read(key: str, raw_dir: Path, required: bool, **kw) -> pd.DataFrame | None:
    path = rf.find(key, raw_dir, required=required)
    if path is None:
        return None
    df = pd.read_csv(path, low_memory=False, **kw)
    df.attrs["path"] = str(path)
    df.attrs["notes"] = []
    return df


def summary(df: pd.DataFrame, name: str) -> str:
    """Shape, missing % per column, unique Env/Hybrid. Printed by --report."""
    parts = [f"{name}: {df.shape[0]:,} rows x {df.shape[1]:,} columns"]
    if "Env" in df.columns:
        parts.append(f"{df['Env'].nunique():,} Envs")
    if "Hybrid" in df.columns:
        parts.append(f"{df['Hybrid'].nunique():,} hybrids")
    miss = df.isna().mean()
    miss = miss[miss > 0].sort_values(ascending=False)
    top = ", ".join(f"{c} {v:.0%}" for c, v in miss.head(6).items())
    return " | ".join(parts) + (f" | most missing: {top}" if top else "")


# ------------------------------------------------------------------------------------------
# 1.1 Trait (plot-level yields)
# ------------------------------------------------------------------------------------------
def load_trait(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    df = _read("trait", raw_dir, True, dtype={"Env": str, "Hybrid": str})
    missing = [c for c in TRAIT_COLUMNS if c not in df.columns]
    if missing:
        _notes(df).append(f"trait: expected columns not found: {missing}")
    to_numeric(df, TRAIT_NUMERIC, "trait ")
    add_env_keys(df, "trait ")
    add_hybrid_keys(df)
    for col, doy in (("Date_Planted", "Plant_DOY"), ("Date_Harvested", "Harvest_DOY")):
        if col in df.columns:
            raw = df[col]
            df[col] = parse_dates(raw)
            bad = int((raw.notna() & df[col].isna()).sum())
            if bad:
                _notes(df).append(f"trait {col}: {bad:,} dates could not be parsed")
            wrong_year = int((df[col].notna() & (df[col].dt.year != df["Year"])).fillna(False).sum())
            if wrong_year:
                _notes(df).append(f"trait {col}: {wrong_year:,} dates fall in a different year than the Env")
            df[doy] = df[col].dt.day_of_year.astype("Int64")
    return df


# ------------------------------------------------------------------------------------------
# 1.2 DNA (hybrid x SNP)
# ------------------------------------------------------------------------------------------
def load_dna(raw_dir: Path = RAW_DIR, path: Path | None = None) -> pd.DataFrame:
    """Rows = upper-cased hybrid names (NOT canonicalised yet), columns = SNPs, float32 0/0.5/1.

    Detects the '<Numeric>' first line, the header ('<Marker>' or a plain one) and the delimiter."""
    path = Path(path) if path else rf.find("dna_numeric", raw_dir, required=True)
    with open(path) as fh:
        first = fh.readline()
        second = fh.readline()
    skip = 1 if first.lstrip().startswith("<") and "numeric" in first.lower() else 0
    header = second if skip else first
    sep = "\t" if "\t" in header else ("," if "," in header else r"\s+")
    g = pd.read_csv(path, sep=sep, skiprows=skip, index_col=0, na_values=["NA", "N", "?", "", "-"],
                    engine="c" if sep != r"\s+" else "python")
    if g.shape[1] < MIN_SNPS:
        raise ValueError(f"DNA file {path.name}: only {g.shape[1]} SNP columns read (expected ~2,425). "
                         f"Header/delimiter detection failed; first line was {first[:60]!r}")
    notes = []
    bad = 0
    for c in g.columns:
        if not pd.api.types.is_numeric_dtype(g[c]):
            conv = pd.to_numeric(g[c], errors="coerce")
            bad += int((g[c].notna() & conv.isna()).sum())
            g[c] = conv
    if bad:
        notes.append(f"DNA: {bad:,} values could not be read as numbers")
    g = g.astype(np.float32)
    vmax = np.nanmax(g.to_numpy())
    if vmax > 1.5:   # 0/1/2 coding -> 0/0.5/1
        g = g / np.float32(2)
        notes.append("DNA: values were coded 0/1/2 and were rescaled to 0/0.5/1")
    g.index = [clean_name(h) for h in g.index]
    g.index.name = "Hybrid"
    g.columns = [str(c) for c in g.columns]
    g.attrs = {"path": str(path), "notes": notes}
    return g


# ------------------------------------------------------------------------------------------
# 1.3 - 1.6 Farm files
# ------------------------------------------------------------------------------------------
def _split_key(base: str, split: str) -> str:
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    return f"{split}_{base}"


def load_meta(split: str, raw_dir: Path = RAW_DIR, required: bool = False) -> pd.DataFrame | None:
    """One row per Env. Test meta also has Date_Planted and Plot_Area_ha."""
    df = _read(_split_key("meta", split), raw_dir, required, dtype={"Env": str})
    if df is None:
        return None
    add_env_keys(df, f"{split} meta ")
    num = (find_cols(df, "Latitude_of_Field_Corner") + find_cols(df, "Longitude_of_Field_Corner")
           + [c for c in (find_col(df, "Weather_Station_Latitude"), find_col(df, "Weather_Station_Longitude"),
                          find_col(df, "Plot_Area_ha")) if c])
    to_numeric(df, num, f"{split} meta ")
    dp = find_col(df, "Date_Planted")
    if dp:
        raw = df[dp]
        df[dp] = parse_dates(raw)
        bad = int((raw.notna() & df[dp].isna()).sum())
        if bad:
            _notes(df).append(f"{split} meta {dp}: {bad:,} dates could not be parsed")
    return df


def soil_text_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if any(h in norm(c) for h in SOIL_TEXT_HINTS) or norm(c) == "texture"
            or c in ("Location",)]


def load_soil(split: str, raw_dir: Path = RAW_DIR, required: bool = False) -> pd.DataFrame | None:
    """Lab results; an Env can have several rows (reported here, combined by the cleaner)."""
    df = _read(_split_key("soil", split), raw_dir, required, dtype={"Env": str})
    if df is None:
        return None
    add_env_keys(df, f"{split} soil ")
    text = set(soil_text_columns(df)) | {"Year"}
    to_numeric(df, [c for c in df.columns if c not in text], f"{split} soil ")
    multi = df["Env"].value_counts()
    multi = multi[multi > 1]
    if len(multi):
        _notes(df).append(f"{split} soil: {len(multi)} Envs have more than one row "
                          f"(e.g. {', '.join(multi.index[:5])})")
    return df


def load_weather(split: str, version: str = "seasons_only", raw_dir: Path = RAW_DIR,
                 required: bool = False) -> pd.DataFrame | None:
    """Daily NASA POWER weather. version = 'seasons_only' or 'full_year'. -999 -> NaN (counted)."""
    key = _split_key("weather_seasons" if version.startswith("season") else "weather_full", split)
    df = _read(key, raw_dir, required, dtype={"Env": str, "Date": str})
    if df is None:
        return None
    add_env_keys(df, f"{split} weather {version} ")
    raw = df["Date"]
    df["Date"] = pd.to_datetime(raw.str.strip(), format="%Y%m%d", errors="coerce")
    todo = df["Date"].isna() & raw.notna()
    if todo.any():
        df.loc[todo, "Date"] = pd.to_datetime(raw[todo], format="mixed", errors="coerce")
    if (bad := int((raw.notna() & df["Date"].isna()).sum())):
        _notes(df).append(f"{split} weather {version} Date: {bad:,} dates could not be parsed")
    present = [c for c in WEATHER_VARS if c in df.columns]
    to_numeric(df, present, f"{split} weather {version} ")
    flagged = {}
    for c in present:
        m = df[c] <= -990
        if m.any():
            flagged[c] = int(m.sum())
            df.loc[m, c] = np.nan
    if flagged:
        _notes(df).append(f"{split} weather {version}: -999 set to NaN: " + ", ".join(f"{k} {v:,}" for k, v in flagged.items()))
    df.attrs["minus999"] = flagged
    df["DOY"] = df["Date"].dt.day_of_year.astype("Int64")
    return df


def ec_column_map(columns) -> pd.DataFrame:
    """'SDR_GerEme' -> variable 'SDR', stage 'GerEme'."""
    rows = []
    for c in columns:
        if c in ("Env", "Location", "Year"):
            continue
        var, _, stage = str(c).rpartition("_")
        if stage not in EC_STAGES:
            var, stage = str(c), None
        rows.append({"column": c, "ec_variable": var, "ec_stage": stage})
    return pd.DataFrame(rows)


def load_ec(split: str, raw_dir: Path = RAW_DIR, required: bool = False) -> pd.DataFrame | None:
    df = _read(_split_key("ec", split), raw_dir, required, dtype={"Env": str})
    if df is None:
        return None
    to_numeric(df, [c for c in df.columns if c != "Env"], f"{split} EC ")
    add_env_keys(df, f"{split} EC ")
    df.attrs["ec_map"] = ec_column_map(df.columns)
    return df


# ------------------------------------------------------------------------------------------
# 1.7 Submission template
# ------------------------------------------------------------------------------------------
def load_template(raw_dir: Path = RAW_DIR, required: bool = False) -> pd.DataFrame | None:
    """The exact original Env and Hybrid strings and row order are kept (row_id 0..n-1).
    Keys are added ALONGSIDE; the originals are never replaced."""
    path = rf.find("template", raw_dir, required=required)
    if path is None:
        return None
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    t.attrs = {"path": str(path), "notes": []}
    t.insert(0, "row_id", np.arange(len(t), dtype=np.int64))
    env = t["Env"].str.strip()
    if (env != t["Env"]).any():
        _notes(t).append(f"template: {(env != t['Env']).sum()} Env strings have extra spaces (kept as is)")
    t["Location"] = env.map(location_of)
    t["Year"] = env.map(year_of).astype("Int64")
    keys = hybrid_key_columns(t["Hybrid"])
    for c in keys.columns:
        t[c] = keys[c]
    return t


# ------------------------------------------------------------------------------------------
# 1.8 Key-matching report
# ------------------------------------------------------------------------------------------
def key_report(raw_dir: Path = RAW_DIR, report_file: Path | None = None) -> str:
    lines: list[str] = []
    loaded: dict[str, pd.DataFrame | None] = {"trait": load_trait(raw_dir)}
    try:
        loaded["dna"] = load_dna(raw_dir)
    except FileNotFoundError:
        loaded["dna"] = None
    loaded["template"] = load_template(raw_dir)
    for split in ("train", "test"):
        loaded[f"{split}_meta"] = load_meta(split, raw_dir)
        loaded[f"{split}_soil"] = load_soil(split, raw_dir)
        loaded[f"{split}_weather"] = load_weather(split, "seasons_only", raw_dir)
        loaded[f"{split}_ec"] = load_ec(split, raw_dir)

    print("Loaded:")
    for k, df in loaded.items():
        if df is None:
            print(f"  {k:<14} (file not found)")
        elif k == "dna":
            miss = float(np.isnan(df.to_numpy()).mean())
            print(f"  {k:<14} {df.shape[0]:,} hybrids x {df.shape[1]:,} SNPs, {miss:.1%} missing")
        else:
            print(f"  {k:<14} {summary(df, '')[2:]}")

    # Notes from every loader (parse failures, -999 counts, Year disagreements)
    notes = [n for df in loaded.values() if df is not None for n in df.attrs.get("notes", [])]
    lines += ["### Loader notes", ""] + ([f"- {n}" for n in notes] or ["- none"]) + [""]

    trait = loaded["trait"]
    trait_y = trait[trait["Yield_Mg_ha"].notna()]
    train_envs = set(trait["Env"].dropna())
    ms = multi_slash(trait["Hybrid"])
    lines += [f"Trait: {len(trait):,} rows, {trait['Yield_Mg_ha'].notna().sum():,} with yield, "
              f"yield mean {trait['Yield_Mg_ha'].mean():.2f} Mg/ha. "
              f"Hybrid names with more than one '/': {len(ms)}"
              + (f" ({', '.join(ms[:10])})" if len(ms) else "") + ".", ""]

    # Envs missing from the farm files
    lines += ["### Envs missing from the farm files", ""]
    rows = []
    test_envs = set(loaded["template"]["Env"].str.strip()) if loaded["template"] is not None else set()
    for split, envs in (("train", train_envs), ("test", test_envs)):
        for kind in ("meta", "soil", "weather", "ec"):
            df = loaded[f"{split}_{kind}"]
            if not envs:
                continue
            if df is None:
                rows.append({"split": split, "file": kind, "missing Envs": "file not found", "list": ""})
                continue
            miss = sorted(envs - set(df["Env"].dropna()))
            rows.append({"split": split, "file": kind, "missing Envs": len(miss),
                         "list": ", ".join(miss[:15]) + (" ..." if len(miss) > 15 else "")})
    lines += [md_table(rows) if rows else "_(no template yet: test Envs unknown)_", ""]

    # DNA coverage
    lines += ["### DNA coverage", ""]
    dna = loaded["dna"]
    if dna is not None:
        from common.keys import canonical_hybrid
        dna_canon = {canonical_hybrid(h) for h in dna.index}
        has = trait_y["Hybrid_canon"].isin(dna_canon)
        lines.append(f"- Trait rows (with yield) whose hybrid has DNA: {has.mean():.1%} "
                     f"({(~has).sum():,} rows without)")
        if loaded["template"] is not None:
            t = loaded["template"]
            miss_t = sorted(set(t.loc[~t["Hybrid_canon"].isin(dna_canon), "Hybrid"]))
            lines.append(f"- Template hybrids missing from DNA: {len(miss_t)}"
                         + (f" ({', '.join(miss_t[:10])})" if miss_t else ""))
    else:
        lines.append("- DNA file not found")
    lines.append("")

    # Novelty of the 2026 rows
    t = loaded["template"]
    lines += ["### 2026 template vs training", ""]
    if t is not None:
        train_locs = {location_of(e) for e in train_envs}
        new_locs = sorted(set(t["Location"]) - train_locs)
        lines.append(f"- Test Locations with no training history: {', '.join(new_locs) or 'none'}")
        seen_h = set(trait_y["Hybrid_canon"])
        seen_p = set(trait_y["Parent1"]) | set(trait_y["Parent2"])
        seen_p.discard("UNKNOWN")
        in_h = t["Hybrid_canon"].isin(seen_h)
        n_par = t["Parent1"].isin(seen_p).astype(int) + t["Parent2"].isin(seen_p).astype(int)
        mix = {"hybrid seen": in_h, "both parents seen": ~in_h & (n_par == 2),
               "one parent seen": ~in_h & (n_par == 1), "none seen": ~in_h & (n_par == 0)}
        lines.append("- Novelty of template rows: " + ", ".join(f"{k} {v.mean():.0%}" for k, v in mix.items()))
    else:
        lines.append("- Template not found yet")
    lines.append("")

    # snake_case column map
    lines += ["### Safe column names (original -> snake_case)", ""]
    maps = []
    for k, df in loaded.items():
        if df is None or k in ("dna", "template"):
            continue
        for c in df.columns:
            s = snake_case(c)
            if s != c.lower() and not str(c).startswith(("Hybrid_", "Parent")):
                maps.append({"file": k, "original": c, "snake_case": s})
    lines.append(md_table(maps) if maps else "_(all names already safe)_")

    body = "\n".join(lines)
    write_section("Key matching (step 1)", body, report_file)
    return body


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=None, help="unused; accepted for a uniform interface")
    ap.add_argument("--report", action="store_true", help="load everything and write the key-matching report")
    ap.add_argument("--report-file", type=Path, default=None)
    a = ap.parse_args(argv)
    if not a.report:
        ap.print_help()
        return 0
    body = key_report(a.raw_dir, a.report_file)
    print("\n" + body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
