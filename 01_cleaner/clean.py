"""STEP 1 - Clean the raw yield data.

Turns ~203k plot rows into one row per (Env, hybrid), the table every later step uses.

Rules, in this order (every plot-level filter runs BEFORE averaging):
  1. Drop plots with no Env / hybrid / yield, or yield <= 0.
  2. Drop failed-stand plots (Stand_Count_plants == 0): a yield with no plants is a data error.
     Lodged plots are KEPT: lodging is a genetic weakness and is part of the real yield.
  3. Drop local check hybrids (a different variety in every field).
  4. Normalise names: upper case, A/B == B/A (common/names.py). Original order is kept too,
     because the second parent is usually the "tester".
  5. Drop plots more than 3 SD from their Env's mean yield.
  6. Average replicate plots -> one row per (Env, hybrid). Other traits (flowering time,
     height, moisture) are averaged too: later steps use them.
  7. Add per-Env statistics and the within-Env z-score (for analysis; models recompute it
     inside each validation fold, see common/targets.py).

Hybrids are never averaged ACROSS Envs here: that would erase G x E information.

Outputs (data/processed/):
  train_clean.parquet    one row per (Env, hybrid)
  env_info.parquet       one row per Env: location, planting date, size, mean, SD
  test_template.parquet  the 2026 rows with normalised names (only if the template is present)
and results/01_cleaning_report.csv (how many rows each rule removed).

Usage:
    python 01_cleaner/clean.py [--raw-dir DIR] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.names import canonical_hybrid, split_parents  # noqa: E402
from common.paths import PROCESSED_DIR, RAW_DIR, RESULTS_DIR, find_raw_file  # noqa: E402
from common.targets import within_env_zscore  # noqa: E402

OUTLIER_SD = 3.0
# Secondary traits averaged alongside yield (used later for flowering-time and multi-trait work).
EXTRA_TRAITS = ["Pollen_DAP_days", "Silk_DAP_days", "Plant_Height_cm", "Ear_Height_cm",
                "Grain_Moisture", "Twt_kg_m3"]


def add_name_columns(df: pd.DataFrame, col: str = "Hybrid") -> pd.DataFrame:
    """Add Hybrid_canon (the join key), sorted Parent1/2 and original-order Parent1/2_orig."""
    clean = df[col].astype(str).str.strip().str.upper()
    df["Hybrid_canon"] = clean.map(canonical_hybrid)
    canon = df["Hybrid_canon"].map(split_parents)
    df["Parent1"] = canon.str[0]
    df["Parent2"] = canon.str[1]
    orig = clean.map(split_parents)
    df["Parent1_orig"] = orig.str[0]
    df["Parent2_orig"] = orig.str[1]
    return df


def is_local_check(hybrid: pd.Series) -> pd.Series:
    h = hybrid.astype(str).str.upper()
    return h.str.contains("LOCAL", na=False) & h.str.contains("CHECK", na=False)


def drop_outliers(df: pd.DataFrame, n_sd: float = OUTLIER_SD) -> pd.DataFrame:
    """Drop plots more than n_sd SDs from their Env's mean yield."""
    g = df.groupby("Env")["Yield_Mg_ha"]
    mean, sd = g.transform("mean"), g.transform("std").fillna(0.0)
    keep = (sd == 0) | ((df["Yield_Mg_ha"] - mean).abs() <= n_sd * sd)
    return df[keep]


def parse_dates(s: pd.Series) -> pd.Series:
    """Trait-file dates are M/D/Y with 2- or 4-digit years."""
    return pd.to_datetime(s, format="mixed", dayfirst=False, errors="coerce")


def clean_plots(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply plot-level rules 1-5. Returns the kept plots and how many each rule removed."""
    removed: dict[str, int] = {}

    def apply(name: str, df: pd.DataFrame, keep) -> pd.DataFrame:
        out = df[keep]
        removed[name] = len(df) - len(out)
        return out

    df = raw.copy()
    df["Yield_Mg_ha"] = pd.to_numeric(df["Yield_Mg_ha"], errors="coerce")
    df = apply("missing Env/hybrid/yield", df, df[["Env", "Hybrid", "Yield_Mg_ha"]].notna().all(axis=1))
    df = apply("yield <= 0", df, df["Yield_Mg_ha"] > 0)
    stand = pd.to_numeric(df["Stand_Count_plants"], errors="coerce")
    df = apply("stand count == 0", df, ~(stand == 0))
    df = apply("local checks", df, ~is_local_check(df["Hybrid"]))

    df = df.copy()
    year_from_env = df["Env"].astype(str).str.extract(r"(\d{4})")[0].astype(float)
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").fillna(year_from_env).astype(int)
    df = add_name_columns(df)

    n = len(df)
    df = drop_outliers(df)
    removed[f"> {OUTLIER_SD:g} SD from Env mean"] = n - len(df)
    return df, removed


def collapse_reps(plots: pd.DataFrame) -> pd.DataFrame:
    """Average replicate plots into one row per (Env, hybrid)."""
    traits = [c for c in EXTRA_TRAITS if c in plots.columns]
    plots = plots.copy()
    for c in traits:
        plots[c] = pd.to_numeric(plots[c], errors="coerce")
    agg = {"Yield_Mg_ha": ("Yield_Mg_ha", "mean"), "n_reps": ("Yield_Mg_ha", "size"),
           # spread between replicate plots (NaN with 1 rep): measures plot-to-plot noise
           "yield_rep_var": ("Yield_Mg_ha", "var"),
           "Hybrid": ("Hybrid", "first"), "Parent1_orig": ("Parent1_orig", "first"),
           "Parent2_orig": ("Parent2_orig", "first"), "Field_Location": ("Field_Location", "first")}
    agg.update({c: (c, "mean") for c in traits})
    keys = ["Env", "Year", "Hybrid_canon", "Parent1", "Parent2"]
    out = plots.groupby(keys, as_index=False).agg(**agg)

    g = out.groupby("Env")["Yield_Mg_ha"]
    out["env_n_hybrids"] = g.transform("size").astype(int)
    out["env_mean"] = g.transform("mean")
    out["env_sd"] = g.transform("std")
    out["z"], keep = within_env_zscore(out)
    out["z_usable"] = keep
    return out.sort_values(["Year", "Env", "Hybrid_canon"]).reset_index(drop=True)


def env_table(plots: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """One row per Env: location, planting/harvest dates, size and yield level."""
    p = plots.assign(planted=parse_dates(plots["Date_Planted"]),
                     harvested=parse_dates(plots["Date_Harvested"]))
    dates = p.groupby("Env").agg(Date_Planted=("planted", "median"),
                                 Date_Harvested=("harvested", "median"))
    stats = cells.groupby("Env").agg(Year=("Year", "first"), Field_Location=("Field_Location", "first"),
                                     n_hybrids=("env_n_hybrids", "first"),
                                     mean_yield=("env_mean", "first"), sd_yield=("env_sd", "first"))
    out = stats.join(dates).reset_index()
    out["planting_doy"] = out["Date_Planted"].dt.day_of_year
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    args = ap.parse_args()

    trait_path = find_raw_file("*Training_Trait_Data*.csv", args.raw_dir)
    print(f"Reading {trait_path.name} ...")
    raw = pd.read_csv(trait_path, low_memory=False)

    plots, removed = clean_plots(raw)
    cells = collapse_reps(plots)
    envs = env_table(plots, cells)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(args.out_dir / "train_clean.parquet", index=False)
    envs.to_parquet(args.out_dir / "env_info.parquet", index=False)

    tmpl_path = find_raw_file("*Submission_Template_2026*.csv", args.raw_dir, required=False)
    if tmpl_path is not None:
        tmpl = add_name_columns(pd.read_csv(tmpl_path))
        tmpl.to_parquet(args.out_dir / "test_template.parquet", index=False)
        print(f"2026 template: {len(tmpl):,} rows -> test_template.parquet")
    else:
        print("2026 template not found in data/raw/ (needed later for submissions; skipped).")

    report = pd.DataFrame([{"step": "raw plot rows", "rows": len(raw)}]
                          + [{"step": f"removed: {k}", "rows": v} for k, v in removed.items()]
                          + [{"step": "plots kept", "rows": len(plots)},
                             {"step": "(Env, hybrid) rows", "rows": len(cells)},
                             {"step": "Envs", "rows": cells["Env"].nunique()},
                             {"step": "hybrids", "rows": cells["Hybrid_canon"].nunique()},
                             {"step": "Envs unusable as targets (<10 hybrids or SD 0)",
                              "rows": int(cells.loc[~cells["z_usable"], "Env"].nunique())}])
    RESULTS_DIR.mkdir(exist_ok=True)
    report.to_csv(RESULTS_DIR / "01_cleaning_report.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
