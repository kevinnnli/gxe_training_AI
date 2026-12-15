"""STEP 2a - Yield cleaner: one trustworthy yield per (Env, hybrid), plus per-Env info.

    python 02_cleaners/clean_yield.py [--robust] [--spatial] [--raw-dir ...] [--out-dir ...]

Plot filters, in order (every drop is counted with its reason):
  1. missing Env, Hybrid or Yield_Mg_ha
  2. Yield_Mg_ha <= 0
  3. failed stand: Stand_Count_plants == 0   (NA stand counts are kept)
  4. checks: names with LOCAL and CHECK, and hybrids whose traits are all NA (commercial checks)
  5. lodged plots are NOT dropped (lodging is genetic, and the 2026 truth includes them)
  6. outliers inside each Env: > 3 SD from the Env mean   (--robust: |median/MAD z| > 4)
Then plots are averaged per (Env, Hybrid_canon). A hybrid is NEVER averaged across Envs.

Outputs (data/processed/):
  yield_clean.parquet      one row per (Env, Hybrid_canon)
  env_trial_info.parquet   one row per Env (sizes, planting/harvest date, replicate agreement, flags)
  template_keys.parquet    the 2026 template, original strings and row order kept (if present)
Small or noisy Envs are only FLAGGED here; later steps decide what to do with them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.paths import (ENV_TRIAL_INFO, PROCESSED_DIR, RAW_DIR, TEMPLATE_KEYS, YIELD_CLEAN,  # noqa: E402
                          add_step_folder)
from common.report import md_table, write_section  # noqa: E402

add_step_folder("01_loaders")
import loaders as L  # noqa: E402

KEY = ["Env", "Hybrid_canon"]
TRAITS = ["Pollen_DAP_days", "Silk_DAP_days", "Plant_Height_cm", "Ear_Height_cm", "Grain_Moisture",
          "Twt_kg_m3"]                                    # all NA = a commercial/local check
AVG_TRAITS = TRAITS + ["Root_Lodging_plants", "Stalk_Lodging_plants", "Stand_Count_plants"]
OUTLIER_SD = 3.0
ROBUST_Z = 4.0
MIN_HYBRIDS = 10
MIN_REP_PAIRS = 5
BLOCK_SHRINK = 5.0     # --spatial: block variance ratio (noise var / block var), mixed-model style


def outlier_masks(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(sd_rule, robust_rule): True = outlier. Computed inside each Env."""
    y = df["Yield_Mg_ha"]
    g = y.groupby(df["Env"])
    mean, sd = g.transform("mean"), g.transform("std")
    sd_rule = ((y - mean).abs() > OUTLIER_SD * sd) & sd.gt(0)
    med = g.transform("median")
    mad = (y - med).abs().groupby(df["Env"]).transform("median") * 1.4826
    robust = ((y - med).abs() / mad > ROBUST_Z) & mad.gt(0)
    return sd_rule.fillna(False), robust.fillna(False)


def filter_plots(trait: pd.DataFrame, robust: bool) -> tuple[pd.DataFrame, list[dict], dict]:
    df = trait
    log: list[dict] = [{"step": "0 loaded", "reason": "plots in the trait file", "dropped": 0,
                        "remaining": len(df)}]
    extra: dict = {}

    def drop(mask: pd.Series, step: str, reason: str) -> None:
        nonlocal df
        n = int(mask.sum())
        df = df[~mask]
        log.append({"step": step, "reason": reason, "dropped": n, "remaining": len(df)})

    drop(df["Env"].isna() | df["Hybrid"].isna() | df["Yield_Mg_ha"].isna(), "1 missing",
         "missing Env, Hybrid or Yield_Mg_ha")
    drop(df["Yield_Mg_ha"] <= 0, "2 yield <= 0", "Yield_Mg_ha <= 0")
    drop(df["Stand_Count_plants"].eq(0), "3 failed stand", "Stand_Count_plants == 0 (NA kept)")

    name = df["Hybrid_clean"]
    local = name.str.contains("LOCAL") & name.str.contains("CHECK")
    extra["local_checks"] = sorted(df.loc[local, "Hybrid"].unique())
    drop(local, "4a local checks", "name contains LOCAL and CHECK")
    all_na = df[TRAITS].isna().all(axis=1).groupby(df["Hybrid_canon"]).transform("all")
    extra["all_na_hybrids"] = (df.loc[all_na].groupby("Hybrid")["Env"].nunique()
                               .sort_values(ascending=False))
    drop(all_na, "4b commercial checks", "hybrid with every trait NA in every plot")

    sd_rule, robust_rule = outlier_masks(df)
    extra["outliers_sd"], extra["outliers_robust"] = int(sd_rule.sum()), int(robust_rule.sum())
    if robust:
        drop(robust_rule, "6 outliers", f"|robust z| > {ROBUST_Z:g} inside the Env (median/MAD)")
    else:
        drop(sd_rule, "6 outliers", f"> {OUTLIER_SD:g} SD from the Env mean")
    return df, log, extra


def spatial_adjust(df: pd.DataFrame, block_shrink: float = BLOCK_SHRINK) -> pd.Series:
    """Per Env: yield ~ Hybrid (fixed) + Replicate + Replicate:Block (random, i.e. shrunk).

    Returns Yield_adj per (Env, Hybrid_canon): the hybrid's estimate at the average block.
    Blocks are shrunk (ridge = mixed-model BLUP with variance ratio `block_shrink`) because a hybrid
    that sits in one block cannot be separated from that block by plain least squares.
    Envs without replicate/block info get their raw mean."""
    out = {}
    for env, d in df.groupby("Env", sort=True):
        hyb = pd.Categorical(d["Hybrid_canon"])
        n_h = len(hyb.categories)
        X_h = np.eye(n_h)[hyb.codes]
        design = []
        if d["Replicate"].nunique() > 1:
            design.append(d["Replicate"].astype(str))
        if d["Block"].notna().all() and d["Block"].nunique() > 1:
            design.append(d["Replicate"].astype(str) + ":" + d["Block"].astype(str))
        y = d["Yield_Mg_ha"].to_numpy(dtype=float)
        if design:
            X_b = pd.get_dummies(pd.concat(design, axis=1), drop_first=False).to_numpy(dtype=float)
            X_b = X_b - X_b.mean(axis=0)          # centred: hybrid coefs = means at average block
            X = np.hstack([X_h, X_b])
            pen = np.r_[np.zeros(n_h), np.full(X_b.shape[1], block_shrink)]
            coef = np.linalg.solve(X.T @ X + np.diag(pen) + 1e-9 * np.eye(X.shape[1]), X.T @ y)
        else:
            coef = np.bincount(hyb.codes, y) / np.bincount(hyb.codes)
        for h, c in zip(hyb.categories, coef[:n_h]):
            out[(env, h)] = c
    return pd.Series(out, name="Yield_adj")


def collapse(df: pd.DataFrame) -> pd.DataFrame:
    """Average plots per (Env, Hybrid_canon). Group keys always include Env."""
    g = df.groupby(KEY, sort=True)
    out = g.agg(Yield_Mg_ha=("Yield_Mg_ha", "mean"), n_reps=("Yield_Mg_ha", "size"),
                yield_rep_var=("Yield_Mg_ha", "var"), Year=("Year", "first"),
                Location=("Location", "first"), Hybrid=("Hybrid", "first"),
                Parent1=("Parent1", "first"), Parent2=("Parent2", "first"),
                Parent1_orig=("Parent1_orig", "first"), Parent2_orig=("Parent2_orig", "first"),
                Field_Location=("Field_Location", "first"))
    out = out.join(g[AVG_TRAITS].mean())
    return out.reset_index()


def rep_agreement(df: pd.DataFrame) -> pd.Series:
    """Correlation of Replicate 1 vs Replicate 2 (first two replicate numbers) over shared hybrids."""
    res = {}
    for env, d in df.groupby("Env", sort=True):
        reps = sorted(d["Replicate"].dropna().unique())
        if len(reps) < 2:
            res[env] = np.nan
            continue
        m = (d[d["Replicate"].isin(reps[:2])].groupby(["Hybrid_canon", "Replicate"])["Yield_Mg_ha"]
             .mean().unstack().dropna())
        res[env] = m.iloc[:, 0].corr(m.iloc[:, 1]) if len(m) >= MIN_REP_PAIRS else np.nan
    return pd.Series(res, name="env_rep_r")


def env_table(trait: pd.DataFrame, plots: pd.DataFrame, yc: pd.DataFrame) -> pd.DataFrame:
    """One row per Env. Planting/harvest = median date over ALL the Env's plots (the training meta
    has no planting date)."""
    t = trait.dropna(subset=["Env"])
    dates = t.groupby("Env").agg(Year=("Year", "first"), Location=("Location", "first"),
                                 plant_date=("Date_Planted", "median"),
                                 harvest_date=("Date_Harvested", "median"))
    for c in ("plant_date", "harvest_date"):
        dates[c] = pd.to_datetime(dates[c]).dt.floor("D")
    dates["plant_doy"] = dates["plant_date"].dt.day_of_year.astype("Int64")
    dates["harvest_doy"] = dates["harvest_date"].dt.day_of_year.astype("Int64")
    sizes = yc.groupby("Env").agg(env_n_hybrids=("Hybrid_canon", "size"),
                                  env_yield_mean=("Yield_Mg_ha", "mean"),
                                  env_yield_sd=("Yield_Mg_ha", "std"))
    sizes["env_n_plots"] = plots.groupby("Env").size()
    out = dates.join(sizes, how="left").join(rep_agreement(plots), how="left")
    out["env_n_hybrids"] = out["env_n_hybrids"].fillna(0).astype(int)
    out["env_n_plots"] = out["env_n_plots"].fillna(0).astype(int)
    out["env_flag_small"] = out["env_n_hybrids"] < MIN_HYBRIDS
    out["env_flag_const"] = out["env_yield_sd"].fillna(0) <= 0
    out.index.name = "Env"
    return out.reset_index()[["Env", "Year", "Location", "env_n_hybrids", "env_n_plots", "env_yield_mean",
                              "env_yield_sd", "plant_date", "plant_doy", "harvest_date", "harvest_doy",
                              "env_rep_r", "env_flag_small", "env_flag_const"]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    ap.add_argument("--report-file", type=Path, default=None)
    ap.add_argument("--robust", action="store_true", help="median/MAD outlier rule instead of 3 SD")
    ap.add_argument("--spatial", action="store_true", help="also output Yield_adj (hybrid + shrunk replicate/block effects)")
    a = ap.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    trait = L.load_trait(a.raw_dir)
    plots, log, extra = filter_plots(trait, a.robust)
    yc = collapse(plots)
    if a.spatial:
        yc = yc.join(spatial_adjust(plots), on=KEY)
    assert not yc.duplicated(KEY).any()
    yc.to_parquet(a.out_dir / YIELD_CLEAN, index=False)
    env = env_table(trait, plots, yc)
    env.to_parquet(a.out_dir / ENV_TRIAL_INFO, index=False)

    tmpl = L.load_template(a.raw_dir)
    if tmpl is not None:
        tmpl.to_parquet(a.out_dir / TEMPLATE_KEYS, index=False)

    # ---------------- report ----------------
    print("Plot filters:")
    for r in log:
        print(f"  {r['step']:<20} -{r['dropped']:>7,}  -> {r['remaining']:>8,}   {r['reason']}")
    print(f"Outlier rules: 3 SD would drop {extra['outliers_sd']:,}, robust would drop "
          f"{extra['outliers_robust']:,} (used: {'robust' if a.robust else '3 SD'})")
    print(f"yield_clean: {len(yc):,} rows, {yc['Env'].nunique()} Envs, {yc['Hybrid_canon'].nunique():,} hybrids"
          f"{' (+Yield_adj)' if a.spatial else ''}")
    print(f"env_trial_info: {len(env)} Envs, {int(env.env_flag_small.sum())} flagged small, "
          f"{int(env.env_flag_const.sum())} flagged constant, replicate r median "
          f"{env.env_rep_r.median():.2f}, planting date missing for {int(env.plant_date.isna().sum())}")
    print(f"template_keys: {'%d rows' % len(tmpl) if tmpl is not None else 'template not found, skipped'}")

    allna = extra["all_na_hybrids"]
    body = "\n".join([
        "Plot filters, in order:", "", md_table(log), "",
        f"- Outlier rule used: {'robust median/MAD' if a.robust else '3 SD'}. "
        f"3 SD rule: {extra['outliers_sd']:,} plots; robust rule: {extra['outliers_robust']:,} plots.",
        f"- Local checks dropped: {len(extra['local_checks'])} names"
        + (f" ({', '.join(extra['local_checks'][:8])}{' ...' if len(extra['local_checks']) > 8 else ''})"
           if extra["local_checks"] else " (checks with no yield were already removed by filter 1)") + ".",
        f"- Commercial checks (every trait NA) dropped: {len(allna)} names"
        + ("; most widespread: " + ", ".join(f"{h} ({n} Envs)" for h, n in allna.head(8).items())
           if len(allna) else " (checks with no yield were already removed by filter 1)") + ".",
        "- Lodged plots are kept on purpose.",
        "",
        f"Result: `yield_clean.parquet` {len(yc):,} rows (Env x hybrid), {yc['Env'].nunique()} Envs, "
        f"{yc['Hybrid_canon'].nunique():,} hybrids; mean {yc['Yield_Mg_ha'].mean():.2f} Mg/ha; "
        f"{(yc.n_reps > 1).mean():.0%} of rows have 2+ plots."
        + (" Includes `Yield_adj` (hybrid + shrunk replicate/block effects)." if a.spatial else ""),
        "",
        f"`env_trial_info.parquet`: {len(env)} Envs. Flagged small (<{MIN_HYBRIDS} hybrids): "
        f"{int(env.env_flag_small.sum())}; flagged constant: {int(env.env_flag_const.sum())}; "
        f"replicate agreement r median {env.env_rep_r.median():.2f} "
        f"(computable in {int(env.env_rep_r.notna().sum())} Envs); planting date from plot medians, "
        f"missing in {int(env.plant_date.isna().sum())} Envs.",
        "",
        f"`template_keys.parquet`: {len(tmpl):,} rows, original strings and row order kept."
        if tmpl is not None else "`template_keys.parquet`: not written (template not found).",
    ])
    write_section("Yield cleaning (step 2a)", body, a.report_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
