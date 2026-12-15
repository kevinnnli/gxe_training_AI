"""5b - Farm features: one row per Env, joined to every row of that Env.

Growth stages are measured in heat units (cum_GDD, base 10 C), not calendar days. The median
heat to silking (GDD_silk_med) is fitted on the fold's TRAINING rows (Silk_DAP_days + weather):

    early     0     .. 0.45 x GDD_silk_med
    late_veg  0.45  .. 0.85 x
    flower    0.85  .. 1.15 x
    fill      1.15 x .. 1.15 x + 700
    season    DAP 0 .. end of fill

Per window: mean T2M_MAX / T2M_MIN, hot30 / hot35 days, total rain, longest dry run, mean VPD,
mean GWETROOT, total GDD, number of days, and <window>_truncated = 1 if the weather ends first
(2026 weather stops on 2026-11-09).
Static: lat, lon, plant_doy, irrigated, previous crop (one-hot), core soil + soil_source flags,
has_history. EC: standardised with training-Env means/SDs, TruncatedSVD(15) fitted on training
Envs, plus ec_source flags. Missing values stay NaN (LightGBM), or fill="median" (training Envs).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

import fcommon as C

VERSION = "5b-1"
SEED = 42
WINDOWS = {"early": (0.0, 0.45), "late_veg": (0.45, 0.85), "flower": (0.85, 1.15)}
FILL_EXTRA = 700.0
N_EC = 15
DEFAULT_GDD_SILK = 750.0
CROPS = ["soybean", "corn", "wheat", "fallow_other", "unknown"]
SOIL = ["soil_ph", "soil_om_pct", "soil_sand_pct", "soil_silt_pct", "soil_clay_pct", "soil_cec",
        "soil_nitrate_ppm", "soil_p_ppm", "soil_k_ppm"]
SOIL_SOURCES = ["measured", "same_location", "nearest", "missing"]
EC_SOURCES = ["measured", "same_location", "missing"]
WINDOW_STATS = ["tmax", "tmin", "hot30", "hot35", "rain", "dry_run", "vpd", "gwetroot", "gdd", "days"]


def gdd_silk_median(train_df: pd.DataFrame, wx: dict) -> float:
    """Median heat units from planting to silking over the fold's training (Env, hybrid) rows."""
    if "Silk_DAP_days" not in train_df.columns:
        return DEFAULT_GDD_SILK
    vals = []
    for env, d in train_df[["Env", "Silk_DAP_days"]].dropna().groupby("Env", sort=True):
        if env in wx:
            vals.append(wx[env].gdd_at(d["Silk_DAP_days"].to_numpy()))
    v = np.concatenate(vals) if vals else np.array([])
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else DEFAULT_GDD_SILK


def window_bounds(g_silk: float) -> dict:
    b = {k: (lo * g_silk, hi * g_silk) for k, (lo, hi) in WINDOWS.items()}
    b["fill"] = (1.15 * g_silk, 1.15 * g_silk + FILL_EXTRA)
    b["season"] = (0.0, 1.15 * g_silk + FILL_EXTRA)
    return b


def window_stats(w: C.EnvWeather, lo: float, hi: float) -> dict:
    cum = w.cum
    m = (cum >= lo) & (cum <= hi) if lo > 0 else (cum <= hi)
    col = w.cols
    reached = np.nanmax(cum) >= hi if len(cum) else False

    def mean(c):
        x = col[c][m]
        return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan

    def total(c):
        x = col[c][m]
        return float(np.nansum(x)) if np.isfinite(x).any() else np.nan
    return {"tmax": mean("T2M_MAX"), "tmin": mean("T2M_MIN"), "hot30": total("hot30"), "hot35": total("hot35"),
            "rain": total("PRECTOTCORR"), "dry_run": C.longest_run(col["dry_day"][m]), "vpd": mean("VPD"),
            "gwetroot": mean("GWETROOT"), "gdd": total("GDD"), "days": float(m.sum()),
            "truncated": float(not reached)}


def env_features(envs: list, train_envs: list, train_df: pd.DataFrame, ctx: dict,
                 wx: dict | None = None) -> pd.DataFrame:
    """One row per Env in `envs`. Everything fitted (GDD_silk_med, EC scaling + SVD) uses train_envs."""
    wx = wx if wx is not None else C.weather_by_env(ctx.get("weather_daily"))
    g_silk = gdd_silk_median(train_df, wx)
    bounds = window_bounds(g_silk)
    rows = {}
    for e in envs:
        r = {}
        if e in wx:
            for name, (lo, hi) in bounds.items():
                st = window_stats(wx[e], lo, hi)
                for k, v in st.items():
                    r[f"{name}_{k}"] = v
        rows[e] = r
    out = pd.DataFrame.from_dict(rows, orient="index").reindex(envs)
    for name in bounds:
        for k in WINDOW_STATS + ["truncated"]:
            if f"{name}_{k}" not in out.columns:
                out[f"{name}_{k}"] = np.nan

    et = ctx.get("env_table")
    if et is not None:
        t = et.set_index("Env").reindex(envs)
        static = pd.DataFrame(index=envs)
        for c in ("lat", "lon", "plant_doy", "irrigated"):
            static[c] = pd.to_numeric(t.get(c), errors="coerce") if c in t else np.nan
        for crop in CROPS:
            static[f"prev_{crop}"] = (t.get("previous_crop") == crop).astype(float) if "previous_crop" in t else np.nan
        for c in SOIL:
            static[c] = pd.to_numeric(t[c], errors="coerce") if c in t else np.nan
        for s in SOIL_SOURCES:
            static[f"soil_src_{s}"] = (t.get("soil_source") == s).astype(float) if "soil_source" in t else np.nan
        static["has_history"] = t["has_history"].astype(float) if "has_history" in t else np.nan
        out = out.join(static)

    ec = ctx.get("env_ec")
    if ec is not None:
        e = ec.set_index("Env")
        cols = [c for c in e.columns if c not in ("Location", "Year", "ec_source") and
                pd.api.types.is_numeric_dtype(e[c])]
        tr = e.reindex([x for x in train_envs if x in e.index])[cols]
        mu, sd = tr.mean(), tr.std().replace(0, np.nan)
        Z = ((e.reindex(envs)[cols] - mu) / sd).fillna(0.0)
        Ztr = ((tr - mu) / sd).fillna(0.0)
        n = min(N_EC, max(len(cols) - 1, 1), max(len(Ztr) - 1, 1))
        if len(Ztr) >= 3 and len(cols) >= 2:
            svd = TruncatedSVD(n_components=n, random_state=SEED).fit(Ztr.to_numpy())
            comp = svd.transform(Z.to_numpy())
            has = e.reindex(envs)[cols].notna().any(axis=1).to_numpy()
            comp[~has] = np.nan
            for i in range(n):
                out[f"ec_svd{i + 1}"] = comp[:, i]
        for i in range(N_EC):                       # same columns in every fold
            if f"ec_svd{i + 1}" not in out.columns:
                out[f"ec_svd{i + 1}"] = np.nan
        src = e["ec_source"].reindex(envs) if "ec_source" in e else pd.Series("missing", index=envs)
        for s in EC_SOURCES:
            out[f"ec_src_{s}"] = (src.fillna("missing") == s).astype(float).to_numpy()
    out.attrs["gdd_silk_med"] = g_silk
    out.index.name = "Env"
    return out


def build(train_df: pd.DataFrame, apply_df: pd.DataFrame, ctx: dict, fill: str | None = None) -> pd.DataFrame:
    if ctx.get("weather_daily") is None or ctx.get("env_table") is None:
        out = pd.DataFrame(index=apply_df.index)
        out.attrs["skipped"] = "weather_daily / env_table not found (farm files not cleaned yet)"
        return out
    envs = sorted(apply_df["Env"].unique())
    train_envs = sorted(train_df["Env"].unique())
    ef = env_features(envs, train_envs, train_df, ctx)
    if fill == "median":
        ef = ef.fillna(ef.loc[ef.index.isin(train_envs)].median())
    out = ef.reindex(apply_df["Env"].to_numpy())
    out.index = apply_df.index
    out.attrs["gdd_silk_med"] = ef.attrs.get("gdd_silk_med")
    out.attrs["env_features"] = ef
    return out
