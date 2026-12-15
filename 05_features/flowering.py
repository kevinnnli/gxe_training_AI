"""5c - Flowering timing: each hybrid's own flowering date on each farm, and its weather then.

  1. Training target per (Env, hybrid): gdd_to_silk = cum_GDD at DAP = Silk_DAP_days
     (heat units to flowering travel across climates better than days).
  2. Gaussian DNA kernel -> hybrid mean gdd_to_silk (OOF for train rows); hybrids without DNA use
     the mean of their parents' values, else the training mean.
  3. Per (Env, hybrid): pred_silk_dap = first DAP with the Env's cum_GDD >= predicted gdd_to_silk
       flw   = pred_silk_dap -7 .. +7 : max T2M_MAX, hot35 days, mean VPD, rain, mean GWETROOT
       gfill = pred_silk_dap +7 .. +60: the same + total GDD
       *_truncated = 1 when the weather (or the season) ends first
  4. *_rel = feature - its Env's mean over the hybrids in that Env: the score only rewards
     ranking inside a farm, so how a hybrid's conditions DIFFER from its neighbours' is the signal.
  5. Checks (attrs): held-out r of gdd_to_silk, per-Env r of pred_silk_dap vs observed silking.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import fcommon as C
from common.kernels import LAM, get_kernel, inner_folds, oof_and_full

VERSION = "5c-1"
FLW = (-7, 7)
GFILL = (7, 60)
STATS = ["tmax_max", "hot35", "vpd", "rain", "gwetroot"]
WIN_COLS = ([f"flw_{s}" for s in STATS] + ["flw_truncated"] + [f"gfill_{s}" for s in STATS + ["gdd"]]
            + ["gfill_truncated"])
REL_SRC = ["pred_gdd_to_silk", "pred_silk_dap"] + [c for c in WIN_COLS if not c.endswith("truncated")]
COLUMNS = ["pred_gdd_to_silk", "pred_silk_dap", "silk_not_reached"] + WIN_COLS + [f"{c}_rel" for c in REL_SRC]


def gdd_to_silk(train_df: pd.DataFrame, wx: dict) -> pd.Series:
    """Observed heat units to silking per training row (NaN where silk or weather is missing)."""
    out = pd.Series(np.nan, index=train_df.index)
    d = train_df[["Env", "Silk_DAP_days"]].copy()
    d["Silk_DAP_days"] = pd.to_numeric(d["Silk_DAP_days"], errors="coerce")
    d = d.dropna()
    for env, g in d.groupby("Env", sort=True):
        if env in wx and len(wx[env].dap):
            out.loc[g.index] = wx[env].gdd_at(g["Silk_DAP_days"].to_numpy())
    return out


def _window(w: C.EnvWeather, lo: float, hi: float, with_gdd: bool) -> dict:
    m = w.window(lo, hi)
    c = w.cols

    def agg(f, col):
        if col not in c:
            return np.nan
        x = c[col][m]
        return float(f(x)) if np.isfinite(x).any() else np.nan
    r = {"tmax_max": agg(np.nanmax, "T2M_MAX"), "hot35": agg(np.nansum, "hot35"), "vpd": agg(np.nanmean, "VPD"),
         "rain": agg(np.nansum, "PRECTOTCORR"), "gwetroot": agg(np.nanmean, "GWETROOT"),
         "truncated": float(len(w.dap) == 0 or w.dap.max() < hi)}
    if with_gdd:
        r["gdd"] = agg(np.nansum, "GDD")
    return r


def build(train_df: pd.DataFrame, apply_df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=apply_df.index)
    if ctx.get("weather_daily") is None or "Silk_DAP_days" not in train_df.columns:
        out.attrs["skipped"] = "weather_daily not found (farm files not cleaned yet)"
        return out
    wx = C.weather_by_env(ctx["weather_daily"])
    obs = gdd_to_silk(train_df, wx)
    hy = obs.groupby(train_df["Hybrid_canon"]).mean().dropna()
    if len(hy) < 10:        # same columns as the other folds, all NaN
        out = pd.DataFrame(np.nan, index=apply_df.index, columns=COLUMNS)
        out.attrs["skipped"] = "too few training rows with silking date and weather"
        return out
    checks = {}
    folds = inner_folds(hy.index)
    pred_row = np.full(len(apply_df), np.nan)
    if ctx.get("dna_std") is not None:
        oof, full = oof_and_full(get_kernel(ctx["dna_std"]), hy, apply_df["Hybrid_canon"], LAM, folds)
        pred_row = C.oof_rows(apply_df, oof, full)
        ho = pd.concat([oof.rename("p"), hy.rename("o")], axis=1).dropna()
        checks["heldout_r_gdd_to_silk"] = float(ho["p"].corr(ho["o"])) if len(ho) > 2 else np.nan
    # parent-mean fallback (plain mean, OOF for train rows), then the training mean
    parents = pd.concat([C.hybrid_parents(train_df), C.hybrid_parents(apply_df)])
    parents = parents[~parents.index.duplicated()]
    p1, p2 = C.parent_feature(apply_df, hy, parents, folds, 0.0, np.nan)
    both = np.vstack([p1, p2])
    n_ok = np.isfinite(both).sum(axis=0)
    fallback = np.where(n_ok > 0, np.nansum(both, axis=0) / np.maximum(n_ok, 1), np.nan)
    pred_row = np.where(np.isfinite(pred_row), pred_row, fallback)
    pred_row = np.where(np.isfinite(pred_row), pred_row, float(hy.mean()))
    out["pred_gdd_to_silk"] = pred_row

    # predicted silking day and the two windows, per unique (Env, day)
    dap = np.full(len(apply_df), np.nan)
    trunc = np.zeros(len(apply_df))
    envs = apply_df["Env"].to_numpy(object)
    for env in pd.unique(envs):
        rows = envs == env
        if env in wx and len(wx[env].dap):
            dap[rows], t = wx[env].dap_of_gdd(pred_row[rows])
            trunc[rows] = t
    out["pred_silk_dap"] = dap
    out["silk_not_reached"] = trunc
    cache = {}
    for env, d in pd.DataFrame({"Env": envs, "d": dap}).dropna().drop_duplicates().itertuples(index=False):
        w = wx.get(env)
        if w is None:
            continue
        f = _window(w, d + FLW[0], d + FLW[1], False)
        g = _window(w, d + GFILL[0], d + GFILL[1], True)
        cache[(env, d)] = {**{f"flw_{k}": v for k, v in f.items()}, **{f"gfill_{k}": v for k, v in g.items()}}
    cols = WIN_COLS
    vals = np.full((len(apply_df), len(cols)), np.nan)
    for i, k in enumerate(zip(envs, dap)):
        r = cache.get(k)
        if r is not None:
            vals[i] = [r[c] for c in cols]
    out = pd.concat([out, pd.DataFrame(vals, index=apply_df.index, columns=cols)], axis=1)

    rel_src = REL_SRC
    env_mean = out[rel_src].groupby(envs).transform("mean")
    out = pd.concat([out, (out[rel_src] - env_mean.to_numpy()).add_suffix("_rel")], axis=1)

    # sanity: predicted vs observed silking day per Env (train rows, OOF predictions)
    tr = C.is_train(apply_df)
    if "Silk_DAP_days" in apply_df.columns:
        obs_silk = pd.to_numeric(apply_df.loc[tr, "Silk_DAP_days"], errors="coerce").to_numpy()
        checks["env_r_pred_silk_dap"] = C.mean_env_r(envs[tr], dap[tr], obs_silk)
    out = out[COLUMNS]
    out.attrs.update(checks)       # set last: concat does not carry attrs
    return out
