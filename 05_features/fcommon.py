"""Pieces shared by the Step-5 feature builders.

Builder contract:  build(train_df, apply_df, ctx) -> DataFrame indexed like apply_df
    apply_df has a `role` column: "train" (rows also in train_df) or "test".
    Yield-trained parts are fitted on train_df only. A train row's value comes from a fit that
    excluded its hybrid's inner fold (OOF rule, GroupKFold(5) on Hybrid_canon); test rows use a
    fit on all of train_df.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.kernels import N_INNER, inner_folds  # noqa: E402
from common.keys import UNKNOWN  # noqa: E402
from common.paths import add_step_folder  # noqa: E402

add_step_folder("03_target")
import targets as T  # noqa: E402

MIN_ENV_ROWS = 10


def fold_target(train_df: pd.DataFrame, ctx: dict) -> pd.Series:
    """Hybrid mean of the Step-3 target (default kind/weighting chosen on the bench)."""
    tgt = T.make_target(train_df, T.DEFAULT_KIND, T.DEFAULT_WEIGHTING, ctx.get("env_trial_info"))
    return T.hybrid_means(train_df, tgt)


def trait_hybrid_means(train_df: pd.DataFrame, col: str) -> pd.Series:
    """Hybrid mean of the within-Env z-score of a secondary trait (Envs with >= 10 values)."""
    d = train_df[["Env", "Hybrid_canon", col]].dropna()
    g = d.groupby("Env")[col]
    n, sd = g.transform("count"), g.transform("std")
    ok = (n >= MIN_ENV_ROWS) & (sd > 1e-9)
    z = (d[col] - g.transform("mean")) / sd
    return z[ok].groupby(d.loc[ok, "Hybrid_canon"]).mean()


def mean_env_r(env, x, y, min_n: int = MIN_ENV_ROWS) -> float:
    """Mean over Envs of Pearson(x, y) inside each Env (Envs with < min_n complete rows skipped)."""
    d = pd.DataFrame({"Env": np.asarray(env), "x": np.asarray(x, float), "y": np.asarray(y, float)}).dropna()
    rs = [g["x"].corr(g["y"]) for _, g in d.groupby("Env", sort=True) if len(g) >= min_n]
    rs = [r for r in rs if pd.notna(r)]
    return float(np.mean(rs)) if rs else np.nan


def is_train(apply_df: pd.DataFrame) -> np.ndarray:
    return (apply_df["role"] == "train").to_numpy()


def oof_rows(apply_df: pd.DataFrame, oof: pd.Series, full: pd.Series) -> np.ndarray:
    """Per row: OOF value for train rows, full-fit value for test rows (NaN if unknown)."""
    h = apply_df["Hybrid_canon"]
    return np.where(is_train(apply_df), h.map(oof).to_numpy(float), h.map(full).to_numpy(float))


def hybrid_parents(df: pd.DataFrame) -> pd.DataFrame:
    """Hybrid_canon -> Parent1_orig, Parent2_orig (first seen)."""
    return (df[["Hybrid_canon", "Parent1_orig", "Parent2_orig"]].drop_duplicates("Hybrid_canon")
            .set_index("Hybrid_canon"))


def parent_stats(values: pd.Series, parents: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(sum, count) of a per-hybrid value for every parent, counting both positions."""
    p = parents.reindex(values.index)
    long = pd.concat([pd.DataFrame({"p": p["Parent1_orig"], "v": values}),
                      pd.DataFrame({"p": p["Parent2_orig"], "v": values})])
    long = long[long["p"].notna() & (long["p"] != UNKNOWN) & long["v"].notna()]
    g = long.groupby("p")["v"]
    return g.sum(), g.count()


def parent_feature(apply_df: pd.DataFrame, hy: pd.Series, parents: pd.DataFrame, folds: pd.Series,
                   k: float, default: float) -> tuple[np.ndarray, np.ndarray]:
    """Per row (parent1 value, parent2 value) = sum / (n + k) over training hybrids with that parent.
    Train rows use only hybrids from the OTHER inner folds; unseen parents -> default."""
    tr = is_train(apply_df)
    p1 = apply_df["Parent1_orig"].to_numpy(object)
    p2 = apply_df["Parent2_orig"].to_numpy(object)
    out1 = np.full(len(apply_df), default, float)
    out2 = np.full(len(apply_df), default, float)

    def table(vals: pd.Series) -> pd.Series:
        s, n = parent_stats(vals, parents)
        return s / (n + k)

    full = table(hy)
    m = ~tr
    out1[m] = pd.Series(p1[m]).map(full).fillna(default).to_numpy()
    out2[m] = pd.Series(p2[m]).map(full).fillna(default).to_numpy()
    fold_of_row = apply_df["Hybrid_canon"].map(folds).to_numpy()
    for f in range(N_INNER):
        rows = tr & (fold_of_row == f)
        if not rows.any():
            continue
        t = table(hy[folds.reindex(hy.index).to_numpy() != f])
        out1[rows] = pd.Series(p1[rows]).map(t).fillna(default).to_numpy()
        out2[rows] = pd.Series(p2[rows]).map(t).fillna(default).to_numpy()
    return out1, out2


def train_folds(hy: pd.Series) -> pd.Series:
    return inner_folds(hy.index)


# ------------------------------------------------------------------------------------------
# Weather per Env, indexed by days after planting
# ------------------------------------------------------------------------------------------
class EnvWeather:
    """Daily weather of one Env from DAP 0 onward, as numpy arrays (for fast windows)."""

    def __init__(self, d: pd.DataFrame):
        d = d[d["DAP"] >= 0].sort_values("DAP")
        self.dap = d["DAP"].to_numpy(int)
        self.cols = {c: d[c].to_numpy(float) for c in d.columns if c not in ("Env", "Date", "DAP")}
        self.cum = d["cum_GDD"].to_numpy(float)

    def gdd_at(self, dap) -> np.ndarray:
        dap = np.asarray(dap, float)
        out = np.full(len(dap), np.nan)
        ok = np.isfinite(dap) & (dap >= 0)
        i = np.searchsorted(self.dap, np.round(dap[ok]).astype(int))
        good = i < len(self.dap)
        vals = np.full(ok.sum(), np.nan)
        vals[good] = self.cum[i[good]]
        out[ok] = vals
        return out

    def dap_of_gdd(self, gdd) -> tuple[np.ndarray, np.ndarray]:
        """First DAP with cum_GDD >= gdd; (dap, truncated) where truncated = never reached."""
        gdd = np.asarray(gdd, float)
        c = np.maximum.accumulate(np.nan_to_num(self.cum, nan=0.0))
        i = np.searchsorted(c, gdd, side="left")
        trunc = i >= len(c)
        i = np.minimum(i, len(c) - 1)
        dap = self.dap[i].astype(float)
        dap[~np.isfinite(gdd)] = np.nan
        return dap, trunc

    def window(self, lo_dap: float, hi_dap: float) -> np.ndarray:
        return (self.dap >= lo_dap) & (self.dap <= hi_dap)


def weather_by_env(weather: pd.DataFrame | None) -> dict:
    if weather is None or weather.empty:
        return {}
    return {e: EnvWeather(d) for e, d in weather.groupby("Env", sort=True)}


def longest_run(flags: np.ndarray) -> float:
    """Longest run of 1s (NaN treated as 0)."""
    best = cur = 0
    for v in np.nan_to_num(flags, nan=0.0):
        cur = cur + 1 if v >= 0.5 else 0
        best = max(best, cur)
    return float(best)
