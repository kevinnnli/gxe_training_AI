"""STEP 3 - Target: what the models learn to predict, and how much each field counts.

Every target is computed PER ENV, using ONLY the rows passed in (a fold's training rows), so it
can never see a test field. Fields that are too small or flat are skipped (keep = False).

    kind      z       (y - Env mean) / Env SD                       (default)
              rankit  within Env: rank -> (rank - 0.5)/n -> inverse normal CDF (ties: average)
              z_adj   z on Yield_adj (needs clean_yield.py --spatial)
    weighting none    every row weight 1
              rep_r   Env weight = clip(replicate agreement, 0.1, 1), spread over the Env's rows
                      so big Envs don't dominate: w_env / n_rows_in_env * mean_rows_per_env

    python 03_target/targets.py        # summary of the target variants on all training data
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import ENV_TRIAL_INFO, PROCESSED_DIR, YIELD_CLEAN  # noqa: E402

KINDS = ("z", "rankit", "z_adj")
WEIGHTINGS = ("none", "rep_r")
DEFAULT_KIND = "z"            # chosen on the bench (see results/bench_log.csv, §3.4 study)
DEFAULT_WEIGHTING = "none"
MIN_HYBRIDS = 10
MIN_SD = 1e-9
W_CLIP = (0.1, 1.0)


def _rankit(s: pd.Series) -> pd.Series:
    r = rankdata(s.to_numpy(), method="average")
    return pd.Series(norm.ppf((r - 0.5) / len(r)), index=s.index)


def env_weights(env_ids: pd.Series, env_info: pd.DataFrame | None) -> pd.Series:
    """w_env per Env: clip(env_rep_r, 0.1, 1); missing -> median of the available values."""
    envs = pd.Index(pd.unique(env_ids))
    if env_info is None or "env_rep_r" not in env_info.columns:
        return pd.Series(1.0, index=envs)
    r = env_info.set_index("Env")["env_rep_r"].reindex(envs)
    fill = env_info["env_rep_r"].median()
    return r.fillna(fill if pd.notna(fill) else 1.0).clip(*W_CLIP)


def make_target(df: pd.DataFrame, kind: str = DEFAULT_KIND, weighting: str = DEFAULT_WEIGHTING,
                env_info: pd.DataFrame | None = None) -> pd.DataFrame:
    """Returns df[['Env','Hybrid_canon','target','weight','keep']] aligned to df.index."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}")
    col = "Yield_adj" if kind == "z_adj" else "Yield_Mg_ha"
    if col not in df.columns:
        raise ValueError(f"target '{kind}' needs column {col} (run clean_yield.py --spatial for Yield_adj)")
    y = df[col].astype(float)
    ok = y.notna()
    g = y[ok].groupby(df.loc[ok, "Env"])
    n = g.transform("count").reindex(df.index)
    sd = g.transform("std").reindex(df.index)
    keep = ok & (n >= MIN_HYBRIDS) & sd.notna() & (sd > MIN_SD)
    if kind == "rankit":
        t = pd.Series(np.nan, index=df.index)
        if keep.any():
            t[keep] = y[keep].groupby(df.loc[keep, "Env"], group_keys=False).apply(_rankit)
    else:
        mean = g.transform("mean").reindex(df.index)
        t = ((y - mean) / sd).where(keep)
    out = pd.DataFrame({"Env": df["Env"], "Hybrid_canon": df["Hybrid_canon"], "target": t,
                        "weight": np.where(keep, 1.0, 0.0), "keep": keep.to_numpy()}, index=df.index)
    if weighting == "rep_r" and keep.any():
        kept_env = df.loc[keep, "Env"]
        w_env = env_weights(kept_env, env_info)
        n_rows = kept_env.value_counts()
        w = kept_env.map(w_env) / kept_env.map(n_rows) * n_rows.mean()
        out.loc[keep, "weight"] = w.to_numpy()
    return out


def hybrid_means(df: pd.DataFrame, tgt: pd.DataFrame) -> pd.Series:
    """Weighted mean target per hybrid (what the DNA models train on)."""
    k = tgt[tgt["keep"]]
    w = k["weight"]
    s = (k["target"] * w).groupby(k["Hybrid_canon"]).sum()
    return s / w.groupby(k["Hybrid_canon"]).sum()


def to_yield(score, env_ids, ref_train_df: pd.DataFrame) -> np.ndarray:
    """Model scores -> Mg/ha for the submission file.

    Per Env: z-score the scores, then yield = overall training mean + z * median within-Env SD
    (both from ref_train_df). Pearson within Env is unchanged; values just look realistic."""
    s = pd.Series(np.asarray(score, dtype=float))
    env = pd.Series(np.asarray(env_ids))
    g = s.groupby(env)
    sd = g.transform("std").replace(0, np.nan)
    z = ((s - g.transform("mean")) / sd).fillna(0.0)
    y = ref_train_df["Yield_Mg_ha"]
    within_sd = float(y.groupby(ref_train_df["Env"]).std().median())
    return (float(y.mean()) + z * within_sd).to_numpy()


def main() -> int:
    yc = pd.read_parquet(PROCESSED_DIR / YIELD_CLEAN)
    info = pd.read_parquet(PROCESSED_DIR / ENV_TRIAL_INFO)
    print(f"yield_clean: {len(yc):,} rows, {yc.Env.nunique()} Envs")
    for kind in KINDS:
        if kind == "z_adj" and "Yield_adj" not in yc.columns:
            print(f"  {kind:<7} skipped (no Yield_adj; run clean_yield.py --spatial)")
            continue
        for w in WEIGHTINGS:
            t = make_target(yc, kind, w, info)
            k = t[t.keep]
            print(f"  {kind:<7} weighting={w:<6} usable rows {len(k):,} in {k.Env.nunique()} Envs; "
                  f"target mean {k.target.mean():+.3f} sd {k.target.std():.3f}; "
                  f"weight min/median/max {k.weight.min():.2f}/{k.weight.median():.2f}/{k.weight.max():.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
