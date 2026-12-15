"""5e - Farm twins: which past farms does each test farm resemble?

Env vector = 5b window weather stats + core soil + lat/lon + plant_doy, standardised with the
training Envs' means/SDs, missing -> training median. Similarity:

    S(e, e') = exp(-||v_e - v_e'||^2 / median_train_distance^2)

Outputs:
  data/processed/features/twins/<fold>.parquet   every (test Env, training Env) similarity, with
                                                 rank and top20 flag
  twin_weight(fold, test_env, train_df)          one weight per training row = similarity of the
                                                 row's Env to test_env (Step-6 sample_weight)
  env_novelty (feature)                          mean similarity to the top-5 twins (training Envs:
                                                 top-5 among the OTHER training Envs). Low = unusual
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import farm_feats as FF
from common.paths import PROCESSED_DIR

VERSION = "5e-1"
TOP_SAVE = 20
TOP_NOV = 5
WINDOW_COLS = [f"{w}_{s}" for w in ("early", "late_veg", "flower", "fill", "season")
               for s in ("tmax", "tmin", "hot30", "hot35", "rain", "dry_run", "vpd", "gwetroot", "gdd")]
STATIC_COLS = FF.SOIL + ["lat", "lon", "plant_doy"]


def twin_dir(ctx: dict) -> Path:
    return Path(ctx.get("feat_dir", PROCESSED_DIR / "features")) / "twins"


def similarity(ef: pd.DataFrame, train_envs: list) -> pd.DataFrame:
    """Env x training-Env similarity matrix."""
    cols = [c for c in WINDOW_COLS + STATIC_COLS if c in ef.columns]
    V = ef[cols].astype(float)
    tr = V.loc[V.index.isin(train_envs)]
    Z = (V - tr.mean()) / tr.std().replace(0, np.nan)
    Z = Z.fillna(((tr - tr.mean()) / tr.std().replace(0, np.nan)).median()).fillna(0.0)
    A, B = Z.to_numpy(), Z.loc[tr.index].to_numpy()
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)
    dtt = d2[np.ix_(V.index.isin(train_envs), np.arange(len(B)))]
    med = np.median(dtt[dtt > 0]) if (dtt > 0).any() else 1.0
    return pd.DataFrame(np.exp(-d2 / med), index=V.index, columns=tr.index)


def build(train_df: pd.DataFrame, apply_df: pd.DataFrame, ctx: dict, env_feats: pd.DataFrame | None = None) -> pd.DataFrame:
    out = pd.DataFrame(index=apply_df.index)
    if env_feats is None:
        if ctx.get("weather_daily") is None or ctx.get("env_table") is None:
            out.attrs["skipped"] = "weather_daily / env_table not found"
            return out
        env_feats = FF.env_features(sorted(apply_df["Env"].unique()), sorted(train_df["Env"].unique()), train_df, ctx)
    train_envs = sorted(train_df["Env"].unique())
    S = similarity(env_feats, train_envs)

    nov = {}
    for e in S.index:
        s = S.loc[e].drop(e, errors="ignore").sort_values(ascending=False)
        nov[e] = float(s.head(TOP_NOV).mean()) if len(s) else np.nan
    out["env_novelty"] = apply_df["Env"].map(nov).to_numpy(float)

    test_envs = sorted(set(apply_df.loc[apply_df["role"] == "test", "Env"]))
    if test_envs and ctx.get("fold"):
        long = (S.loc[test_envs].rename_axis("test_env").reset_index()
                .melt(id_vars="test_env", var_name="train_env", value_name="similarity"))
        long["rank"] = long.groupby("test_env")["similarity"].rank(ascending=False, method="first").astype(int)
        long["top20"] = long["rank"] <= TOP_SAVE
        long = long.sort_values(["test_env", "rank"]).reset_index(drop=True)
        d = twin_dir(ctx)
        d.mkdir(parents=True, exist_ok=True)
        long.to_parquet(d / f"{ctx['fold']}.parquet", index=False)
    return out


def twin_weight(fold: str, test_env: str, train_df: pd.DataFrame, ctx: dict | None = None) -> np.ndarray:
    """Weight per training row = similarity of the row's Env to test_env (0 if unknown)."""
    t = pd.read_parquet(twin_dir(ctx or {}) / f"{fold}.parquet")
    s = t[t["test_env"] == test_env].set_index("train_env")["similarity"]
    return train_df["Env"].map(s).fillna(0.0).to_numpy(float)
