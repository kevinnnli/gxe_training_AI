"""STEP 4 - Scoring: the competition metric, per novelty group, and the "is it really better?" rule.

    env_r        Pearson(truth, pred) inside each Env; NaN if < 3 rows or constant truth/pred
    fold_score   mean env_r over the fold's Envs (NaN Envs excluded; also reported as 0)
    category_r   the same, using only the rows of one novelty group inside each Env
    score_2026w  sum over groups of 2026 share x category_r (missing groups skipped, weights renormalised)
    BENCH        mean fold_score over the 8 main folds  <- the headline number
    compare      paired bootstrap over Envs: keep a change only if gain > 0 and p_better >= 0.90.
                 Bootstrap gains within +-0.0005 count as ties (half better), so a change that
                 makes no real difference gets p_better ~0.5 instead of a coin-flip 0..1
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.novelty import CATEGORIES, SHARE_2026  # noqa: E402

MIN_ROWS = 3
P_KEEP = 0.90
TIE = 5e-4      # bootstrap gains within +-TIE count as half better, half worse (no real change)


def _pearson(t: np.ndarray, p: np.ndarray) -> float:
    if len(t) < MIN_ROWS:
        return np.nan
    t = t - t.mean()
    p = p - p.mean()
    den = np.sqrt((t * t).sum() * (p * p).sum())
    return float((t * p).sum() / den) if den > 1e-12 else np.nan


def env_r(df: pd.DataFrame, truth: str = "truth", pred: str = "pred") -> pd.Series:
    """Pearson per Env (index = Env)."""
    out = {e: _pearson(g[truth].to_numpy(float), g[pred].to_numpy(float))
           for e, g in df.groupby("Env", sort=True)}
    return pd.Series(out, name="r", dtype=float)


def fold_score(df: pd.DataFrame) -> dict:
    r = env_r(df)
    return {"r": float(r.mean()) if r.notna().any() else np.nan,
            "r_nan_as_0": float(r.fillna(0).mean()) if len(r) else np.nan,
            "n_env": int(len(r)), "nan_envs": sorted(r.index[r.isna()])}


def category_r(df: pd.DataFrame) -> dict:
    """{group: mean over Envs of r using only that group's rows in each Env}."""
    out = {}
    for c in CATEGORIES:
        d = df[df["novelty"] == c]
        r = env_r(d) if len(d) else pd.Series(dtype=float)
        out[c] = float(r.mean()) if r.notna().any() else np.nan
    return out


def score_2026w(cat: dict) -> float:
    w = {c: SHARE_2026[c] for c in CATEGORIES if pd.notna(cat.get(c))}
    if not w:
        return np.nan
    tot = sum(w.values())
    return float(sum(SHARE_2026[c] / tot * cat[c] for c in w))


def per_env_table(oof: pd.DataFrame) -> pd.DataFrame:
    """One row per (fold, Env) with r: what compare() pairs up."""
    rows = []
    for f, d in oof.groupby("fold", sort=True):
        r = env_r(d)
        rows.append(pd.DataFrame({"fold": f, "Env": r.index, "r": r.to_numpy()}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["fold", "Env", "r"])


def compare(oof_new: pd.DataFrame, oof_old: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> dict:
    """Paired bootstrap over (fold, Env): gain = mean(r_new) - mean(r_old)."""
    a = per_env_table(oof_new).set_index(["fold", "Env"])["r"]
    b = per_env_table(oof_old).set_index(["fold", "Env"])["r"]
    both = pd.concat([a.rename("new"), b.rename("old")], axis=1).dropna()
    if both.empty:
        return {"gain": np.nan, "lo90": np.nan, "hi90": np.nan, "p_better": np.nan, "n_env": 0, "kept": False}
    d = (both["new"] - both["old"]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    gain = float(d.mean())
    p_better = float((boots > TIE).mean() + 0.5 * (np.abs(boots) <= TIE).mean())
    return {"gain": gain, "lo90": float(np.quantile(boots, 0.05)), "hi90": float(np.quantile(boots, 0.95)),
            "p_better": p_better, "n_env": int(len(d)), "kept": bool(gain > 0 and p_better >= P_KEEP)}
