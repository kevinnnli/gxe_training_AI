"""Reference models used to check the bench. Every model follows the Step-4 interface:

    fit_predict(train_df, test_df, ctx) -> one score per test_df row (higher = better in its Env)

train_df: yield_clean rows allowed for training in this fold.
test_df:  rows to predict; it has NO yield or trait columns.
ctx:      {'fold', 'seed', 'params', 'dna_std', 'dna_raw01', 'env_table', 'weather_daily',
           'env_ec', 'env_trial_info'} (missing files -> None)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.kernels import LAM, GaussDNA, get_kernel  # noqa: E402
from common.paths import add_step_folder  # noqa: E402

add_step_folder("03_target")
import targets as T  # noqa: E402

def kernel(ctx: dict) -> GaussDNA:
    return get_kernel(ctx["dna_std"])


def gauss_dna(train_df: pd.DataFrame, test_df: pd.DataFrame, ctx: dict) -> np.ndarray:
    """Gaussian DNA kernel ridge on each training hybrid's mean target (the prototype winner).
    Test hybrids without DNA get 0 (= average)."""
    p = ctx.get("params", {})
    tgt = T.make_target(train_df, p.get("target", T.DEFAULT_KIND), p.get("weighting", T.DEFAULT_WEIGHTING),
                        ctx.get("env_trial_info"))
    hy = T.hybrid_means(train_df, tgt)
    pred = kernel(ctx).fit_predict(hy.index, hy.to_numpy(), test_df["Hybrid_canon"], p.get("lam", LAM))
    mu = float(hy.mean())
    return np.nan_to_num(pred - mu, nan=0.0)


MODELS = {"gauss_dna": gauss_dna}
