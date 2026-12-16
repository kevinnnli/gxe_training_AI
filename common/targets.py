"""The training target: yield relative to its own field (Env).

    z = (yield - Env mean) / Env SD

+1 means one standard deviation above that field's average. The competition only scores the
ranking inside each Env, so differences between fields are removed.

Recompute z INSIDE each validation fold (on the training rows only): in masked folds, hidden
hybrids are removed from training Envs, which changes those Envs' mean and SD.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_HYBRIDS_PER_ENV = 10   # fewer hybrids -> the Env's spread is meaningless
MIN_ENV_SD = 1e-9


def within_env_zscore(df: pd.DataFrame, col: str = "Yield_Mg_ha", env_col: str = "Env",
                      min_hybrids: int = MIN_HYBRIDS_PER_ENV) -> tuple[np.ndarray, np.ndarray]:
    """Return (z, keep). keep is False for rows in Envs too small/flat to use as targets.

    Expects one row per (Env, hybrid), as in yield_clean.parquet (02_cleaners/clean_yield.py)."""
    grp = df.groupby(env_col)[col]
    n = grp.transform("count")
    mean = grp.transform("mean")
    sd = grp.transform("std")
    keep = (n >= min_hybrids) & sd.notna() & (sd > MIN_ENV_SD) & df[col].notna()
    z = ((df[col] - mean) / sd).where(keep)
    return z.to_numpy(dtype=float), keep.to_numpy(dtype=bool)
