"""5d - Novelty: how new each hybrid is for the model of this fold.

  sim_max       highest Gaussian-kernel DNA similarity to a training hybrid
  sim_top5      mean of the 5 highest similarities
  parents_seen  0 / 1 / 2 parents found among training hybrids
  is_seen       1 if the exact hybrid is in training

Test rows are compared with all training hybrids. Train rows are compared with the training
hybrids of the OTHER inner folds (the same ones their OOF DNA score came from), so is_seen is 0
for every train row by design. These feed the "shrink unknowns" step (Step 7) and may be model inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import fcommon as C
from common.kernels import N_INNER, get_kernel
from common.keys import UNKNOWN

VERSION = "5d-1"
TOP = 5


def _sims(K, train_h: pd.Index, apply_h: pd.Index, med: float) -> pd.DataFrame:
    ok_t = train_h[K.has(train_h)]
    ok_a = apply_h[K.has(apply_h)]
    out = pd.DataFrame(np.nan, index=apply_h, columns=["sim_max", "sim_top5"])
    if len(ok_t) == 0 or len(ok_a) == 0:
        return out
    S = K.similarity(ok_t, ok_a, med)
    top = -np.sort(-np.partition(S, -min(TOP, S.shape[1]), axis=1)[:, -min(TOP, S.shape[1]):], axis=1)
    out.loc[ok_a, "sim_max"] = top[:, 0]
    out.loc[ok_a, "sim_top5"] = top.mean(axis=1)
    return out


def _parents_seen(rows: pd.DataFrame, train_rows: pd.DataFrame) -> np.ndarray:
    par = set(train_rows["Parent1"].to_numpy(object)) | set(train_rows["Parent2"].to_numpy(object))
    par.discard(UNKNOWN)
    return (np.fromiter((p in par for p in rows["Parent1"].to_numpy(object)), bool, len(rows)).astype(int)
            + np.fromiter((p in par for p in rows["Parent2"].to_numpy(object)), bool, len(rows)).astype(int))


def build(train_df: pd.DataFrame, apply_df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=apply_df.index, columns=["sim_max", "sim_top5", "parents_seen", "is_seen"])
    hy_all = pd.Index(sorted(train_df["Hybrid_canon"].unique()))
    folds = C.inner_folds(hy_all)
    tr = C.is_train(apply_df)
    dna = ctx.get("dna_std")
    K = get_kernel(dna) if dna is not None else None
    med = K.bandwidth(K.ids(hy_all[K.has(hy_all)])) if K is not None else None

    # test rows: against every training hybrid
    te_rows = apply_df[~tr]
    if len(te_rows):
        if K is not None:
            s = _sims(K, hy_all, pd.Index(te_rows["Hybrid_canon"].unique()), med)
            out.loc[~tr, ["sim_max", "sim_top5"]] = s.reindex(te_rows["Hybrid_canon"]).to_numpy()
        out.loc[~tr, "parents_seen"] = _parents_seen(te_rows, train_df)
        out.loc[~tr, "is_seen"] = te_rows["Hybrid_canon"].isin(set(hy_all)).astype(float).to_numpy()

    # train rows: against the other inner folds
    fold_of = apply_df["Hybrid_canon"].map(folds).to_numpy()
    hfold = folds.reindex(train_df["Hybrid_canon"]).to_numpy()
    for f in range(N_INNER):
        rows = tr & (fold_of == f)
        if not rows.any():
            continue
        other = train_df[hfold != f]
        r = apply_df[rows]
        if K is not None:
            s = _sims(K, pd.Index(other["Hybrid_canon"].unique()), pd.Index(r["Hybrid_canon"].unique()), med)
            out.loc[rows, ["sim_max", "sim_top5"]] = s.reindex(r["Hybrid_canon"]).to_numpy()
        out.loc[rows, "parents_seen"] = _parents_seen(r, other)
        out.loc[rows, "is_seen"] = 0.0
    return out
