"""5a - DNA features.

  dna_gauss              Gaussian kernel ridge (lam 0.3, bandwidth = median training distance) on
                         each hybrid's mean Step-3 target                         yield-trained -> OOF
  dna_pc1..dna_pc100     PCA of dna_std, fitted on ALL hybrids (DNA only)        not yield-trained
  het_rate               share of SNPs coded 0.5 in dna_raw01                    not yield-trained
  parent1_gca/2_gca      per-parent mean target over training hybrids with that parent, shrunk:
                         sum / (n + 5); unseen -> 0                               yield-trained -> OOF
  parent_dna_mean1/2     per-parent mean of the OOF dna_gauss over all hybrids (train + test +
                         template): DNA-model predictions, so it exists for unseen crosses. A train
                         row's value uses only fits without its inner fold        fold-safe
  tester                 Parent2_orig if among the 10 most common testers in training, else "other"
  dna_trait_silk/height/moist   the same kernel model on the hybrid mean of the within-Env z-score
                         of Silk_DAP_days / Plant_Height_cm / Grain_Moisture     yield-trained -> OOF
Parent features use the original order: parent1 = line, parent2 = tester (usually).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import fcommon as C
from common.kernels import LAM, N_INNER, get_kernel, oof_and_full

VERSION = "5a-2"
N_PCS = 100
GCA_K = 5.0
N_TESTERS = 10
TRAITS = {"dna_trait_silk": "Silk_DAP_days", "dna_trait_height": "Plant_Height_cm",
          "dna_trait_moist": "Grain_Moisture"}
_PCS: dict = {}


def dna_pcs(dna_std: pd.DataFrame, n: int = N_PCS) -> pd.DataFrame:
    """PCA scores of every hybrid (DNA only, computed once). Signs fixed for determinism."""
    key = (id(dna_std), n)
    if key not in _PCS:
        X = dna_std.to_numpy(np.float64)
        X = X - X.mean(axis=0)
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        n = min(n, len(s))
        sign = np.sign(Vt[np.arange(n), np.abs(Vt[:n]).argmax(axis=1)])
        scores = U[:, :n] * s[:n] * sign
        _PCS.clear()
        _PCS[key] = pd.DataFrame(scores.astype(np.float32), index=dna_std.index,
                                 columns=[f"dna_pc{i + 1}" for i in range(n)])
    return _PCS[key]


def parent_dna_mean(K, hy: pd.Series, folds: pd.Series, oof: pd.Series, apply_df: pd.DataFrame,
                    pool, parents: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per row (parent1, parent2) mean of the OOF dna_gauss of every hybrid with that parent.

    Test rows: training hybrids give their OOF value, other hybrids a fit on all training hybrids.
    Train rows in inner fold f: the same, but every value comes from a fit WITHOUT fold f
    (a sibling in fold g uses a fit without f and g), so the row's own yield is never used, not
    even through its siblings' scores."""
    pool = pd.Index(pd.unique(pd.Index(pool).append(hy.index)))
    fold_of = folds.reindex(hy.index).to_numpy()
    idx = hy.index
    y = hy.to_numpy()

    cache: dict = {}

    def fit(drop: set) -> pd.Series:
        key = tuple(sorted(drop))
        if key not in cache:
            keep = ~np.isin(fold_of, list(drop))
            cache[key] = pd.Series(K.fit_predict(idx[keep], y[keep], pool, LAM), index=pool)
        return cache[key]

    def means(vals: pd.Series) -> pd.Series:
        s, n = C.parent_stats(vals.dropna(), parents)
        return s / n

    def put(rows, pm, o1, o2):
        o1[rows] = apply_df.loc[rows, "Parent1_orig"].map(pm).to_numpy(float)
        o2[rows] = apply_df.loc[rows, "Parent2_orig"].map(pm).to_numpy(float)

    o1 = np.full(len(apply_df), np.nan)
    o2 = np.full(len(apply_df), np.nan)
    full = fit(set())
    test_vals = full.copy()
    test_vals[oof.index] = oof
    row_fold = apply_df["Hybrid_canon"].map(folds).to_numpy(float)
    tr = C.is_train(apply_df)
    put(~tr | np.isnan(row_fold), means(test_vals), o1, o2)
    for f in range(N_INNER):
        rows = tr & (row_fold == f)
        if not rows.any():
            continue
        v = fit({f}).copy()
        for g in range(N_INNER):
            if g != f:
                hg = idx[fold_of == g]
                v[hg] = fit({f, g})[hg]
        put(rows, means(v), o1, o2)
    return o1, o2


def build(train_df: pd.DataFrame, apply_df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    out: dict = {}                      # column -> values (one DataFrame at the end)
    blocks: list[pd.DataFrame] = []
    dna = ctx.get("dna_std")
    hy = C.fold_target(train_df, ctx)
    folds = C.train_folds(hy)
    parents = pd.concat([C.hybrid_parents(train_df), C.hybrid_parents(apply_df)])
    parents = parents[~parents.index.duplicated()]
    info = {}

    if dna is not None:
        K = get_kernel(dna)
        apply_h = apply_df["Hybrid_canon"]
        oof, full = oof_and_full(K, hy, apply_h, LAM, folds)
        out["dna_gauss"] = C.oof_rows(apply_df, oof, full)
        info["dna_gauss_oof"] = (oof, hy)

        # parent_dna_mean: mean OOF dna_gauss per parent over train + test + template hybrids
        tmpl = ctx.get("template_keys")
        if tmpl is not None:
            parents = pd.concat([parents, C.hybrid_parents(tmpl)])
            parents = parents[~parents.index.duplicated()]
        extra = pd.Series(tmpl["Hybrid_canon"].unique()) if tmpl is not None else pd.Series([], dtype=object)
        p1, p2 = parent_dna_mean(K, hy, folds, oof, apply_df, pd.concat([pd.Series(apply_h.to_numpy()), extra]),
                                 parents)
        out["parent_dna_mean1"], out["parent_dna_mean2"] = p1, p2

        for name, col in TRAITS.items():
            th = C.trait_hybrid_means(train_df, col) if col in train_df.columns else pd.Series(dtype=float)
            if len(th) >= 10:
                o, f = oof_and_full(K, th, apply_h, LAM, C.inner_folds(th.index))
                out[name] = C.oof_rows(apply_df, o, f)
            else:
                out[name] = np.nan

        pcs = dna_pcs(dna)
        blocks.append(pd.DataFrame(pcs.reindex(apply_h.to_numpy()).to_numpy(), index=apply_df.index,
                                   columns=pcs.columns))
    raw = ctx.get("dna_raw01")
    if raw is not None:
        het = pd.Series((np.isclose(raw.to_numpy(), 0.5)).mean(axis=1), index=raw.index)
        out["het_rate"] = apply_df["Hybrid_canon"].map(het).to_numpy(float)

    g1, g2 = C.parent_feature(apply_df, hy, parents, folds, GCA_K, 0.0)
    out["parent1_gca"], out["parent2_gca"] = g1, g2
    top = train_df["Parent2_orig"].value_counts().sort_index().sort_values(ascending=False, kind="stable")
    top = set(top.index[:N_TESTERS])
    out["tester"] = apply_df["Parent2_orig"].where(apply_df["Parent2_orig"].isin(top), "other").astype(str).to_numpy()
    res = pd.concat([pd.DataFrame(out, index=apply_df.index), *blocks], axis=1)
    res.attrs["info"] = info
    return res
