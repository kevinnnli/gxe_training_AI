"""Gaussian DNA kernel ridge: the prototype's best model, shared by the bench and the features.

    d(i, j) = squared Euclidean distance between hybrids' standardised SNP vectors
    K(i, j) = exp(-d(i, j) / median of d over TRAINING hybrid pairs)
    fit     : (K_train + lam * I) c = y - mean(y)
    predict : K(apply, train) @ c + mean(y)

The distance matrix uses DNA only, so it is computed once for all hybrids (2026 ones included).
The bandwidth (median) and everything that touches y is computed from the training hybrids of
each fit. Hybrids without DNA get NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import solve

SEED = 42
LAM = 0.3
N_INNER = 5


class GaussDNA:
    def __init__(self, dna_std: pd.DataFrame):
        self.hybrids = pd.Index(dna_std.index)
        self.pos = {h: i for i, h in enumerate(self.hybrids)}
        X = dna_std.to_numpy(dtype=np.float64)
        sq = (X ** 2).sum(axis=1)
        D = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
        np.maximum(D, 0, out=D)
        np.fill_diagonal(D, 0)
        self.D = D.astype(np.float32)

    # ---------------------------------------------------------------- helpers
    def has(self, hybrids) -> np.ndarray:
        return np.fromiter((h in self.pos for h in hybrids), dtype=bool, count=len(hybrids))

    def ids(self, hybrids) -> np.ndarray:
        return np.array([self.pos[h] for h in hybrids], dtype=np.int64)

    def bandwidth(self, a: np.ndarray) -> float:
        Daa = self.D[np.ix_(a, a)]
        iu = np.triu_indices(len(a), 1)
        d = Daa[iu]
        d = d[d > 0]
        return float(np.median(d)) if len(d) else 1.0

    def similarity(self, train_h, apply_h, med: float | None = None) -> np.ndarray:
        """K(apply, train) for hybrids that all have DNA."""
        a, b = self.ids(train_h), self.ids(apply_h)
        med = med if med is not None else self.bandwidth(a)
        return np.exp(-self.D[np.ix_(b, a)].astype(np.float64) / med)

    # ---------------------------------------------------------------- fit / predict
    def fit_predict(self, train_h, y, apply_h, lam: float = LAM) -> np.ndarray:
        """Train on (hybrid, value) pairs, predict for apply_h (NaN where no DNA)."""
        train_h = pd.Index(train_h)
        y = np.asarray(y, dtype=np.float64)
        ok = self.has(train_h) & np.isfinite(y)
        a = self.ids(train_h[ok])
        yv = y[ok]
        out = np.full(len(apply_h), np.nan)
        if len(a) < 2:
            return out
        med = self.bandwidth(a)
        K = np.exp(-self.D[np.ix_(a, a)].astype(np.float64) / med)
        K[np.diag_indices_from(K)] += lam
        mu = yv.mean()
        c = solve(K, yv - mu, assume_a="pos", check_finite=False)
        apply_h = pd.Index(apply_h)
        hb = self.has(apply_h)
        if hb.any():
            b = self.ids(apply_h[hb])
            out[hb] = np.exp(-self.D[np.ix_(b, a)].astype(np.float64) / med) @ c + mu
        return out


_CACHE: dict = {}


def get_kernel(dna_std: pd.DataFrame) -> GaussDNA:
    """One distance matrix per DNA table per process (DNA only, so every fold shares it)."""
    if dna_std is None:
        raise ValueError("dna_std.parquet not found: run 02_cleaners/clean_dna.py")
    key = id(dna_std)
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = GaussDNA(dna_std)
    return _CACHE[key]


def inner_folds(hybrids, k: int = N_INNER, seed: int = SEED) -> pd.Series:
    """Hybrid -> inner fold 0..k-1 (GroupKFold on Hybrid_canon, seeded, stable order)."""
    h = np.array(sorted(pd.unique(pd.Index(hybrids))), dtype=object)
    perm = np.random.default_rng(seed).permutation(len(h))
    return pd.Series(np.arange(len(h)) % k, index=h[perm]).sort_index()


def oof_and_full(model: GaussDNA, hy: pd.Series, apply_h, lam: float = LAM,
                 folds: pd.Series | None = None) -> tuple[pd.Series, pd.Series]:
    """hy: training value per hybrid. Returns (oof per training hybrid, full-fit per apply hybrid).

    OOF rule: a training hybrid's value comes from a fit that excluded its inner fold."""
    hy = hy.dropna()
    folds = folds if folds is not None else inner_folds(hy.index)
    fold_of = folds.reindex(hy.index).to_numpy()
    oof = pd.Series(np.nan, index=hy.index)
    for f in range(N_INNER):
        te = fold_of == f
        if te.any() and (~te).sum() >= 2:
            oof[te] = model.fit_predict(hy.index[~te], hy.to_numpy()[~te], hy.index[te], lam)
    apply_u = pd.Index(pd.unique(pd.Index(apply_h)))
    full = pd.Series(model.fit_predict(hy.index, hy.to_numpy(), apply_u, lam), index=apply_u)
    return oof, full
