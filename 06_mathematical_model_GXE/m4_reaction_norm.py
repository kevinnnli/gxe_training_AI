"""STEP 6 / M4 - low-rank reaction-norm model (optional; needs the farm features).

    python 06_mathematical_model_GXE/m4_reaction_norm.py

A classic G×E linear model in compressed form:
    Phi_G(h) = top 100 eigenvectors x sqrt(eigenvalues) of the Gaussian DNA kernel over ALL hybrids
               (DNA only, so this is allowed; computed once and cached)
    Phi_E(e) = top 10 principal components of the standardised 5b farm features, fitted on the
               fold's training fields only
    row design = [1, Phi_G(h), Phi_G(h) (x) Phi_E(e)]  -> 1 + 100 + 1,000 columns, float32
Weighted ridge regression on the step-3 target; alpha from {1, 10, 100, 1000} chosen on the
inner-valid year (mean within-field r), then refitted on all training years. The design is built
in chunks and only X'WX (1,101 x 1,101) is kept, so memory stays small. The full (field x hybrid)
kernel is never built. Deterministic.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcommon as MC  # noqa: E402
import registry  # noqa: E402
from common.kernels import get_kernel  # noqa: E402
from common.paths import OUTPUTS_DIR  # noqa: E402
from mcommon import R  # noqa: E402

NAME = "m4_reaction_norm"
VERSION = "m4-1"
N_G, N_E = 100, 10
ALPHAS = (1.0, 10.0, 100.0, 1000.0)
CHUNK = 20_000
CACHE_DIR = OUTPUTS_DIR / "bench" / "m4_phi_g"
MIN_TRAIN_ROWS = 200
_PHI: dict = {}
INFO: dict = {}


def phi_g(dna_std: pd.DataFrame, n: int = N_G, cache_dir: Path | None = CACHE_DIR) -> pd.DataFrame:
    """Kernel PCA features of every hybrid: top-n eigenvectors x sqrt(eigenvalues)."""
    key = hashlib.sha256(("|".join(map(str, dna_std.index)) + str(dna_std.shape)).encode()).hexdigest()[:12]
    if key in _PHI:
        return _PHI[key]
    path = Path(cache_dir) / f"phi_g_{key}_{n}.parquet" if cache_dir else None
    if path is not None and path.exists():
        out = pd.read_parquet(path)
    else:
        K = get_kernel(dna_std)
        D = K.D
        iu = np.triu_indices(len(D), 1)
        d = D[iu]
        med = float(np.median(d[d > 0])) if (d > 0).any() else 1.0
        del d, iu
        G = np.exp(-D.astype(np.float64) / med)
        n = min(n, len(G))
        vals, vecs = eigh(G, subset_by_index=[len(G) - n, len(G) - 1])
        del G
        vals, vecs = vals[::-1], vecs[:, ::-1]
        sign = np.sign(vecs[np.abs(vecs).argmax(axis=0), np.arange(n)])
        out = pd.DataFrame((vecs * np.sqrt(np.maximum(vals, 0)) * sign).astype(np.float32),
                           index=K.hybrids, columns=[f"phi_g{i + 1}" for i in range(n)])
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            out.to_parquet(path)
    _PHI.clear()
    _PHI[key] = out
    return out


class PhiE:
    """PCA of the 5b farm features over the fold's TRAINING fields (median-filled, standardised)."""

    def __init__(self, env_feats: pd.DataFrame, train_envs, n: int = N_E):
        tr = env_feats.loc[sorted(set(train_envs) & set(env_feats.index))]
        self.med = tr.median().fillna(0.0)
        z = tr.fillna(self.med)
        self.mu, self.sd = z.mean(), z.std().replace(0, 1).fillna(1.0)
        Z = ((z - self.mu) / self.sd).fillna(0.0).to_numpy(np.float64)
        n = min(n, *Z.shape) if Z.size else 0
        if n:
            _, s, Vt = np.linalg.svd(Z, full_matrices=False)
            sign = np.sign(Vt[np.arange(n), np.abs(Vt[:n]).argmax(axis=1)])
            self.V = (Vt[:n] * sign[:, None]).T
        else:
            self.V = np.zeros((Z.shape[1] if Z.ndim == 2 else 0, 0))

    def transform(self, env_feats: pd.DataFrame) -> pd.DataFrame:
        Z = ((env_feats.fillna(self.med) - self.mu) / self.sd).fillna(0.0).to_numpy(np.float64)
        return pd.DataFrame(Z @ self.V, index=env_feats.index).astype(np.float32)


def design(G: np.ndarray, E: np.ndarray) -> np.ndarray:
    """[1, G, G (x) E] for a chunk of rows (float32)."""
    n = len(G)
    parts = [np.ones((n, 1), np.float32), G]
    if E.shape[1]:
        parts.append((G[:, :, None] * E[:, None, :]).reshape(n, -1))
    return np.concatenate(parts, axis=1).astype(np.float32)


def gram(G, E, y, w, rows) -> tuple[np.ndarray, np.ndarray]:
    """X'WX and X'Wy over the given rows, built chunk by chunk."""
    p = 1 + G.shape[1] * (1 + E.shape[1])
    A, b = np.zeros((p, p)), np.zeros(p)
    for i in range(0, len(rows), CHUNK):
        r = rows[i:i + CHUNK]
        X = design(G[r], E[r]).astype(np.float64)
        Xw = X * w[r, None]
        A += X.T @ Xw
        b += Xw.T @ y[r]
    return A, b


def ridge(A, b, alpha) -> np.ndarray:
    pen = np.full(len(b), alpha)
    pen[0] = 0.0                                   # intercept not shrunk
    return solve(A + np.diag(pen) + 1e-9 * np.eye(len(b)), b, assume_a="sym")


def predict(G, E, coef) -> np.ndarray:
    out = np.empty(len(G))
    for i in range(0, len(G), CHUNK):
        out[i:i + CHUNK] = design(G[i:i + CHUNK], E[i:i + CHUNK]).astype(np.float64) @ coef
    return out


def fit(train_df: pd.DataFrame, test_df: pd.DataFrame, ctx: dict) -> tuple[np.ndarray, dict]:
    tr, te, groups_of = MC.fold_features(train_df, test_df, ctx)
    farm = [c for c, b in groups_of.items() if b == "farm" and pd.api.types.is_numeric_dtype(tr[c])]
    tgt = MC.target(train_df, ctx)
    keep = tgt["keep"].to_numpy()
    if keep.sum() < MIN_TRAIN_ROWS:
        fb = te["dna_gauss"] if "dna_gauss" in te.columns else pd.Series(0.0, index=te.index)
        return fb.fillna(0.0).to_numpy(float), {"fallback": True}
    P = phi_g(ctx["dna_std"], cache_dir=ctx.get("m4_cache_dir", CACHE_DIR))
    Gtr = P.reindex(train_df["Hybrid_canon"].to_numpy()[keep]).fillna(0.0).to_numpy(np.float32)
    Gte = P.reindex(test_df["Hybrid_canon"].to_numpy()).fillna(0.0).to_numpy(np.float32)
    if farm:
        env_feats = pd.concat([tr, te]).groupby("Env")[farm].first()
        pe = PhiE(env_feats, train_df["Env"].unique())
        Ephi = pe.transform(env_feats)
        Etr = Ephi.reindex(train_df["Env"].to_numpy()[keep]).to_numpy(np.float32)
        Ete = Ephi.reindex(test_df["Env"].to_numpy()).to_numpy(np.float32)
    else:
        Etr = np.zeros((int(keep.sum()), 0), np.float32)
        Ete = np.zeros((len(test_df), 0), np.float32)
    y = tgt["target"].to_numpy(float)[keep]
    w = tgt["weight"].to_numpy(float)[keep]
    env = train_df["Env"].to_numpy()[keep]
    year = train_df["Year"].astype(int).to_numpy()[keep]
    vy = MC.inner_valid_year(year)
    alpha, scores = ALPHAS[2], {}
    if vy is not None:
        va = year == vy
        rtr, rva = np.flatnonzero(~va), np.flatnonzero(va)
        A, b = gram(Gtr, Etr, y, w, rtr)
        groups = MC.env_r_groups(env[va])
        for a in ALPHAS:
            scores[a] = MC.mean_env_r(y[va], predict(Gtr[rva], Etr[rva], ridge(A, b, a)), groups)
        alpha = max(scores, key=scores.get)
    A, b = gram(Gtr, Etr, y, w, np.arange(len(y)))
    coef = ridge(A, b, alpha)
    info = {"alpha": alpha, "inner_r": scores, "valid_year": vy, "n_cols": len(coef), "farm_cols": len(farm)}
    return predict(Gte, Ete, coef), info


def fit_predict(train_df: pd.DataFrame, test_df: pd.DataFrame, ctx: dict) -> np.ndarray:
    pred, info = fit(train_df, test_df, ctx)
    INFO[ctx["fold"]] = info
    return pred


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="run even without farm features (G-only ridge)")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args(argv)
    ctx = R.load_ctx()
    t = MC.feature_table("N2024", MC.feat_dir(ctx))
    if "farm" not in set(MC.B.feature_groups(t.columns).values()) and not a.force:
        print("M4 skipped: it needs the 5b farm features (farm files not cleaned yet). --force runs the G-only part.")
        return 0
    yc = pd.read_parquet(Path(ctx["proc_dir"]) / R.YIELD_CLEAN)
    reg = registry.load()
    best = reg.get("m2", reg.get("m1", {})).get("run")
    INFO.clear()
    res = R.run_bench(fit_predict, NAME, {"version": VERSION}, compare_to=best, notes="M4", ctx=ctx, yc=yc,
                      log=not a.no_log)
    print("alpha per fold:", {f: v.get("alpha") for f, v in INFO.items()})
    registry.record("m4", NAME, "m4_reaction_norm", {"version": VERSION}, res["BENCH"])
    MC.predict_2026(fit_predict, NAME, {"version": VERSION}, ctx, yc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
