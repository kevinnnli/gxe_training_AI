"""Statistical G x E toolkit (no file I/O: every function takes a DataFrame and returns results,
so the same code can run on all data for analysis or inside a validation fold later).

The model behind everything here:

    Y_ij = mu + G_i + E_j + (GE)_ij + e_ij

    i = hybrid, j = Env (field-year)
    G_i    : how good hybrid i is on average
    E_j    : how good field j is (irrelevant to the competition score, which is within-Env)
    (GE)_ij: how much hybrid i does better/worse than expected in field j
    e_ij   : plot-to-plot noise (measured from replicate plots)

Input: one row per (Env, hybrid) from yield_clean.parquet (02_cleaners/clean_yield.py),
plus z and env_sd added by run_gxe_analysis.load_with_target().
Most functions work on the within-Env z-score, because the competition only scores the
ranking inside each Env; on that scale differences in field level and field spread vanish.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HYB, ENV = "Hybrid_canon", "Env"


# --------------------------------------------------------------------------------------------
# 1. Additive fit:  y_ij = mu + G_i + E_j + residual_ij   (residual = GE + noise)
# --------------------------------------------------------------------------------------------
def fit_additive(df: pd.DataFrame, y: str = "z", n_iter: int = 200, tol: float = 1e-9) -> dict:
    """Least-squares fit of hybrid + Env main effects on an unbalanced table.

    Solved by alternating means (each pass is an exact update; converges to least squares).
    Returns mu, G (Series by hybrid), E (Series by Env), and residuals aligned with df."""
    gi, g_names = pd.factorize(df[HYB])
    ei, e_names = pd.factorize(df[ENV])
    yv = df[y].to_numpy(float)
    n_g, n_e = np.bincount(gi), np.bincount(ei)
    G, E = np.zeros(len(g_names)), np.bincount(ei, yv) / n_e
    for _ in range(n_iter):
        G_new = np.bincount(gi, yv - E[ei]) / n_g
        E_new = np.bincount(ei, yv - G_new[gi]) / n_e
        done = max(np.abs(G_new - G).max(), np.abs(E_new - E).max()) < tol
        G, E = G_new, E_new
        if done:
            break
    shift = G.mean()                      # identifiability: hybrid effects average 0
    G, E = G - shift, E + shift
    mu = E.mean()
    E = E - mu
    resid = yv - mu - G[gi] - E[ei]
    return {"mu": mu, "G": pd.Series(G, g_names), "E": pd.Series(E, e_names),
            "resid": pd.Series(resid, df.index), "n_envs": pd.Series(n_g, g_names)}


# --------------------------------------------------------------------------------------------
# 2. Variance components (ANOVA, method of moments) on the z scale
# --------------------------------------------------------------------------------------------
def cell_error_var_z(df: pd.DataFrame) -> pd.Series:
    """Noise variance of each (Env, hybrid) mean, on the z scale.

    Plot noise per Env is pooled from hybrids with >= 2 replicate plots, divided by the
    cell's number of plots, and rescaled by the Env's SD. Envs with no replicates use the
    median of the others."""
    rel = df["yield_rep_var"] / df["env_sd"] ** 2            # per-plot noise, z scale
    env_noise = rel.groupby(df[ENV]).mean()
    env_noise = env_noise.fillna(env_noise.median())
    return df[ENV].map(env_noise) / df["n_reps"]


def variance_components(df: pd.DataFrame) -> dict:
    """Split within-Env variance of z into genotype, G x E and noise.

    sigma2_GE  = residual variance (after G + E) - average noise of a cell mean
    sigma2_G   = variance of estimated G - its estimation error (shrinks with more Envs)
    The three add up to ~1 because z has variance 1 inside every Env.
    'ceiling_G' is the best within-Env r a perfect genotype-only model could reach;
    'ceiling_G_GE' is the ceiling if G x E were predicted perfectly too."""
    fit = fit_additive(df, "z")
    n, n_g, n_e = len(df), len(fit["G"]), len(fit["E"])
    dof = n - n_g - n_e + 1
    res_var = float((fit["resid"] ** 2).sum() / max(dof, 1))
    noise = float(cell_error_var_z(df).mean())
    ge = max(res_var - noise, 0.0)
    g_err = float(((ge + noise) / fit["n_envs"]).mean())
    g = max(float(fit["G"].var()) - g_err, 0.0)
    total = g + ge + noise
    return {"cells": n, "hybrids": n_g, "envs": n_e, "fill": n / (n_g * n_e),
            "var_G": g, "var_GE": ge, "var_noise": noise,
            "share_G": g / total, "share_GE": ge / total, "share_noise": noise / total,
            "GE_to_G_ratio": ge / g if g > 0 else np.nan,
            "ceiling_G": np.sqrt(g / total), "ceiling_G_GE": np.sqrt((g + ge) / total)}


# --------------------------------------------------------------------------------------------
# 3. Genotype performance and stability (one row per hybrid)
# --------------------------------------------------------------------------------------------
def finlay_wilkinson(df: pd.DataFrame, min_envs: int = 6) -> pd.DataFrame:
    """Regress each hybrid's raw yield on the field quality index E_j.

    slope b = 1: average response; b > 1: gains most on good fields; b < 1: holds up on poor
    fields. dev_var = scatter around the line (lower = more predictable).
    Raw yield is used here on purpose: this measures response to field quality."""
    fit = fit_additive(df, "Yield_Mg_ha")
    d = pd.DataFrame({HYB: df[HYB], "x": df[ENV].map(fit["E"]).to_numpy(),
                      "y": df["Yield_Mg_ha"].to_numpy() - fit["mu"]})
    g = d.groupby(HYB)
    n, mx, my = g.size(), g.x.mean(), g.y.mean()
    d["dx"], d["dy"] = d.x - d[HYB].map(mx), d.y - d[HYB].map(my)
    sxx = (d.dx ** 2).groupby(d[HYB]).sum()
    sxy = (d.dx * d.dy).groupby(d[HYB]).sum()
    b = sxy / sxx.where(sxx > 1e-9)
    d["fit_res"] = d.dy - d[HYB].map(b) * d.dx
    dev = (d.fit_res ** 2).groupby(d[HYB]).sum() / (n - 2).where(n > 2)
    out = pd.DataFrame({"fw_slope": b, "fw_dev_var": dev})
    return out[n >= min_envs]


def hybrid_stability(df: pd.DataFrame, lambdas: tuple[float, ...] = (0.0, 0.5, 1.0),
                     prior_envs_for_sd: float = 5.0) -> pd.DataFrame:
    """Per-hybrid performance, stability, uncertainty and stability-adjusted scores (z scale).

    mean_perf  : shrunk genotype effect (BLUP-style): G_hat * n / (n + k), k = noise ratio.
                 Hybrids seen in few fields are pulled toward average, so 2 lucky fields
                 can't put a hybrid on top.
    perf_se    : uncertainty of mean_perf.
    ge_sd      : spread of the hybrid's G x E deviations across fields (lower = more
                 stable), shrunk toward the typical hybrid when n is small.
    ecovalence : Wricke's W = sum of squared G x E deviations.
    score_lamX : S = mean_perf - X * ge_sd. X = 0 is pure performance. A consistently
                 poor hybrid still scores low: stability only breaks near-ties in performance.
    """
    vc = variance_components(df)
    fit = fit_additive(df, "z")
    n = fit["n_envs"]
    k = (vc["var_GE"] + vc["var_noise"]) / max(vc["var_G"], 1e-9)
    shrink = n / (n + k)
    r = fit["resid"]
    r2 = (r ** 2).groupby(df[HYB]).agg(["sum", "mean"])
    pop = float(np.sqrt(r2["mean"].median()))
    ge_sd = np.sqrt((n * r2["mean"] + prior_envs_for_sd * pop ** 2) / (n + prior_envs_for_sd))
    out = pd.DataFrame({
        "n_envs": n,
        "n_years": df.groupby(HYB)["Year"].nunique(),
        "raw_mean_z": df.groupby(HYB)["z"].mean(),
        "mean_perf": fit["G"] * shrink,
        "perf_se": np.sqrt(vc["var_G"] * k / (n + k)),
        "ge_sd": ge_sd,
        "ecovalence": r2["sum"],
    })
    out = out.join(finlay_wilkinson(df))
    for lam in lambdas:
        out[f"score_lam{lam:g}"] = out["mean_perf"] - lam * out["ge_sd"]
        out[f"rank_lam{lam:g}"] = out[f"score_lam{lam:g}"].rank(ascending=False, method="min").astype(int)
    out["profile"] = profile_labels(out)
    return out.sort_values("rank_lam0")


def profile_labels(st: pd.DataFrame) -> pd.Series:
    """Plain-English one-liner per hybrid, used to explain its ranking."""
    hi = st["mean_perf"] >= st["mean_perf"].median()
    stable = st["ge_sd"] <= st["ge_sd"].median()
    label = np.where(hi, "above-average yield", "below-average yield") + ", " + \
        np.where(stable, "stable across fields", "variable across fields")
    slope = st.get("fw_slope", pd.Series(np.nan, st.index))
    resp = np.select([slope > 1.15, slope < 0.85], ["; gains most on good fields",
                                                    "; holds up on poor fields"], "")
    return pd.Series(label, st.index) + resp


# --------------------------------------------------------------------------------------------
# 4. Environment effects
# --------------------------------------------------------------------------------------------
def env_effects(df: pd.DataFrame, min_other_envs: int = 3) -> pd.DataFrame:
    """Per Env: field quality (E_j, Mg/ha), discrimination (yield SD) and representativeness.

    representativeness = correlation, inside the Env, between hybrids' z and their average z
    in all OTHER Envs. High: the field ranks hybrids like everywhere else. Low: strong G x E or
    noisy field. These are the fields a genotype-only model will predict worst."""
    fit = fit_additive(df, "Yield_Mg_ha")
    g = df.groupby(HYB)["z"]
    tot, cnt = df[HYB].map(g.sum()), df[HYB].map(g.count())
    loo = ((tot - df["z"]) / (cnt - 1)).where(cnt - 1 >= min_other_envs)
    tmp = pd.DataFrame({ENV: df[ENV], "z": df["z"], "loo": loo}).dropna()
    rep = tmp.groupby(ENV).apply(lambda t: t["z"].corr(t["loo"]) if len(t) >= 10 else np.nan,
                                 include_groups=False)
    out = pd.DataFrame({"field_effect": fit["E"], "yield_sd": df.groupby(ENV)["Yield_Mg_ha"].std(),
                        "n_hybrids": df.groupby(ENV).size(), "representativeness": rep})
    return out


# --------------------------------------------------------------------------------------------
# 5. AMMI with missing cells (EM-SVD) and a held-out check that G x E has real structure
# --------------------------------------------------------------------------------------------
def em_svd(R: np.ndarray, rank: int, n_iter: int = 300, tol: float = 1e-7) -> tuple[np.ndarray, ...]:
    """Low-rank fit of a hybrids x Envs matrix with NaN cells (EM-AMMI, Gauch & Zobel).

    Missing cells start at 0 and are replaced by the rank-k fit until it stops changing; rows
    and columns are re-centred each pass, as in AMMI. Returns (fitted, U, s, Vt)."""
    miss = np.isnan(R)
    X = np.where(miss, 0.0, R)
    L = np.zeros_like(X)
    for _ in range(n_iter):
        X = X - X.mean(1, keepdims=True)
        X = X - X.mean(0, keepdims=True)
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        L_new = (U[:, :rank] * s[:rank]) @ Vt[:rank]
        X = np.where(miss, L_new, R)
        if np.abs(L_new - L).max() < tol:
            L = L_new
            break
        L = L_new
    return L, U[:, :rank], s[:rank], Vt[:rank]


def year_matrix(df: pd.DataFrame, min_env_share: float = 0.5, min_hybrids: int = 20) -> pd.DataFrame:
    """Rows of one year usable for AMMI: hybrids in >= min_env_share of the Envs, and Envs with
    >= min_hybrids of those hybrids."""
    n_env = df[ENV].nunique()
    per_h = df.groupby(HYB)[ENV].nunique()
    d = df[df[HYB].isin(per_h[per_h >= min_env_share * n_env].index)]
    per_e = d.groupby(ENV).size()
    return d[d[ENV].isin(per_e[per_e >= min_hybrids].index)]


def ammi_year(df: pd.DataFrame, ranks: tuple[int, ...] = (1, 2, 3), n_splits: int = 3,
              holdout: float = 0.1, seed: int = 42) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """AMMI for one year on z.

    Reports, for each rank k:
      insample_k  : share of observed G x E sum of squares the rank-k pattern explains
      permuted_k  : the same on residuals shuffled within each Env (pure-noise baseline)
      holdout_r_k : correlation between predicted and actual G x E on cells hidden from the
                    fit (main effects are refitted without them too). > 0 means G x E follows
                    a learnable pattern; ~0 means it looks like noise.
    Also returns Env and hybrid scores on the first two axes (for biplots)."""
    d = year_matrix(df)
    rng = np.random.default_rng(seed)
    out: dict = {"hybrids": d[HYB].nunique(), "envs": d[ENV].nunique(),
                 "fill": len(d) / (d[HYB].nunique() * d[ENV].nunique())}

    def matrix(frame: pd.DataFrame, values: pd.Series) -> pd.DataFrame:
        return pd.Series(values.to_numpy(), pd.MultiIndex.from_frame(frame[[HYB, ENV]])).unstack()

    fit = fit_additive(d, "z")
    R = matrix(d, fit["resid"])
    obs = ~np.isnan(R.values)
    ss = np.nansum(R.values ** 2)
    shuffled = d.assign(r=fit["resid"]).groupby(ENV)["r"].transform(
        lambda s: s.sample(frac=1, random_state=seed).to_numpy())
    Rp = matrix(d, shuffled)
    for k in ranks:
        L, *_ = em_svd(R.values, k)
        out[f"insample_{k}"] = 1 - np.sum((R.values - L)[obs] ** 2) / ss
        Lp, *_ = em_svd(Rp.values, k)
        out[f"permuted_{k}"] = 1 - np.nansum((Rp.values - Lp)[obs] ** 2) / np.nansum(Rp.values ** 2)

    cors = {k: [] for k in ranks}
    for _ in range(n_splits):
        hide = rng.random(len(d)) < holdout
        tr = d[~hide]
        f_tr = fit_additive(tr, "z")
        te = d[hide]
        te = te[te[HYB].isin(f_tr["G"].index) & te[ENV].isin(f_tr["E"].index)]
        actual = te["z"] - f_tr["mu"] - te[HYB].map(f_tr["G"]) - te[ENV].map(f_tr["E"])
        Rt = matrix(tr, f_tr["resid"])
        for k in ranks:
            L, *_ = em_svd(Rt.values, k)
            Ldf = pd.DataFrame(L, Rt.index, Rt.columns)
            pred = Ldf.stack().reindex(pd.MultiIndex.from_frame(te[[HYB, ENV]])).to_numpy()
            cors[k].append(np.corrcoef(pred, actual.to_numpy())[0, 1])
    for k in ranks:
        out[f"holdout_r_{k}"] = float(np.mean(cors[k]))

    L, U, s, Vt = em_svd(R.values, 2)
    env_scores = pd.DataFrame((Vt.T * np.sqrt(s)), R.columns, ["IPCA1", "IPCA2"])
    hyb_scores = pd.DataFrame(U * np.sqrt(s), R.index, ["IPCA1", "IPCA2"])
    hyb_scores["G"] = fit["G"].reindex(R.index)
    return out, env_scores, hyb_scores
