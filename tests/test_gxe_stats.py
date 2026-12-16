"""Step 3 (G x E analysis): each statistic must recover what we planted in simulated data."""
import numpy as np
import pandas as pd
import pytest

import gxe_stats as gx


def simulate(n_h=300, n_e=25, fill=0.7, var_g=0.4, ge_rank1=0.5, noise=0.3, seed=0):
    """y = E + G + (hybrid loading x field factor) + noise, with missing cells."""
    rng = np.random.default_rng(seed)
    G = rng.normal(0, np.sqrt(var_g), n_h)
    E = rng.normal(0, 2, n_e)
    lam, f = rng.normal(0, 1, n_h), rng.normal(0, np.sqrt(ge_rank1), n_e)
    rows = []
    for i in range(n_h):
        for j in range(n_e):
            if rng.random() < fill:
                y = 10 + E[j] + G[i] + lam[i] * f[j] + rng.normal(0, np.sqrt(noise))
                rows.append((f"H{i}", f"E{j}_2020", 2020, y))
    df = pd.DataFrame(rows, columns=["Hybrid_canon", "Env", "Year", "Yield_Mg_ha"])
    g = df.groupby("Env").Yield_Mg_ha
    df["env_sd"] = g.transform("std")
    df["z"] = (df.Yield_Mg_ha - g.transform("mean")) / df.env_sd
    df["n_reps"] = 2
    df["yield_rep_var"] = 2 * noise          # plot variance; cell mean of 2 plots has var = noise
    return df, pd.Series(G, [f"H{i}" for i in range(n_h)])


def test_additive_fit_recovers_genotype_effects():
    df, G = simulate()
    fit = gx.fit_additive(df, "Yield_Mg_ha")
    assert np.corrcoef(fit["G"].reindex(G.index), G)[0, 1] > 0.9
    assert abs(fit["resid"].mean()) < 1e-6


def test_variance_components_add_up_and_rank_correctly():
    df, _ = simulate(var_g=0.6, ge_rank1=0.2, noise=0.2)
    vc = gx.variance_components(df)
    assert vc["var_G"] + vc["var_GE"] + vc["var_noise"] == pytest.approx(1.0, abs=0.1)
    assert vc["share_G"] > vc["share_GE"] > 0


def test_no_ge_means_near_zero_ge_share():
    df, _ = simulate(ge_rank1=0.0)
    assert gx.variance_components(df)["share_GE"] < 0.05


def test_finlay_wilkinson_slope_recovered():
    rng = np.random.default_rng(1)
    E = np.linspace(-3, 3, 20)
    rows = [(h, f"E{j}_2020", 2020, 10 + e * b + rng.normal(0, 0.05))
            for h, b in [("FLAT", 0.5), ("STEEP", 1.5)] + [(f"H{k}", 1.0) for k in range(30)]
            for j, e in enumerate(E)]
    df = pd.DataFrame(rows, columns=["Hybrid_canon", "Env", "Year", "Yield_Mg_ha"])
    fw = gx.finlay_wilkinson(df)
    assert fw.loc["FLAT", "fw_slope"] < 0.7 and fw.loc["STEEP", "fw_slope"] > 1.3


def test_em_svd_fills_missing_cells_of_low_rank_matrix():
    rng = np.random.default_rng(2)
    u, v = rng.normal(size=(60, 1)), rng.normal(size=(1, 15))
    M = u @ v
    M = M - M.mean(1, keepdims=True)
    M = M - M.mean(0, keepdims=True)
    R = M.copy()
    hide = rng.random(M.shape) < 0.2
    R[hide] = np.nan
    L, *_ = gx.em_svd(R, rank=1)
    assert np.corrcoef(L[hide], M[hide])[0, 1] > 0.95


def test_ammi_finds_planted_pattern_but_not_in_noise():
    df, _ = simulate(ge_rank1=1.0, noise=0.2)
    out, env_s, _ = gx.ammi_year(df, ranks=(1,), n_splits=1)
    assert out["holdout_r_1"] > 0.5
    assert out["insample_1"] > out["permuted_1"] + 0.1
    assert len(env_s) == df.Env.nunique()


def test_stability_score_never_rewards_consistently_poor_hybrids():
    df, G = simulate()
    st = gx.hybrid_stability(df)
    worst = G.nsmallest(20).index
    assert st.loc[worst, "rank_lam1"].median() > len(st) / 2
    assert (st["perf_se"] > 0).all()
