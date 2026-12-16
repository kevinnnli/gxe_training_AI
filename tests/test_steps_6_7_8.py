"""Acceptance checks for steps 6-8 (models, shrinkage, ensemble, submission file).

Everything runs on FAKE data (tests/synthetic.py, 2016-2025, 60 hybrids) pushed through steps 0-5,
with every output in temporary folders. Models run in small settings (fewer seeds / epochs) so the
suite stays quick; the real-data check (marked `real`) needs data/processed/.
"""
from __future__ import annotations

import hashlib
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import blend as BL                   # 08_ensemble
import build as B                    # 05_features
import check_submission as CS
import final as FN
import m1_gauss as M1                # 06_mathematical_model_GXE
import m2_lgbm as M2
import m3_ranker as M3
import m4_reaction_norm as M4
import mcommon as MC
import registry
import shrink as SH                  # 07_shrinkage
from common.paths import PROCESSED_DIR, YIELD_CLEAN
from mcommon import R
from synthetic import make_raw
from test_data import run_all

YEARS = tuple(range(2016, 2026))
# Test-sized settings (the real runs keep the spec's 3000 trees / patience 200 / 60 epochs).
M2.MAX_ROUNDS, M2.PATIENCE = 300, 30
SMALL = {"m2": {"seeds": [42, 43], "tune": False}, "m3": {"seeds": [42], "max_epochs": 6}}


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    base = tmp_path_factory.mktemp("syn678")
    info = make_raw(base / "raw", years=YEARS, n_hybrids=60)
    run_all(base / "raw", base / "out", base / "report.md")
    assert B.main(["--proc-dir", str(base / "out"), "--results-dir", str(base / "res")]) == 0
    ctx = {**R.load_ctx(base / "out"), "m2_tune_dir": base / "tune", "m4_cache_dir": base / "phi"}
    yc = pd.read_parquet(base / "out" / YIELD_CLEAN)
    kw = {"oof_dir": base / "oof", "log_path": base / "log.csv", "fold_dir": base / "out" / "folds",
          "verbose": False}
    return {"base": base, "ctx": ctx, "yc": yc, "kw": kw, "reg": base / "models.json", **info}


def _spy(fn, seen):
    def wrapped(train_df, test_df, ctx):
        seen.append(set(test_df.columns))
        return fn(train_df, test_df, ctx)
    return wrapped


@pytest.fixture(scope="module")
def models(syn):
    """Bench every model once (small settings), register it, write its 2026 predictions."""
    out = {}
    specs = [("m1", "m1_gauss", M1.fit_predict, {"lam": 0.3}),
             ("m2", "m2_lgbm", M2.fit_predict, {"groups": list(M2.GROUPS), **SMALL["m2"]}),
             ("m3", "m3_ranker", M3.fit_predict, {**M3.BASE, **SMALL["m3"]}),
             ("m4", "m4_reaction_norm", M4.fit_predict, {})]
    for slot, module, fn, params in specs:
        seen: list = []
        res = R.run_bench(_spy(fn, seen), f"{slot}_run", params, ctx=syn["ctx"], yc=syn["yc"], **syn["kw"])
        registry.record(slot, f"{slot}_run", module, params, res["BENCH"], path=syn["reg"])
        pred = MC.predict_2026(fn, f"{slot}_run", params, syn["ctx"], syn["yc"], syn["base"] / "preds")
        out[slot] = {"res": res, "seen": seen, "pred": pred}
    return out


# ---------------------------------------------------------------- step 6: every model
@pytest.mark.parametrize("slot", ["m1", "m2", "m3", "m4"])
def test_model_interface_and_outputs(models, syn, slot):
    m = models[slot]
    assert m["seen"]
    for cols in m["seen"]:                       # never sees a yield or trait of the test rows
        assert not {"Yield_Mg_ha", "Yield_adj", "Silk_DAP_days", "Plant_Height_cm", "Grain_Moisture"} & cols
    oof = pd.read_parquet(syn["kw"]["oof_dir"] / f"{slot}_run.parquet")
    assert oof["pred"].notna().all() and np.isfinite(m["res"]["BENCH"])
    p = m["pred"]                                # predict_2026: every template row, no NaN
    assert len(p) == syn["template_rows"] and p["score"].notna().all()
    assert list(p.columns) == ["row_id", "Env", "Hybrid_canon", "score"]
    assert (syn["base"] / "preds" / f"{slot}_run.parquet").exists()


def test_inner_valid_is_latest_even_year():
    assert MC.inner_valid_year(range(2014, 2024)) == 2022       # N2024 fold
    assert MC.inner_valid_year(range(2014, 2019)) == 2018       # M2019 fold
    assert MC.inner_valid_year([2016]) is None


def test_seed_average_is_mean_of_env_z():
    env = np.array(["a"] * 5 + ["b"] * 5)
    p1, p2 = np.arange(10.0), np.arange(10.0)[::-1] * 3
    avg = MC.seed_average([p1, p2], env)
    assert np.allclose(avg, (MC.env_z(p1, env) + MC.env_z(p2, env)) / 2)


def _n2024(syn):
    fold = next(f for f in R.F.get_folds(syn["yc"], "main", None, folder=syn["kw"]["fold_dir"]) if f.name == "N2024")
    train, test = fold.split(syn["yc"])
    return train, test[[c for c in R.TEST_COLS if c in test.columns]]


def test_m2_early_stopping_uses_env_r(syn, tmp_path):
    train, test = _n2024(syn)
    ctx = {**syn["ctx"], "fold": "N2024", "m2_tune_dir": tmp_path,
           "params": {"groups": list(M2.GROUPS), "seeds": [42]}}
    pred, info = M2.fit(train, test, ctx)
    assert info["metric"] == "env_r" and info["valid_year"] == 2022
    assert len(info["grid"]) == 12 and all(g["metric"] == "env_r" for g in info["grid"])
    assert info["params"] in [{k: g[k] for k in M2.GRID} for g in info["grid"]]
    again, _ = M2.fit(train, test, {**ctx, "m2_tune_dir": tmp_path / "fresh"})
    assert np.array_equal(pred, again)                     # deterministic, cache or not


def test_m3_learns_and_batches_whole_fields(syn):
    train, test = _n2024(syn)
    ctx = {**syn["ctx"], "fold": "N2024", "params": {**M3.BASE, "seeds": [42], "max_epochs": 12}}
    _, info = M3.fit(train, test, ctx)
    h = info["history"][0]
    assert h["loss"][-1] < h["loss"][0]
    assert max(h["valid_r"][1:]) > h["valid_r"][0]
    for envs, row_env_codes in h["batch_envs"]:
        assert len(envs) <= M3.ENVS_PER_BATCH
        assert len(set(row_env_codes)) == len(envs)        # rows come from exactly the batch's fields
    rows = train.groupby("Env").size()
    env_rows = [np.arange(n) for n in rows]                # sampler keeps up to 256 rows of each field
    envs, rows_idx, local = next(M3.batches(env_rows, np.random.default_rng(0)))
    counts = np.bincount(local)
    assert all(c == min(len(env_rows[e]), M3.MAX_PER_ENV) for c, e in zip(counts, envs))


def test_m4_stays_small(syn):
    train, test = _n2024(syn)
    tracemalloc.start()
    _, info = M4.fit(train, test, {**syn["ctx"], "fold": "N2024", "params": {}})
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 4e9
    n_g = M4.phi_g(syn["ctx"]["dna_std"], cache_dir=syn["ctx"]["m4_cache_dir"]).shape[1]
    assert info["n_cols"] == 1 + n_g * (1 + M4.N_E) and info["alpha"] in M4.ALPHAS


real_proc = pytest.mark.skipif(not (PROCESSED_DIR / YIELD_CLEAN).exists(),
                               reason="real processed data not in data/processed")


@real_proc
def test_real_m1_reproduces_prototype(tmp_path):
    res = R.run_bench(M1.fit_predict, "m1_legacy", {"lam": 0.3}, folds="legacy", oof_dir=tmp_path,
                      log_path=tmp_path / "log.csv", fold_dir=tmp_path / "f", verbose=False)
    assert 0.235 <= res["BENCH"] <= 0.255


# ---------------------------------------------------------------- step 7: shrinkage
def _toy_oof(seed=0, n_env=12, n=60):
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_env):
        truth = rng.normal(size=n)
        sim = rng.uniform(0.4, 0.9, n)
        good = sim > 0.65                               # familiar hybrids: the model is right
        pred = np.where(good, truth + rng.normal(0, 0.5, n), rng.normal(0, 2.0, n))
        for i in range(n):
            rows.append({"fold": f"F{e % 4}", "Env": f"E{e}", "Hybrid_canon": f"H{i}", "novelty": "one",
                         "truth": truth[i], "pred": pred[i], "sim_top5": sim[i], "parents_seen": 1.0,
                         "is_seen": 0.0})
    d = pd.DataFrame(rows)
    return d[["fold", "Env", "Hybrid_canon", "novelty", "truth", "pred"]], d[["sim_top5", "parents_seen", "is_seen"]]


def test_shrinkage_shape_and_no_loss():
    oof, nov = _toy_oof()
    c = SH.fit_shrinkage(oof, nov)
    assert c["b1"] >= 0 and c["b2"] >= 0 and c["b3"] >= 0
    grid = pd.DataFrame({"sim_top5": np.linspace(0, 1, 50), "parents_seen": 1.0, "is_seen": 0.0})
    lm = SH.lam(grid, c)
    assert (np.diff(lm) >= -1e-12).all() and (lm <= 1).all()
    assert c["r_after"] >= c["r_before"]                   # fit then apply never lowers the score
    key = oof["fold"] + "|" + oof["Env"]
    shr = oof.assign(pred=SH.apply_shrinkage(oof["pred"], key, nov, SH.coefs_only(c)))
    assert BL.bench_of(shr) >= BL.bench_of(oof) - 1e-12
    assert c["r_after"] > c["r_before"] + 0.01             # here unfamiliar scores are pure noise


def test_shrinkage_collapses_when_useless():
    oof, nov = _toy_oof()
    rng = np.random.default_rng(3)
    oof = oof.assign(pred=oof["truth"] + rng.normal(0, 0.5, len(oof)))   # equally good everywhere
    c = SH.fit_shrinkage(oof, nov)
    lm = SH.lam(nov, c)
    assert c["r_after"] >= c["r_before"] and lm.min() > 0.5


# ---------------------------------------------------------------- step 8: ensemble
def _two_models(seed=0, noise=(1.0, 1.0)):
    oof, _ = _toy_oof(seed)
    rng = np.random.default_rng(seed + 10)
    a = oof.assign(pred=(oof["truth"] + rng.normal(0, noise[0], len(oof))) * 5 + 3)   # scale must not matter
    b = oof.assign(pred=oof["truth"] + rng.normal(0, noise[1], len(oof)))
    return {"a": a, "b": b}


def test_blend_zscores_each_field_first():
    z = BL.zscore(_two_models()["a"])
    g = z.groupby(["fold", "Env"])["pred"]
    assert g.mean().abs().max() < 1e-9 and (g.std(ddof=0) - 1).abs().max() < 1e-9


def test_equal_blend_beats_single_and_grid_needs_proof():
    m = _two_models()
    eq = BL.blend(m)
    assert BL.bench_of(eq) >= max(BL.bench_of(v) for v in m.values())
    w = BL.choose_weights(m)
    assert w["adopted"] == "equal" and w["weights"] == {"a": 0.5, "b": 0.5}
    lopsided = _two_models(noise=(0.3, 3.0))                # b is mostly noise: the grid must win
    w2 = BL.choose_weights(lopsided)
    assert w2["adopted"] == "grid" and w2["compare_grid_vs_equal"]["p_better"] >= 0.90
    assert w2["weights"]["a"] > w2["weights"]["b"]


def test_diversity_flags_duplicates():
    m = _two_models()
    m["a_copy"] = m["a"].assign(pred=m["a"]["pred"] * 2 + 1)
    assert BL.diversity(m).loc["a", "a_copy"] > 0.999
    bench = {k: BL.bench_of(v) for k, v in m.items()}
    chosen, notes = BL.select_models(m, bench)
    assert not ({"a", "a_copy"} <= set(chosen))


# ---------------------------------------------------------------- submission file
def _submission(syn, models, tag):
    d = syn["base"] / tag
    choice = BL.run(None, log=False, ctx=syn["ctx"], yc=syn["yc"], reg_path=syn["reg"], oof_dir=syn["kw"]["oof_dir"],
                    log_path=d / "log.csv", fold_dir=syn["kw"]["fold_dir"], choice_path=d / "choice.json",
                    verbose=False)
    tmpl = CS.template_strings(syn["base"] / "out", syn["base"] / "raw")
    path = FN.make_submission("sub_test", choice_path=d / "choice.json", ctx=syn["ctx"], yc=syn["yc"],
                              pred_dir=syn["base"] / "preds", out_dir=d, template=tmpl)
    return path, tmpl, choice


def test_final_submission(syn, models):
    path, tmpl, choice = _submission(syn, models, "sub1")
    assert choice["models"] and abs(sum(choice["weights"].values()) - 1) < 1e-9
    sub = pd.read_csv(path, dtype={"Env": str, "Hybrid": str}, keep_default_na=False)
    assert len(sub) == syn["template_rows"] == len(tmpl)
    assert (sub["Env"].to_numpy() == tmpl["Env"].to_numpy()).all()
    assert (sub["Hybrid"].to_numpy() == tmpl["Hybrid"].to_numpy()).all()     # original strings, e.g. lower case
    y = sub["Yield_Mg_ha"].astype(float)
    assert y.notna().all() and y.between(1, 25).all()
    assert (y.groupby(sub["Env"]).std() > 0).all()
    assert CS.check(sub, tmpl) == []
    bad = sub.copy()
    bad.loc[0, "Yield_Mg_ha"] = np.nan
    assert CS.check(bad, tmpl)


def test_pipeline_is_deterministic(syn, models):
    p1, _, _ = _submission(syn, models, "sub_a")
    p2, _, _ = _submission(syn, models, "sub_b")
    assert hashlib.sha256(p1.read_bytes()).hexdigest() == hashlib.sha256(p2.read_bytes()).hexdigest()
    again = R.run_bench(M2.fit_predict, "m2_again", {"groups": list(M2.GROUPS), **SMALL["m2"]}, ctx=syn["ctx"],
                        yc=syn["yc"], **{**syn["kw"], "log": False})
    first = pd.read_parquet(syn["kw"]["oof_dir"] / "m2_run.parquet")
    pd.testing.assert_frame_equal(first, again["oof"].reset_index(drop=True))
