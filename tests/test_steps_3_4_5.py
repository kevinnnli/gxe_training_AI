"""Acceptance checks for steps 3-5 (target, test bench, feature builders).

Run on FAKE data (tests/synthetic.py, 2016-2025, 60 hybrids) pushed through steps 0-2, so they work
on any computer. The fake DNA is random (it carries no yield signal), which makes the leakage check
sharp: a feature that leaks would correlate with yield on its own training rows; an honest
out-of-fold feature cannot. The bench reproduction check (marked `real`) needs the real
processed files in data/processed/.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.novelty import CATEGORIES, SHARE_2026
from common.paths import PROCESSED_DIR, YIELD_CLEAN
from synthetic import make_raw
from test_data import run_all

import build as B          # 05_features
import dna_feats
import fcommon as C
import flowering
import folds as F          # 04_bench
import reference_models as RM
import run as R
import score as S
import targets as T        # 03_target
import twins

YEARS = tuple(range(2016, 2026))


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    base = tmp_path_factory.mktemp("syn345")
    info = make_raw(base / "raw", years=YEARS, n_hybrids=60)
    run_all(base / "raw", base / "out", base / "report.md")
    yc = pd.read_parquet(base / "out" / YIELD_CLEAN)
    return {"base": base, "out": base / "out", "yc": yc, **info}


@pytest.fixture(scope="module")
def features(syn):
    """Build every fold + F2026 once; return the paths and both reports."""
    res = syn["base"] / "res"
    assert B.main(["--proc-dir", str(syn["out"]), "--results-dir", str(res)]) == 0
    return {"res": res, "feat": syn["out"] / "features",
            "report": pd.read_csv(res / "05_feature_report.csv"),
            "oof": pd.read_csv(res / "05_oof_check.csv")}


# ---------------------------------------------------------------- step 3: target
def _toy():
    rng = np.random.default_rng(1)
    rows = []
    for env, n, const in (("A_2020", 12, False), ("B_2020", 5, False), ("C_2020", 12, True)):
        for i in range(n):
            y = 10.0 if const else rng.normal(10, 2)
            rows.append({"Env": env, "Hybrid_canon": f"H{i:02d}", "Yield_Mg_ha": y, "Yield_adj": y + 0.1})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("kind", T.KINDS)
def test_make_target_small_or_flat_env(kind):
    df = _toy()
    t = T.make_target(df, kind)
    assert list(t.columns) == ["Env", "Hybrid_canon", "target", "weight", "keep"]
    bad = df["Env"].isin(["B_2020", "C_2020"])          # < 10 hybrids / SD 0
    assert not t.loc[bad, "keep"].any() and t.loc[bad, "target"].isna().all()
    assert t.loc[~bad, "keep"].all() and t.loc[~bad, "target"].notna().all()
    assert abs(t.loc[~bad, "target"].mean()) < 1e-9     # mean ~ 0 inside the Env (z, rankit, z_adj)


def test_make_target_rankit_and_weights():
    df = _toy()
    t = T.make_target(df, "rankit")
    assert t.loc[t["keep"], "target"].groupby(t["Env"]).mean().abs().max() < 1e-9
    info = pd.DataFrame({"Env": ["A_2020"], "env_rep_r": [0.5]})
    w = T.make_target(df, "z", "rep_r", info)
    assert (w.loc[w["keep"], "weight"] > 0).all() and (w.loc[~w["keep"], "weight"] == 0).all()


# ---------------------------------------------------------------- step 4: folds
def test_folds_hide_what_they_say(syn, tmp_path, capsys):
    yc = syn["yc"]
    fl = F.make_folds(yc, "main", None, folder=tmp_path) + F.make_folds(yc, "newloc", None, folder=tmp_path)
    assert {f.name for f in fl} >= {"N2018", "N2020", "N2022", "N2024", "M2019", "M2021", "M2023", "M2025"}
    for f in fl:
        train, test = f.split(yc)
        assert len(test) and (train["Year"].astype(int) < f.test_year).all()
        assert not set(f.hidden_hybrids) & set(train["Hybrid_canon"])
        assert not set(f.hidden_parents) & (set(train["Parent1"]) | set(train["Parent2"]))
        assert not set(f.hidden_locations) & set(train["Location"])
        if f.kind == "masked":
            # achieved mix within +-5 points of 2026, or the shortfall is written down
            off = max(abs(f.mix.get(c, 0) - SHARE_2026[c]) for c in CATEGORIES)
            assert off <= F.TOL + 1e-9 or f.note
    assert (tmp_path / "M2021.json").exists()
    F.print_mix(fl)
    assert "M2021" in capsys.readouterr().out
    again = F.Fold.load(tmp_path / "M2021.json")
    assert again.hidden_hybrids == next(f for f in fl if f.name == "M2021").hidden_hybrids


# ---------------------------------------------------------------- step 4: bench + scorer
@pytest.fixture(scope="module")
def bench(syn, tmp_path_factory):
    d = tmp_path_factory.mktemp("bench")
    ctx = R.load_ctx(syn["out"])
    seen_cols = []

    def spy(train_df, test_df, c):
        seen_cols.append(set(test_df.columns))
        return RM.gauss_dna(train_df, test_df, c)

    kw = dict(ctx=ctx, yc=syn["yc"], oof_dir=d / "oof", log_path=d / "bench_log.csv", fold_dir=d / "folds",
              verbose=False)
    res = R.run_bench(spy, "gauss_dna", {"target": "z", "weighting": "none", "lam": 0.3}, **kw)
    return {"dir": d, "res": res, "cols": seen_cols, "kw": kw}


def test_bench_hides_yield_from_model(bench):
    assert bench["cols"]
    for cols in bench["cols"]:
        assert not {"Yield_Mg_ha", "Yield_adj", "Silk_DAP_days", "Plant_Height_cm"} & cols


def test_bench_outputs_and_log(bench):
    res, d = bench["res"], bench["dir"]
    assert np.isfinite(res["BENCH"]) and set(res["category_r"]) == set(CATEGORIES)
    assert (d / "oof" / "gauss_dna.parquet").exists()
    log = pd.read_csv(d / "bench_log.csv")
    assert list(log.columns) == R.LOG_COLUMNS and len(log) == 1
    assert abs(log.loc[0, "BENCH"] - res["BENCH"]) < 1e-4      # log keeps 4 decimals


def test_compare_self_plus_noise_is_a_coin_flip(bench):
    oof = pd.read_parquet(bench["dir"] / "oof" / "gauss_dna.parquet")
    noisy = oof.assign(pred=oof["pred"] + np.random.default_rng(0).normal(0, 1e-6, len(oof)))
    c = S.compare(noisy, oof)
    assert 0.4 <= c["p_better"] <= 0.6 and not c["kept"]
    better = oof.assign(pred=oof["truth"] + np.random.default_rng(1).normal(0, 0.5, len(oof)))
    c = S.compare(better, oof)
    assert c["gain"] > 0 and c["kept"]


def test_bench_is_deterministic(bench):
    again = R.run_bench(RM.gauss_dna, "gauss_dna_again", {"target": "z", "weighting": "none", "lam": 0.3},
                        **{**bench["kw"], "log": False})
    a = pd.read_parquet(bench["dir"] / "oof" / "gauss_dna.parquet")
    b = pd.read_parquet(bench["dir"] / "oof" / "gauss_dna_again.parquet")
    pd.testing.assert_frame_equal(a, b)
    assert again["BENCH"] == bench["res"]["BENCH"]


real_proc = pytest.mark.skipif(not (PROCESSED_DIR / YIELD_CLEAN).exists(),
                               reason="real processed data not in data/processed")


@real_proc
def test_real_bench_reproduction(tmp_path):
    """The prototype's Gaussian DNA model scored 0.24-0.25 on the '75% hidden' folds."""
    res = R.run_bench(RM.gauss_dna, "gauss_dna_legacy", {"target": "z", "weighting": "none", "lam": 0.3},
                      folds="legacy", oof_dir=tmp_path, log_path=tmp_path / "log.csv", fold_dir=tmp_path / "f",
                      verbose=False)
    assert 0.235 <= res["BENCH"] <= 0.255


# ---------------------------------------------------------------- step 5: features
def test_oof_check_reported(features):
    """Spec: report r(feature, yield) on train rows and on test rows for every yield-trained feature."""
    oc = features["oof"]
    assert set(oc["feature"]) == set(B.YIELD_TRAINED)
    assert {"fold", "r_train", "r_test", "gap"} <= set(oc.columns)
    assert oc.groupby("feature")["r_train"].count().min() >= 4


def _roll_inner_fold(df, col, hybrids):
    """Shuffle `col` among the given hybrids' rows inside each Env (Env mean and SD unchanged)."""
    d = df.copy()
    m = d["Hybrid_canon"].isin(hybrids) & d[col].notna()
    for _, g in d[m].groupby("Env"):
        d.loc[g.index, col] = np.roll(g[col].to_numpy(), 1)
    return d


def test_train_rows_never_use_their_own_yield(syn):
    """Exact leakage test: change the yields of inner fold 0 only. Every yield-trained feature on
    fold-0 training rows must stay identical (their fits never saw fold 0)."""
    ctx = B.load_ctx(syn["out"])
    fold = next(f for f in F.make_folds(syn["yc"], "main", None, save=False) if f.name == "N2024")
    train, test = fold.split(syn["yc"])
    folds = C.train_folds(C.fold_target(train, ctx))
    f0 = set(folds.index[folds == 0])
    moved = _roll_inner_fold(train, "Yield_Mg_ha", f0)
    assert not np.allclose(moved["Yield_Mg_ha"].fillna(0), train["Yield_Mg_ha"].fillna(0))
    a = dna_feats.build(train, B.make_apply(train, test), ctx)
    b = dna_feats.build(moved, B.make_apply(moved, test), ctx)
    apply_df = B.make_apply(train, test)
    rows = (apply_df["role"] == "train") & apply_df["Hybrid_canon"].isin(f0)
    for c in B.YIELD_TRAINED:
        np.testing.assert_allclose(a.loc[rows, c], b.loc[rows, c], rtol=0, atol=1e-9, err_msg=c)
    te = apply_df["role"] == "test"                   # sanity: the change does reach the test rows
    assert not np.allclose(a.loc[te, "dna_gauss"], b.loc[te, "dna_gauss"])


def test_flowering_train_rows_never_use_their_own_silking(syn):
    ctx = B.load_ctx(syn["out"])
    fold = next(f for f in F.make_folds(syn["yc"], "main", None, save=False) if f.name == "N2024")
    train, test = fold.split(syn["yc"])
    wx = C.weather_by_env(ctx["weather_daily"])
    hy = flowering.gdd_to_silk(train, wx).groupby(train["Hybrid_canon"]).mean().dropna()
    folds = C.train_folds(hy)
    f0 = set(folds.index[folds == 0])
    moved = _roll_inner_fold(train, "Silk_DAP_days", f0)
    apply_df = B.make_apply(train, test)
    a = flowering.build(train, apply_df, ctx)
    b = flowering.build(moved, B.make_apply(moved, test), ctx)
    rows = (apply_df["role"] == "train") & apply_df["Hybrid_canon"].isin(f0)
    np.testing.assert_allclose(a.loc[rows, "pred_gdd_to_silk"], b.loc[rows, "pred_gdd_to_silk"], atol=1e-9)
    te = apply_df["role"] == "test"
    assert not np.allclose(a.loc[te, "pred_gdd_to_silk"], b.loc[te, "pred_gdd_to_silk"])


def test_flowering_checks_reported(features):
    rep = features["report"].set_index("fold")
    for f in ("N2018", "N2020", "N2022", "N2024", "F2026"):
        assert np.isfinite(rep.loc[f, "heldout_r_gdd_to_silk"]) and np.isfinite(rep.loc[f, "env_r_pred_silk_dap"])
    t = B.load_features("N2024", features["feat"])
    assert t["pred_silk_dap"].between(30, 120).mean() > 0.9
    assert abs(t.groupby("Env")["pred_silk_dap_rel"].mean()).max() < 1e-4


def test_f2026_covers_the_template(syn, features):
    f = B.load_features("F2026", features["feat"])
    n24 = B.load_features("N2024", features["feat"])
    tmpl = pd.read_parquet(syn["out"] / "template_keys.parquet")
    test = f[f["role"] == "test"]
    assert len(tmpl) == syn["template_rows"]
    k = tmpl.merge(test[["Env", "Hybrid_canon"]], on=["Env", "Hybrid_canon"], how="left", indicator=True)
    assert (k["_merge"] == "both").all()
    assert list(f.columns) == list(n24.columns)
    all_nan = [c for c in f.columns if f[c].isna().all()]
    assert not all_nan, all_nan
    for fold in features["report"]["fold"]:
        assert list(B.load_features(fold, features["feat"]).columns) == list(f.columns), fold


def test_novelty_and_twins(syn, features):
    f = B.load_features("N2024", features["feat"])
    tr = f["role"] == "train"
    assert (f.loc[tr, "is_seen"] == 0).all()                  # scored against the other inner folds
    assert f["sim_max"].between(0, 1.0001).all()
    tw = pd.read_parquet(features["feat"] / "twins" / "N2024.parquet")
    assert {"test_env", "train_env", "similarity", "rank", "top20"} <= set(tw.columns)
    assert (tw.groupby("test_env")["top20"].sum() <= 20).all()
    train, test = next(x for x in F.make_folds(syn["yc"], "main", None, save=False) if x.name == "N2024").split(syn["yc"])
    w = twins.twin_weight("N2024", test["Env"].iloc[0], train, {"feat_dir": features["feat"]})
    assert w.shape == (len(train),) and (w >= 0).all() and (w <= 1.0001).all() and w.max() > 0
    assert f["env_novelty"].notna().all()


def _hashes(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*.parquet"))}


def test_features_are_deterministic(syn, features):
    first = _hashes(features["feat"])
    assert B.main(["--proc-dir", str(syn["out"]), "--results-dir", str(features["res"])]) == 0   # cached
    meta = json.loads((features["feat"] / "N2024.meta.json").read_text())
    assert meta["signature"]
    assert B.main(["--proc-dir", str(syn["out"]), "--results-dir", str(features["res"]), "--force"]) == 0
    assert _hashes(features["feat"]) == first
