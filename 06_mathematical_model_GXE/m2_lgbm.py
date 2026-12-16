"""STEP 6 / M2 - LightGBM G×E model (the workhorse).

    python 06_mathematical_model_GXE/m2_lgbm.py                 # tuned M2 on all feature groups
    python 06_mathematical_model_GXE/m2_lgbm.py --ablation      # drop each feature group in turn
    python 06_mathematical_model_GXE/m2_lgbm.py --twin          # the three twin-weight versions
    python 06_mathematical_model_GXE/m2_lgbm.py --flw-only      # do the flowering features carry signal?

One training row = one (field, hybrid) of the fold's training years; its features = that row of
the step-5 table (5a DNA, 5b farm, 5c flowering, 5d novelty). Target = the step-3 score. Trees can
combine "this hybrid's DNA" with "this farm's weather": that is how G×E gets in.

Inside each fold (never the test year):
  1. inner-valid = the latest even training year; the rest is inner-train;
  2. small grid (num_leaves 7/15/31 x min_data_in_leaf 50/200 x feature_fraction 0.5/0.8), each with
     early stopping (patience 200) on the inner-valid mean within-field r (custom feval, not RMSE);
  3. the best combination and its number of trees are refitted on all training years, 5 seeds;
     prediction = mean of the seeds' within-field z-scores.
Step 2 is cached per fold and feature set (outputs/bench/m2_tuning/), so reruns are quick.
Sample weight = step-3 Env weight x (optional) twin weight.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcommon as MC  # noqa: E402
import registry  # noqa: E402
from common.paths import OUTPUTS_DIR, RESULTS_DIR  # noqa: E402
from mcommon import R  # noqa: E402

NAME = "m2_lgbm"
VERSION = "m2-1"
GROUPS = ("dna", "farm", "flowering", "novelty")          # spec: 5a-5d (twins go in as weights)
BASE = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "max_depth": 4,
        "min_data_in_leaf": 50, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1,
        "lambda_l2": 5.0, "deterministic": True, "force_row_wise": True, "num_threads": 4, "verbose": -1}
GRID = {"num_leaves": (7, 15, 31), "min_data_in_leaf": (50, 200), "feature_fraction": (0.5, 0.8)}
MAX_ROUNDS = 3000
PATIENCE = 200
NO_VALID_ROUNDS = 500            # if a fold has no earlier even year to stop on
MIN_TRAIN_ROWS = 200
TWIN = {"none": None, "twin": (0.2, 3.0), "twin_0.5_2": (0.5, 2.0)}
TUNE_DIR = OUTPUTS_DIR / "bench" / "m2_tuning"
METRIC = "env_r"
INFO: dict = {}                  # fold -> what the last fit chose (for diagnostics and tests)


def columns(groups_of: dict, groups, only_prefix: str | None = None) -> list[str]:
    cols = [c for c, b in groups_of.items() if b in set(groups)]
    return [c for c in cols if c.startswith(only_prefix)] if only_prefix else cols


def _matrix(d: pd.DataFrame, cols: list[str], cats: dict) -> pd.DataFrame:
    X = d[cols].copy()
    for c, levels in cats.items():
        X[c] = pd.Categorical(X[c].astype(str), categories=levels)
    return X


def env_r_feval(env_ids):
    groups = MC.env_r_groups(env_ids)

    def feval(pred, data):
        return METRIC, MC.mean_env_r(data.get_label(), pred, groups), True
    return feval


def _tune_key(fold: str, cols: list[str], p: dict, n_rows: int) -> str:
    blob = json.dumps({"fold": fold, "cols": cols, "rows": n_rows, "v": VERSION, "grid": GRID, "base": BASE,
                       "target": p.get("target"), "weighting": p.get("weighting"), "twin": p.get("twin", "none"),
                       "tune": p.get("tune", True), **({"fixed": p["fixed"]} if p.get("fixed") else {})},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def tune(X, y, w, env, year, fold, cols, p, cache_dir: Path, fixed: dict | None = None) -> dict:
    """Grid + early stopping on the inner-valid year. Returns the chosen params, rounds, scores.
    fixed: reuse these grid settings (from another run's tuning) and only pick the rounds."""
    key = _tune_key(fold, cols, {**p, "fixed": fixed}, len(y))
    cache = Path(cache_dir) / f"{fold}__{key}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    vy = MC.inner_valid_year(year)
    if vy is None:
        res = {"params": {}, "rounds": NO_VALID_ROUNDS, "inner_r": None, "valid_year": None, "grid": [],
               "metric": None}
    else:
        va = year == vy
        dtr = lgb.Dataset(X[~va], y[~va], weight=w[~va], free_raw_data=False)
        dva = lgb.Dataset(X[va], y[va], weight=w[va], reference=dtr, free_raw_data=False)
        feval = env_r_feval(env[va])
        combos = ([fixed] if fixed is not None else
                  [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())] if p.get("tune", True) else [{}])
        grid = []
        for combo in combos:
            bst = lgb.train({**BASE, **combo, "seed": MC.SEEDS[0], "metric": "None"}, dtr, MAX_ROUNDS,
                            valid_sets=[dva], valid_names=["inner_valid"], feval=feval,
                            callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
            metric, score = next(iter(bst.best_score["inner_valid"].items()))
            grid.append({**combo, "rounds": int(bst.best_iteration), "inner_r": float(score), "metric": metric})
        best = max(grid, key=lambda g: g["inner_r"])
        res = {"params": {k: best[k] for k in GRID if k in best}, "rounds": max(1, best["rounds"]),
               "inner_r": best["inner_r"], "valid_year": int(vy), "grid": grid, "metric": best["metric"]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(res, indent=1) + "\n")
    return res


def fit(train_df: pd.DataFrame, test_df: pd.DataFrame, ctx: dict) -> tuple[np.ndarray, dict]:
    p = ctx.get("params", {})
    fold = ctx["fold"]
    tr, te, groups_of = MC.fold_features(train_df, test_df, ctx)
    cols = columns(groups_of, p.get("groups", GROUPS), p.get("only_prefix"))
    if not cols:
        raise ValueError(f"{fold}: no feature columns for groups {p.get('groups')}")
    tgt = MC.target(train_df, ctx)
    keep = tgt["keep"].to_numpy()
    if keep.sum() < MIN_TRAIN_ROWS:      # too little to grow trees: fall back to the DNA score
        fb = te["dna_gauss"] if "dna_gauss" in te.columns else pd.Series(0.0, index=te.index)
        return fb.fillna(0.0).to_numpy(float), {"fallback": True}
    y = tgt["target"].to_numpy(float)[keep]
    w = tgt["weight"].to_numpy(float)[keep]
    env = train_df["Env"].to_numpy()[keep]
    twin = TWIN[p.get("twin", "none")]
    if twin is not None:
        tw = MC.twin_env_weight(fold, train_df["Env"], test_df["Env"], ctx, twin)
        w = w * pd.Series(env).map(tw).fillna(1.0).to_numpy()
    cats = {c: sorted(tr[c].astype(str).unique()) for c in cols
            if not pd.api.types.is_numeric_dtype(tr[c])}
    X = _matrix(tr, cols, cats)[keep].reset_index(drop=True)
    year = train_df["Year"].astype(int).to_numpy()[keep]
    cache_dir = Path(ctx.get("m2_tune_dir") or TUNE_DIR)
    fixed = None
    if p.get("tune_groups") and set(p["tune_groups"]) != set(p.get("groups", GROUPS)):
        # ablation variant: the grid settings tuned for the full model, only the rounds re-picked
        full_cols = columns(groups_of, p["tune_groups"], p.get("only_prefix"))
        full_cats = {c: sorted(tr[c].astype(str).unique()) for c in full_cols
                     if not pd.api.types.is_numeric_dtype(tr[c])}
        Xf = _matrix(tr, full_cols, full_cats)[keep].reset_index(drop=True)
        fixed = tune(Xf, y, w, env, year, fold, full_cols, {**p, "groups": p["tune_groups"]}, cache_dir)["params"]
    t = tune(X, y, w, env, year, fold, cols, p, cache_dir, fixed)
    params = {**BASE, **t["params"]}
    Xte = _matrix(te, cols, cats)
    preds, boosters = [], []
    for s in p.get("seeds", MC.SEEDS):
        bst = lgb.train({**params, "seed": int(s)}, lgb.Dataset(X, y, weight=w), t["rounds"])
        preds.append(bst.predict(Xte))
        boosters.append(bst)
    imp = pd.Series(boosters[0].feature_importance("gain"), index=boosters[0].feature_name())
    info = {**t, "importance": imp, "n_features": len(cols), "boosters": boosters}
    return MC.seed_average(preds, test_df["Env"].to_numpy()), info


def fit_predict(train_df: pd.DataFrame, test_df: pd.DataFrame, ctx: dict) -> np.ndarray:
    pred, info = fit(train_df, test_df, ctx)
    INFO[ctx["fold"]] = {k: v for k, v in info.items() if k != "boosters"}
    return pred


# ------------------------------------------------------------------------------------------
# runs
# ------------------------------------------------------------------------------------------
def run_name(groups, twin: str = "none", extra: str = "") -> str:
    tag = "all" if set(groups) >= set(GROUPS) else "+".join(groups)
    return f"{NAME}_{tag}" + ("" if twin == "none" else f"_{twin}") + extra


def available_groups(ctx: dict) -> list[str]:
    t = MC.feature_table("N2024", MC.feat_dir(ctx)) if (MC.feat_dir(ctx) / "N2024.parquet").exists() else None
    if t is None:
        raise FileNotFoundError("feature tables not found: run 05_features/build.py first")
    have = set(MC.B.feature_groups(t.columns).values())
    return [g for g in GROUPS if g in have]


def bench(groups, ctx, yc, twin="none", compare_to=None, notes="", log=True, name=None, **kw) -> dict:
    INFO.clear()
    params = {"groups": list(groups), "twin": twin, "version": VERSION, **kw.pop("params", {})}
    res = R.run_bench(fit_predict, name or run_name(groups, twin), params, compare_to=compare_to, notes=notes,
                      ctx=ctx, yc=yc, log=log, **kw)
    res["info"] = dict(INFO)
    return res


def diagnostics(res: dict, out: Path = RESULTS_DIR / "06_m2_importance.csv") -> pd.DataFrame:
    imps = [v["importance"] for v in res["info"].values() if "importance" in v]
    if not imps:
        return pd.DataFrame()
    imp = pd.concat(imps, axis=1).fillna(0)
    imp = (imp / imp.sum()).mean(axis=1).sort_values(ascending=False).rename("gain_share").to_frame()
    imp.index.name = "feature"
    imp.head(30).to_csv(out, float_format="%.5f")
    print("\nTop 30 features (share of gain, mean over folds):")
    print(imp.head(30).round(4).to_string())
    tune_rows = [{"fold": f, **{k: v.get(k) for k in ("valid_year", "inner_r", "rounds")}, **v.get("params", {})}
                 for f, v in res["info"].items()]
    print("\nChosen per fold (inner validation only):")
    print(pd.DataFrame(tune_rows).to_string(index=False))
    return imp


def ablation(ctx, yc, full: dict, groups: list[str], log=True) -> list[str]:
    """Spec: remove each group in turn; a group whose removal doesn't hurt (p_better < 0.90) is dropped."""
    full_name = full["name"]
    rows, dropped = [], []
    variants = [[g for g in groups if g != x] for x in groups if x != "dna"]
    if ["dna"] not in variants and len(groups) > 1:
        variants.append(["dna"])
    for v in variants:
        r = bench(v, ctx, yc, notes=f"M2 ablation: {'+'.join(v)} (grid settings of the full model)", log=log,
                  params={"tune_groups": list(groups)})
        c = R.S.compare(full["oof"], r["oof"])
        removed = sorted(set(groups) - set(v))
        rows.append({"removed": "+".join(removed), "BENCH_without": r["BENCH"], "BENCH_full": full["BENCH"],
                     "gain_of_group": c["gain"], "p_full_better": c["p_better"], "group_kept": bool(c["kept"])})
        if len(removed) == 1 and not c["kept"]:
            dropped.append(removed[0])
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS_DIR / "06_m2_ablation.csv", index=False, float_format="%.4f")
    print("\nM2 feature-group ablation (a group stays only if the full model beats the model without it, "
          "p >= 0.90):")
    print(tab.round(4).to_string(index=False))
    return [g for g in groups if g not in dropped]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--twin", action="store_true")
    ap.add_argument("--flw-only", action="store_true")
    ap.add_argument("--no-tune", action="store_true", help="skip the 12-combination grid (quick check)")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args(argv)
    ctx = R.load_ctx()
    yc = pd.read_parquet(Path(ctx["proc_dir"]) / R.YIELD_CLEAN)
    groups = available_groups(ctx)
    missing = [g for g in GROUPS if g not in groups]
    if missing:
        print(f"Feature groups not built yet (skipped): {', '.join(missing)}")
    best = registry.load().get("m1", {}).get("run")
    extra = {"params": {"tune": False}} if a.no_tune else {}
    full = bench(groups, ctx, yc, compare_to=best, notes="M2 all available groups", log=not a.no_log, **extra)
    diagnostics(full)
    chosen, twin, res = groups, "none", full
    if a.ablation:
        chosen = ablation(ctx, yc, full, groups, log=not a.no_log)
        if chosen != groups:
            res = bench(chosen, ctx, yc, compare_to=best, notes="M2 after ablation", log=not a.no_log,
                        params={"tune_groups": list(groups)})
    if a.twin:
        if not (MC.feat_dir(ctx) / "twins" / "N2024.parquet").exists():
            print("Twin weights: skipped (twins files need the farm files)")
        else:
            for tv in ("twin", "twin_0.5_2"):
                r = bench(chosen, ctx, yc, twin=tv, compare_to=res["name"], notes=f"M2 {tv}", log=not a.no_log)
                if r["compare"].get("kept") and r["BENCH"] > res["BENCH"]:
                    res, twin = r, tv
    if a.flw_only:
        if "flowering" not in groups:
            print("flw_* alone: skipped (flowering features need the farm files)")
        else:
            bench(["flowering"], ctx, yc, notes="M2 diagnostic: flw_* only", log=not a.no_log,
                  name=f"{NAME}_flw_only", params={"only_prefix": "flw_"})
    params = {"groups": list(chosen), "twin": twin, "version": VERSION}
    registry.record("m2", res["name"], "m2_lgbm", params, res["BENCH"],
                    vs_best=best, gain=res["compare"].get("gain"), p_better=res["compare"].get("p_better"))
    MC.predict_2026(fit_predict, res["name"], params, ctx, yc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
