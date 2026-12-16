"""STEP 7 - Safety: shrink the scores of hybrids that look like nothing in training.

    python 07_shrinkage/shrink.py --oof m2_lgbm_all      # fit + bench on one model's (or a blend's) OOF

A confidently wrong prediction hurts within-field Pearson a lot. For very unfamiliar hybrids the
model's score is unreliable, so it is pulled toward the field average (0 on the z scale):

    shrunk(e, h) = lambda(h) * z(e, h)          z = the score z-scored inside its field
    lambda(h)    = sigmoid(b0 + b1*sim_top5 + b2*parents_seen + b3*is_seen - b4*(1 - env_novelty))

b1, b2, b3, b4 >= 0, so lambda rises with familiarity; lambda <= 1 always. The b4 term (unusual
farms) is optional and benched separately. The b's are FITTED, never hand-picked: they maximise
the mean within-field r of the bench OOF predictions (all main folds pooled), with a light
penalty that pulls lambda to 1 when shrinking does not clearly help.

Bench check (honest): the coefficients used on fold f are fitted on the OTHER folds only; the
shrunk OOF must clear the step-4 rule against the unshrunk one, or shrinkage is not used.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "06_mathematical_model_GXE"))
import mcommon as MC  # noqa: E402
from mcommon import R  # noqa: E402

FEATS = ["sim_top5", "parents_seen", "is_seen", "env_novelty"]
COEFS = ["b0", "b1", "b2", "b3", "b4"]
BOUNDS = [(-60.0, 8.0), (0.0, 120.0), (0.0, 40.0), (0.0, 40.0), (0.0, 40.0)]   # sim_top5 spans a narrow range
IDENTITY = {"b0": 8.0, "b1": 0.0, "b2": 0.0, "b3": 0.0, "b4": 0.0}     # lambda = 0.9997 everywhere
REG = 0.005                                                            # penalty per unit of mean(1 - lambda)
GRID = {"b0": (-2.0, 0.0, 2.0), "b1": (0.0, 2.0, 6.0), "b2": (0.0, 1.0, 3.0), "b3": (0.0, 2.0)}


def novelty_for_oof(oof: pd.DataFrame, feat_dir: Path) -> pd.DataFrame:
    """sim_top5, parents_seen, is_seen, env_novelty of each OOF row (its fold's test rows)."""
    parts = []
    for fold in pd.unique(oof["fold"]):
        t = MC.feature_table(fold, feat_dir)
        t = t[t["role"] == "test"]
        cols = ["Env", "Hybrid_canon"] + [c for c in FEATS if c in t.columns]
        parts.append(t[cols].assign(fold=fold))
    nov = pd.concat(parts, ignore_index=True)
    out = oof[["fold", "Env", "Hybrid_canon"]].merge(nov, on=["fold", "Env", "Hybrid_canon"], how="left")
    assert len(out) == len(oof)
    return clean(out)


def clean(nov: pd.DataFrame) -> pd.DataFrame:
    """Missing similarity / parents -> 0 (unfamiliar); missing env_novelty -> 1 (no extra shrink)."""
    out = nov.copy()
    for c in ("sim_top5", "parents_seen", "is_seen"):
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0) if c in out else 0.0
    out["env_novelty"] = (pd.to_numeric(out["env_novelty"], errors="coerce").fillna(1.0).clip(0, 1)
                          if "env_novelty" in out else 1.0)
    return out


def lam(novelty_df: pd.DataFrame, coefs: dict) -> np.ndarray:
    n = clean(novelty_df)
    x = (coefs["b0"] + coefs["b1"] * n["sim_top5"].to_numpy(float) + coefs["b2"] * n["parents_seen"].to_numpy(float)
         + coefs["b3"] * n["is_seen"].to_numpy(float) - coefs.get("b4", 0.0) * (1 - n["env_novelty"].to_numpy(float)))
    return 1.0 / (1.0 + np.exp(-x))


def apply_shrinkage(scores, env_ids, novelty_df, coefs: dict | None) -> np.ndarray:
    """z-score inside each field, then multiply by lambda(h). coefs None -> just the z-score."""
    z = MC.env_z(scores, env_ids)
    return z if not coefs else z * lam(novelty_df, coefs)


def _objective(oof, nov, use_env):
    key = oof["fold"].astype(str).to_numpy() + "|" + oof["Env"].astype(str).to_numpy()
    groups = MC.env_r_groups(key)
    y = oof["truth"].to_numpy(float)
    z = MC.env_z(oof["pred"].to_numpy(float), key)
    n = clean(nov)
    X = np.c_[np.ones(len(n)), n["sim_top5"], n["parents_seen"], n["is_seen"],
              -(1 - n["env_novelty"]) if use_env else np.zeros(len(n))]
    ok = np.isfinite(y)

    def r_of(b):
        lm = 1.0 / (1.0 + np.exp(-(X @ b)))
        return MC.mean_env_r(np.where(ok, y, 0.0), z * lm, groups), float(np.mean(1 - lm))

    def f(b):
        r, shrink = r_of(np.clip(b, [lo for lo, _ in BOUNDS], [hi for _, hi in BOUNDS]))
        return -(r - REG * shrink)
    return f, r_of


def fit_shrinkage(oof_df: pd.DataFrame, novelty_df: pd.DataFrame, use_env: bool = False) -> dict:
    """b0..b4 maximising the pooled mean within-field r (minus a light shrink penalty)."""
    oof_df = oof_df.reset_index(drop=True)
    novelty_df = novelty_df.reset_index(drop=True)
    f5, r_of = _objective(oof_df, novelty_df, use_env)
    k = 5 if use_env else 4                       # without the farm term b4 stays 0

    def f(x):
        return f5(np.r_[x, np.zeros(5 - k)])
    ident = np.array([IDENTITY[c] for c in COEFS])
    grid = [np.array([b0, b1, b2, b3, 0.0][:k]) for b0 in GRID["b0"] for b1 in GRID["b1"]
            for b2 in GRID["b2"] for b3 in GRID["b3"]]
    grid.sort(key=f)
    starts = [ident[:k]] + grid[:2]
    best = min((minimize(f, s0, method="Powell", bounds=BOUNDS[:k],
                         options={"xtol": 1e-3, "ftol": 1e-6, "maxfev": 3000}) for s0 in starts),
               key=lambda m: m.fun)
    best_x = np.r_[best.x, np.zeros(5 - k)]
    b = np.clip(best_x, [lo for lo, _ in BOUNDS], [hi for _, hi in BOUNDS])
    r0, _ = r_of(ident)
    r1, shrink = r_of(b)
    if r1 <= r0:                                   # no clear benefit -> lambda ~ 1
        b, r1, shrink = ident, r0, r_of(ident)[1]
    out = {c: float(v) for c, v in zip(COEFS, b)}
    return {**out, "r_before": float(r0), "r_after": float(r1), "mean_shrink": float(shrink), "use_env": use_env}


def coefs_only(c: dict | None) -> dict | None:
    return None if c is None else {k: c[k] for k in COEFS}


def crossfit(oof: pd.DataFrame, nov: pd.DataFrame, use_env: bool = False) -> tuple[pd.DataFrame, dict]:
    """Shrunk OOF where fold f uses coefficients fitted on the other folds; plus the fit on all."""
    oof = oof.reset_index(drop=True)
    nov = nov.reset_index(drop=True)
    out = oof.copy()
    key = oof["fold"].astype(str) + "|" + oof["Env"].astype(str)
    per_fold = {}
    for f in pd.unique(oof["fold"]):
        m = (oof["fold"] == f).to_numpy()
        c = fit_shrinkage(oof[~m], nov[~m], use_env)
        per_fold[f] = coefs_only(c)
        out.loc[m, "pred"] = apply_shrinkage(oof.loc[m, "pred"], key[m], nov[m], per_fold[f])
    return out, {"all": fit_shrinkage(oof, nov, use_env), "per_fold": per_fold}


def bench_shrinkage(oof: pd.DataFrame, nov: pd.DataFrame, name: str, fold_list: list, use_env: bool = False,
                    log: bool = True, **kw) -> dict:
    """Score the cross-fitted shrunk OOF against the unshrunk one (step-4 rule); per-group r table."""
    base = oof.assign(pred=MC.env_z(oof["pred"], oof["fold"].astype(str) + "|" + oof["Env"].astype(str)))
    shr, fits = crossfit(oof, nov, use_env)
    oof_dir = Path(kw.get("oof_dir", R.OOF_DIR))
    oof_dir.mkdir(parents=True, exist_ok=True)
    base_name = f"{name}__z"
    base.to_parquet(oof_dir / f"{base_name}.parquet", index=False)
    res = R.score_oof(shr, f"{name}__shrink" + ("_env" if use_env else ""), {"coefs": coefs_only(fits["all"]),
                      "use_env": use_env}, fold_list, compare_to=base_name, log=log,
                      notes="step 7 shrinkage (cross-fitted by fold)", **kw)
    cat_b, cat_a = R.S.category_r(base), R.S.category_r(shr)
    table = pd.DataFrame({"before": cat_b, "after": cat_a}).T
    table["score_2026w"] = [R.S.score_2026w(cat_b), R.S.score_2026w(cat_a)]
    print("\nPer-novelty r before / after shrinkage:")
    print(table.round(4).to_string())
    return {"result": res, "fits": fits, "table": table, "kept": bool(res["compare"].get("kept"))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", required=True, help="OOF name in outputs/bench/oof/")
    ap.add_argument("--env", action="store_true", help="also bench the unusual-farm term b4")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args(argv)
    ctx = R.load_ctx()
    yc = pd.read_parquet(Path(ctx["proc_dir"]) / R.YIELD_CLEAN)
    oof = pd.read_parquet(R.OOF_DIR / f"{a.oof}.parquet")
    nov = novelty_for_oof(oof, MC.feat_dir(ctx))
    folds = R.F.get_folds(yc, "main", ctx.get("template_keys"))
    r = bench_shrinkage(oof, nov, a.oof, folds, log=not a.no_log)
    print(f"coefficients (all folds): {coefs_only(r['fits']['all'])}  -> {'KEPT' if r['kept'] else 'not used'}")
    if a.env:
        r2 = bench_shrinkage(oof, nov, a.oof, folds, use_env=True, log=not a.no_log)
        print(f"with b4: {coefs_only(r2['fits']['all'])}  -> {'KEPT' if r2['kept'] else 'not used'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
