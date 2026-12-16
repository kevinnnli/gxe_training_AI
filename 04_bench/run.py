"""STEP 4 - Bench runner: put any model through every fold, score it, save OOF, log it.

    python 04_bench/run.py --model gauss_dna                        # main folds (+ new-location)
    python 04_bench/run.py --model gauss_dna --folds legacy         # prototype check (~0.246)
    python 04_bench/run.py --model gauss_dna --target rankit --compare-to gauss_dna
    python 04_bench/run.py --target-study                           # spec 3.4: z vs rankit vs weights

In code:  run_bench(fit_predict, name, params, folds="main", compare_to=None) -> dict

The model never sees test yields: test_df only has key columns (Env, Year, Location, Hybrid
names, parents). OOF predictions -> outputs/bench/oof/<name>.parquet (fold, Env, Hybrid_canon,
novelty, truth, pred). One row per run is appended to results/bench_log.csv.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import folds as F  # noqa: E402
import score as S  # noqa: E402
from common.novelty import CATEGORIES, classify_novelty  # noqa: E402
from common.paths import (DNA_RAW01, DNA_STD, ENV_EC, ENV_TABLE, ENV_TRIAL_INFO, OUTPUTS_DIR,  # noqa: E402
                          PROCESSED_DIR, RESULTS_DIR, TEMPLATE_KEYS, WEATHER_DAILY, YIELD_CLEAN)

SEED = 42
OOF_DIR = OUTPUTS_DIR / "bench" / "oof"
LOG = RESULTS_DIR / "bench_log.csv"
TEST_COLS = ["Env", "Year", "Location", "Field_Location", "Hybrid_canon", "Hybrid", "Parent1", "Parent2",
             "Parent1_orig", "Parent2_orig"]
MAIN_NAMES = [f"N{y}" for y in F.NATURAL] + [f"M{y}" for y in F.MASKED]
LOG_COLUMNS = (["date", "author", "machine", "git_commit", "model", "params_json", "target_kind", "fold_set",
                "BENCH", "score_2026w"] + [f"fold_{n}_r" for n in MAIN_NAMES]
               + ["r_seen", "r_both", "r_one", "r_none", "newloc_r", "compared_to", "gain", "p_better",
                  "kept", "runtime_min", "notes"])


def load_ctx(proc: Path = PROCESSED_DIR, seed: int = SEED) -> dict:
    def opt(name):
        p = proc / name
        return pd.read_parquet(p) if p.exists() else None
    return {"seed": seed, "proc_dir": proc, "feat_dir": proc / "features", "dna_std": opt(DNA_STD),
            "dna_raw01": opt(DNA_RAW01),
            "env_table": opt(ENV_TABLE), "weather_daily": opt(WEATHER_DAILY), "env_ec": opt(ENV_EC),
            "env_trial_info": opt(ENV_TRIAL_INFO), "template_keys": opt(TEMPLATE_KEYS)}


def _run_folds(fit_predict, folds: list, yc: pd.DataFrame, ctx: dict, params: dict) -> pd.DataFrame:
    parts = []
    for f in folds:
        train, test = f.split(yc)
        test_df = test[[c for c in TEST_COLS if c in test.columns]].copy()
        assert "Yield_Mg_ha" not in test_df.columns and "Yield_adj" not in test_df.columns
        pred = np.asarray(fit_predict(train.copy(), test_df, {**ctx, "fold": f.name, "params": params}), float)
        if pred.shape != (len(test),):
            raise ValueError(f"{f.name}: model returned {pred.shape}, expected ({len(test)},)")
        parts.append(pd.DataFrame({"fold": f.name, "Env": test["Env"].to_numpy(),
                                   "Hybrid_canon": test["Hybrid_canon"].to_numpy(),
                                   "novelty": classify_novelty(train, test).to_numpy(),
                                   "truth": test["Yield_Mg_ha"].to_numpy(float), "pred": pred}))
    return pd.concat(parts, ignore_index=True)


def _git() -> str:
    try:
        c = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return c + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def _author() -> str:
    import os
    if os.environ.get("G2F_AUTHOR"):
        return os.environ["G2F_AUTHOR"]
    try:
        return subprocess.run(["git", "config", "user.name"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def append_log(row: dict, path: Path = LOG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{c: row.get(c, "") for c in LOG_COLUMNS}])
    df.to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.4f")


def run_bench(fit_predict, name: str, params: dict | None = None, folds: str = "main",
              compare_to: str | None = None, newloc: bool = True, notes: str = "",
              ctx: dict | None = None, yc: pd.DataFrame | None = None, log: bool = True,
              oof_dir: Path = OOF_DIR, log_path: Path = LOG, fold_dir: Path = F.FOLD_DIR,
              verbose: bool = True) -> dict:
    t0 = time.time()
    params = dict(params or {})
    ctx = ctx if ctx is not None else load_ctx()
    yc = yc if yc is not None else pd.read_parquet(Path(ctx["proc_dir"]) / YIELD_CLEAN)
    fold_list = F.get_folds(yc, folds, ctx.get("template_keys"), folder=fold_dir)
    oof = _run_folds(fit_predict, fold_list, yc, ctx, params)
    nl = None
    if newloc and folds == "main":
        nl_folds = F.get_folds(yc, "newloc", ctx.get("template_keys"), folder=fold_dir)
        if nl_folds:
            nl = _run_folds(fit_predict, nl_folds, yc, ctx, params)
    return score_oof(oof, name, params, fold_list, folds, nl, compare_to, notes, log, oof_dir, log_path,
                     verbose, (time.time() - t0) / 60)


def score_oof(oof: pd.DataFrame, name: str, params: dict, fold_list: list, folds: str = "main",
              nl: pd.DataFrame | None = None, compare_to: str | None = None, notes: str = "",
              log: bool = True, oof_dir: Path = OOF_DIR, log_path: Path = LOG, verbose: bool = True,
              runtime_min: float = 0.0) -> dict:
    """Score a set of OOF predictions (from a model, a blend or a post-processing step), save them,
    compare with an earlier run and log one row. oof: fold, Env, Hybrid_canon, novelty, truth, pred."""
    oof_dir = Path(oof_dir)
    oof_dir.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(oof_dir / f"{name}.parquet", index=False)
    rows = []
    for f in fold_list:
        d = oof[oof.fold == f.name]
        fs = S.fold_score(d)
        cat = S.category_r(d)
        rows.append({"fold": f.name, "r": fs["r"], "r_nan_as_0": fs["r_nan_as_0"], "envs": fs["n_env"],
                     "nan_envs": len(fs["nan_envs"]), **{f"r_{c}": cat[c] for c in CATEGORIES},
                     **{f"share_{c}": f.mix.get(c, 0.0) for c in CATEGORIES}})
    table = pd.DataFrame(rows)
    bench = float(table["r"].mean())
    cat_all = S.category_r(oof)
    s26 = S.score_2026w(cat_all)
    nl_r = np.nan
    if nl is not None and len(nl):
        nl.to_parquet(oof_dir / f"{name}__newloc.parquet", index=False)
        nl_r = float(S.env_r(nl).mean())

    cmp = {}
    if compare_to:
        old = oof_dir / f"{compare_to}.parquet"
        if old.exists():
            cmp = S.compare(oof, pd.read_parquet(old), seed=SEED)
        else:
            print(f"WARNING: no OOF file for '{compare_to}', comparison skipped")

    result = {"name": name, "params": params, "folds": folds, "BENCH": bench, "score_2026w": s26,
              "per_fold": table, "category_r": cat_all, "newloc_r": nl_r, "compare": cmp,
              "runtime_min": runtime_min, "oof": oof}
    if verbose:
        pd.set_option("display.width", 200)
        print(f"\n=== {name}  {json.dumps(params, default=str)}  folds={folds} ===")
        print(table.round(3).to_string(index=False))
        print(f"BENCH = {bench:.4f} | score_2026w = {s26:.4f} | "
              + " ".join(f"r_{c}={cat_all[c]:.3f}" for c in CATEGORIES)
              + (f" | newloc_r = {nl_r:.4f}" if pd.notna(nl_r) else ""))
        if cmp:
            print(f"vs {compare_to}: gain {cmp['gain']:+.4f} (90% {cmp['lo90']:+.4f} .. {cmp['hi90']:+.4f}), "
                  f"p_better {cmp['p_better']:.2f} -> {'KEPT' if cmp['kept'] else 'rejected'}")
    if log:
        per = dict(zip(table["fold"], table["r"]))
        row = {"date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "author": _author(),
               "machine": platform.node(), "git_commit": _git(), "model": name,
               "params_json": json.dumps(params, sort_keys=True, default=str),
               "target_kind": params.get("target", "z"),
               "fold_set": folds, "BENCH": bench, "score_2026w": s26,
               **{f"fold_{n}_r": per.get(n, per.get("L" + n[1:]) if n.startswith("M") else per.get(n, ""))
                  for n in MAIN_NAMES},
               **{f"r_{c}": cat_all[c] for c in CATEGORIES}, "newloc_r": nl_r,
               "compared_to": compare_to or "", "gain": cmp.get("gain", ""), "p_better": cmp.get("p_better", ""),
               "kept": cmp.get("kept", "") if cmp else "", "runtime_min": round(runtime_min, 2),
               "notes": (notes + ("; " if notes else "") + "M columns hold the L (75% hidden) folds"
                         if folds == "legacy" else notes)}
        append_log(row, log_path)
    return result


def target_study(ctx: dict, yc: pd.DataFrame) -> pd.DataFrame:
    """Spec 3.4: Gaussian DNA model with each target variant; keep the winner under the 4.5 rule."""
    from reference_models import gauss_dna
    variants = [("z", "none"), ("rankit", "none"), ("z", "rep_r")]
    if "Yield_adj" in yc.columns:
        variants.append(("z_adj", "none"))
    base = "gauss_dna__z__none"
    rows = []
    for kind, w in variants:
        name = f"gauss_dna__{kind}__{w}"
        r = run_bench(gauss_dna, name, {"target": kind, "weighting": w, "lam": 0.3}, "main",
                      compare_to=None if name == base else base, ctx=ctx, yc=yc,
                      notes="target study (spec 3.4)")
        rows.append({"target": kind, "weighting": w, "BENCH": r["BENCH"], "score_2026w": r["score_2026w"],
                     "newloc_r": r["newloc_r"], "gain_vs_z": r["compare"].get("gain", 0.0),
                     "p_better": r["compare"].get("p_better", np.nan), "kept": r["compare"].get("kept", "baseline")})
    out = pd.DataFrame(rows)
    print("\nTarget study (Gaussian DNA, lam 0.3):")
    print(out.round(4).to_string(index=False))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gauss_dna")
    ap.add_argument("--name", help="run name (default: model name)")
    ap.add_argument("--folds", default="main", choices=["main", "legacy", "newloc"])
    ap.add_argument("--target", default=None)
    ap.add_argument("--weighting", default=None)
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--compare-to")
    ap.add_argument("--notes", default="")
    ap.add_argument("--target-study", action="store_true")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args(argv)
    from reference_models import MODELS
    ctx = load_ctx()
    yc = pd.read_parquet(PROCESSED_DIR / YIELD_CLEAN)
    if a.target_study:
        target_study(ctx, yc)
        return 0
    params = {"lam": a.lam}
    if a.target:
        params["target"] = a.target
    if a.weighting:
        params["weighting"] = a.weighting
    name = a.name or (a.model if a.folds == "main" else f"{a.model}__{a.folds}")
    run_bench(MODELS[a.model], name, params, a.folds, a.compare_to, notes=a.notes, ctx=ctx, yc=yc,
              log=not a.no_log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
