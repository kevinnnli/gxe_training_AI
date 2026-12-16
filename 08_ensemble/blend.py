"""STEP 8 - Ensemble: z-score each model inside each field, then average.

    python 08_ensemble/blend.py                    # blend the models in results/06_models.json
    python 08_ensemble/blend.py --models m1,m2     # only some of them

Order (spec 8.4):  each model -> per-field z-score -> weighted average -> step-7 shrinkage -> Mg/ha
1. Diversity: correlation between every pair of models' OOF scores. Two models above 0.97 are
   near-duplicates: the weaker one is dropped.
2. Starting from the best single model, a model joins the blend only if it clears the step-4 rule
   on its own (against the best single model) or it lifts the blend under the rule.
3. Weights: equal by default. A coarse grid (steps of 0.25, weights >= 0, sum 1) is adopted only
   if it beats equal weights with p_better >= 0.90. Never least-squares weights.
4. Shrinkage (step 7) is fitted on the blended OOF and kept only if it clears the rule.
The choice is written to results/08_blend_choice.json, which final.py uses for the submission.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "06_mathematical_model_GXE"))
sys.path.insert(0, str(ROOT / "07_shrinkage"))
import mcommon as MC  # noqa: E402
import registry  # noqa: E402
import shrink  # noqa: E402
from common.paths import RESULTS_DIR  # noqa: E402
from mcommon import R  # noqa: E402

KEY = ["fold", "Env", "Hybrid_canon"]
DUPLICATE_R = 0.97
STEP = 0.25
CHOICE = RESULTS_DIR / "08_blend_choice.json"


def zscore(oof: pd.DataFrame) -> pd.DataFrame:
    """The model's score z-scored inside each (fold, field)."""
    key = oof["fold"].astype(str) + "|" + oof["Env"].astype(str)
    return oof.assign(pred=MC.env_z(oof["pred"].to_numpy(float), key))


def _aligned(oof_by_model: dict) -> tuple[pd.DataFrame, list[str]]:
    names = list(oof_by_model)
    base = oof_by_model[names[0]][KEY + ["novelty", "truth"]].reset_index(drop=True)
    cols = []
    for n in names:
        z = zscore(oof_by_model[n])[KEY + ["pred"]].rename(columns={"pred": n})
        m = base.merge(z, on=KEY, how="left", validate="one_to_one")
        if len(m) != len(base) or m[n].isna().any():
            raise ValueError(f"model '{n}' does not have the same OOF rows as '{names[0]}'")
        base = m
        cols.append(n)
    return base, cols


def blend(oof_by_model: dict, weights: dict | None = None) -> pd.DataFrame:
    """Per-field z-score of each model, then the weighted average (equal weights by default)."""
    d, names = _aligned(oof_by_model)
    w = np.array([1.0 if weights is None else float(weights.get(n, 0.0)) for n in names])
    if w.sum() <= 0:
        raise ValueError("weights must not all be 0")
    d["pred"] = d[names].to_numpy() @ (w / w.sum())
    return d[KEY + ["novelty", "truth", "pred"]]


def diversity(oof_by_model: dict) -> pd.DataFrame:
    d, names = _aligned(oof_by_model)
    return d[names].corr()


def bench_of(oof: pd.DataFrame) -> float:
    return float(pd.Series({f: R.S.fold_score(g)["r"] for f, g in oof.groupby("fold")}).mean())


def choose_weights(oof_by_model: dict, novelty_df: pd.DataFrame | None = None, step: float = STEP) -> dict:
    """Equal weights vs the best coarse-grid weights; the grid wins only with p_better >= 0.90.
    novelty_df is not needed for the choice (the OOF rows carry their novelty label)."""
    names = list(oof_by_model)
    equal = {n: 1.0 / len(names) for n in names}
    eq = blend(oof_by_model)
    out = {"equal": equal, "weights": equal, "adopted": "equal", "BENCH_equal": bench_of(eq)}
    if len(names) < 2:
        return out
    k = int(round(1 / step))
    grid = [dict(zip(names, np.array(c) / k)) for c in itertools.product(range(k + 1), repeat=len(names))
            if sum(c) == k]
    scored = sorted(((bench_of(blend(oof_by_model, g)), i) for i, g in enumerate(grid)), reverse=True)
    best_w = grid[scored[0][1]]
    cmp = R.S.compare(blend(oof_by_model, best_w), eq)
    out.update({"grid_best": best_w, "BENCH_grid": scored[0][0], "compare_grid_vs_equal": cmp})
    if cmp.get("kept") and best_w != equal:
        out.update({"weights": best_w, "adopted": "grid"})
    return out


def select_models(oof_by_model: dict, bench: dict) -> tuple[list[str], list[dict]]:
    """Drop near-duplicates, then add models greedily under the step-4 rule (spec 8.3)."""
    notes = []
    names = sorted(oof_by_model, key=lambda n: -bench[n])
    if len(names) > 1:
        corr = diversity(oof_by_model)
        for a, b in itertools.combinations(list(names), 2):
            if a in names and b in names and corr.loc[a, b] > DUPLICATE_R:
                weaker = b if bench[a] >= bench[b] else a
                names.remove(weaker)
                notes.append({"model": weaker, "action": "dropped", "why": f"r {corr.loc[a, b]:.3f} with {a if weaker == b else b}"})
    chosen = [names[0]]
    best_single = oof_by_model[names[0]]
    for n in names[1:]:
        alone = R.S.compare(oof_by_model[n], best_single)
        cur = blend({m: oof_by_model[m] for m in chosen})
        trial = blend({m: oof_by_model[m] for m in chosen + [n]})
        lift = R.S.compare(trial, cur)
        add = bool(alone.get("kept") or lift.get("kept"))
        notes.append({"model": n, "action": "added" if add else "left out",
                      "why": f"alone p {alone['p_better']:.2f}, lift {lift['gain']:+.4f} p {lift['p_better']:.2f}"})
        if add:
            chosen.append(n)
    return chosen, notes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="comma list of registry slots (default: every registered model)")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args(argv)
    run(a.models.split(",") if a.models else None, log=not a.no_log)
    return 0


def run(slots=None, log=True, ctx=None, yc=None, reg_path: Path = registry.PATH, oof_dir: Path = R.OOF_DIR,
        log_path: Path = R.LOG, fold_dir: Path = R.F.FOLD_DIR, choice_path: Path = CHOICE, verbose=True) -> dict:
    ctx = ctx if ctx is not None else R.load_ctx()
    yc = yc if yc is not None else pd.read_parquet(Path(ctx["proc_dir"]) / R.YIELD_CLEAN)
    reg = registry.load(reg_path)
    slots = [s for s in (slots or sorted(reg)) if s in reg]
    if not slots:
        raise SystemExit("no models registered yet: run the step-6 model scripts first")
    runs = {reg[s]["run"]: s for s in slots}
    oofs = {n: pd.read_parquet(Path(oof_dir) / f"{n}.parquet") for n in runs}
    bench = {n: bench_of(o) for n, o in oofs.items()}
    folds = R.F.get_folds(yc, "main", ctx.get("template_keys"), folder=fold_dir)
    if verbose:
        print("Single models (BENCH):", {n: round(b, 4) for n, b in bench.items()})
        if len(oofs) > 1:
            print("\nCorrelation of the models' per-field z-scores:")
            print(diversity(oofs).round(3).to_string())
    chosen, notes = select_models(oofs, bench)
    for n in notes:
        print(f"  {n['model']}: {n['action']} ({n['why']})") if verbose else None
    sub = {n: oofs[n] for n in chosen}
    w = choose_weights(sub)
    best_single = max(bench, key=bench.get)
    name = "blend_" + "+".join(runs[n] for n in chosen)
    bl = blend(sub, w["weights"])
    nl = None
    nl_paths = {n: Path(oof_dir) / f"{n}__newloc.parquet" for n in chosen}
    if all(p.exists() for p in nl_paths.values()):
        nl = blend({n: pd.read_parquet(p) for n, p in nl_paths.items()}, w["weights"])
    kw = dict(oof_dir=oof_dir, log_path=log_path, verbose=verbose)
    res = R.score_oof(bl, name, {"models": chosen, "weights": w["weights"], "adopted": w["adopted"]}, folds,
                      nl=nl, compare_to=best_single if best_single != name else None, log=log,
                      notes="step 8 blend", **kw)
    nov = shrink.novelty_for_oof(bl, MC.feat_dir(ctx))
    sh = shrink.bench_shrinkage(bl, nov, name, folds, log=log, **kw)
    sh_env = None
    if (nov["env_novelty"] < 1).any():
        sh_env = shrink.bench_shrinkage(bl, nov, name, folds, use_env=True, log=log, **kw)
    coefs = None
    if sh["kept"]:
        coefs = shrink.coefs_only(sh["fits"]["all"])
        if sh_env is not None and sh_env["kept"] and sh_env["result"]["BENCH"] > sh["result"]["BENCH"]:
            coefs = shrink.coefs_only(sh_env["fits"]["all"])
    choice = {"blend": name, "models": [{"slot": runs[n], "run": n, "module": reg[runs[n]]["module"],
                                         "params": reg[runs[n]]["params"], "BENCH": round(bench[n], 4)} for n in chosen],
              "weights": w["weights"], "weights_adopted": w["adopted"], "BENCH_blend": round(res["BENCH"], 4),
              "BENCH_best_single": round(bench[best_single], 4), "blend_vs_best_single": res["compare"],
              "shrink": coefs, "shrink_bench": round(sh["result"]["BENCH"], 4), "shrink_kept": sh["kept"],
              "selection_notes": notes}
    Path(choice_path).parent.mkdir(parents=True, exist_ok=True)
    Path(choice_path).write_text(json.dumps(choice, indent=1, default=float) + "\n")
    if verbose:
        print(f"\nBlend {name}: BENCH {res['BENCH']:.4f} (best single {bench[best_single]:.4f}); weights "
              f"{w['adopted']}; shrinkage {'ON' if coefs else 'off'} -> {choice_path}")
    return choice


if __name__ == "__main__":
    sys.exit(main())
