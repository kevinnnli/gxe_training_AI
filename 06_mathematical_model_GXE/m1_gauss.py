"""STEP 6 / M1 - Gaussian DNA model ("G only").

    python 06_mathematical_model_GXE/m1_gauss.py            # bench lam 0.1 / 0.3 / 1.0, keep the best
    python 06_mathematical_model_GXE/m1_gauss.py --legacy   # check: about 0.24-0.25 on the old folds

Kernel ridge on dna_std: K = exp(-d / median training distance), target = each training hybrid's
mean step-3 score. The same score for a hybrid in every field, so on its own it is pure G (no G×E).
Deterministic: no seeds needed.

Spec variants (b) and (c) (a teammate's multi-kernel model, and a 50/50 blend with it) are not
built: the project builds its own models from scratch.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcommon as MC  # noqa: E402
import registry  # noqa: E402
from mcommon import R  # noqa: E402

import reference_models as RM  # noqa: E402  (04_bench, on the path via mcommon)

NAME = "m1_gauss"
LAMS = (0.1, 0.3, 1.0)
DEFAULT = {"lam": 0.3}


def fit_predict(train_df: pd.DataFrame, test_df: pd.DataFrame, ctx: dict) -> np.ndarray:
    """Kernel prediction minus the training mean (0 = average hybrid; hybrids without DNA get 0)."""
    p = {**DEFAULT, **ctx.get("params", {})}
    return RM.gauss_dna(train_df, test_df, {**ctx, "params": p})


def run_name(lam: float) -> str:
    return f"{NAME}_lam{lam:g}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legacy", action="store_true", help="only the reproduction check on the 75%%-hidden folds")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args(argv)
    ctx = R.load_ctx()
    yc = pd.read_parquet(Path(ctx["proc_dir"]) / R.YIELD_CLEAN)
    if a.legacy:
        R.run_bench(fit_predict, f"{NAME}__legacy", DEFAULT, folds="legacy", ctx=ctx, yc=yc, log=not a.no_log,
                    notes="M1 reproduction check")
        return 0
    base = run_name(0.3)
    res = {0.3: R.run_bench(fit_predict, base, {"lam": 0.3}, ctx=ctx, yc=yc, log=not a.no_log, notes="M1 lam grid")}
    best = 0.3
    for lam in (x for x in LAMS if x != 0.3):
        res[lam] = R.run_bench(fit_predict, run_name(lam), {"lam": lam}, compare_to=base, ctx=ctx, yc=yc,
                               log=not a.no_log, notes="M1 lam grid")
        c = res[lam]["compare"]
        if c.get("kept") and res[lam]["BENCH"] > res[best]["BENCH"]:
            best = lam
    print("\nM1 lam grid: " + ", ".join(f"lam {k:g} BENCH {v['BENCH']:.4f}" for k, v in sorted(res.items()))
          + f"  -> keep lam {best:g}")
    registry.record("m1", run_name(best), "m1_gauss", {"lam": best}, res[best]["BENCH"])
    MC.predict_2026(fit_predict, run_name(best), {"lam": best}, ctx, yc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
