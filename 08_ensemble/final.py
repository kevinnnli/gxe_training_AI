"""STEP 8 -> submission: build one candidate submission file from the chosen blend.

    python 08_ensemble/final.py                       # outputs/submissions/sub_blend.csv
    python 08_ensemble/final.py --name sub_m1 --models m1_gauss_lam0.3    # a single model
    python 08_ensemble/final.py --refresh             # retrain every model for 2026 first

1. For each model of the blend (results/08_blend_choice.json): its 2026 prediction,
   outputs/preds_2026/<run>.parquet (trained on all 2014-2025 rows; made here if missing).
2. Per-field z-score, then the chosen weights (template fields).
3. The fitted step-7 shrinkage, if the bench kept it, using the template rows' novelty features
   (computed against all 2014-2025 hybrids, in the F2026 feature table).
4. to_yield() -> Mg/ha (the field ranking is unchanged; values just look realistic).
5. Back onto the template by row_id: the organisers' Env / Hybrid strings and row order exactly.
6. outputs/submissions/<name>.csv (Env, Hybrid, Yield_Mg_ha) + the submission check.
Nothing is uploaded: the team agrees on each of the 5 submissions first.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "06_mathematical_model_GXE"))
sys.path.insert(0, str(ROOT / "07_shrinkage"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import blend as BL  # noqa: E402
import check_submission as CS  # noqa: E402
import mcommon as MC  # noqa: E402
import registry  # noqa: E402
import shrink  # noqa: E402
from common.paths import OUTPUTS_DIR  # noqa: E402
from mcommon import R, T  # noqa: E402

SUB_DIR = OUTPUTS_DIR / "submissions"


def model_preds(models: list[dict], ctx, yc, pred_dir: Path, refresh: bool) -> dict:
    out = {}
    for m in models:
        p = Path(pred_dir) / f"{m['run']}.parquet"
        if refresh or not p.exists():
            MC.predict_2026(registry.fit_function(m["module"]), m["run"], m["params"], ctx, yc, pred_dir)
        out[m["run"]] = pd.read_parquet(p)
    return out


def make_submission(name: str = "sub_blend", choice: dict | None = None, choice_path: Path = BL.CHOICE,
                    ctx: dict | None = None, yc: pd.DataFrame | None = None, pred_dir: Path = MC.PRED_DIR,
                    out_dir: Path = SUB_DIR, refresh: bool = False, template: pd.DataFrame | None = None) -> Path:
    ctx = ctx if ctx is not None else R.load_ctx()
    tmpl = ctx.get("template_keys")
    if tmpl is None:
        raise SystemExit("template_keys.parquet not found: add the 2026 submission template and rerun steps 0-5")
    yc = yc if yc is not None else pd.read_parquet(Path(ctx["proc_dir"]) / R.YIELD_CLEAN)
    choice = choice if choice is not None else json.loads(Path(choice_path).read_text())
    preds = model_preds(choice["models"], ctx, yc, pred_dir, refresh)
    base = tmpl.sort_values("row_id")[["row_id", "Env", "Hybrid", "Hybrid_canon"]].reset_index(drop=True)
    env_key = base["Env"].str.strip().to_numpy()
    w = choice.get("weights") or {r: 1.0 for r in preds}
    total = np.zeros(len(base))
    for run, p in preds.items():
        s = base[["row_id"]].merge(p[["row_id", "score"]], on="row_id", how="left")["score"].fillna(0.0)
        total += float(w.get(run, 0.0)) * MC.env_z(s.to_numpy(float), env_key)
    total /= sum(float(w.get(r, 0.0)) for r in preds)

    if choice.get("shrink"):
        f26 = MC.feature_table("F2026", MC.feat_dir(ctx))
        te = f26[f26["role"] == "test"]
        nov = (pd.DataFrame({"Env": env_key, "Hybrid_canon": base["Hybrid_canon"].to_numpy()})
               .merge(te[["Env", "Hybrid_canon"] + [c for c in shrink.FEATS if c in te.columns]],
                      on=["Env", "Hybrid_canon"], how="left"))
        score = shrink.apply_shrinkage(total, env_key, nov, choice["shrink"])
    else:
        score = MC.env_z(total, env_key)
    yld = T.to_yield(score, env_key, yc)
    sub = pd.DataFrame({"Env": base["Env"], "Hybrid": base["Hybrid"], "Yield_Mg_ha": np.round(yld, 4)})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    sub.to_csv(path, index=False)
    (out_dir / f"{name}.json").write_text(json.dumps({"choice": choice, "rows": len(sub)}, indent=1, default=float) + "\n")
    problems = CS.check(sub, template if template is not None else CS.template_strings(Path(ctx["proc_dir"])))
    if problems:
        raise RuntimeError("submission check failed:\n  - " + "\n  - ".join(problems))
    print(f"{path}: {len(sub):,} rows, {sub['Env'].nunique()} fields; submission check passed. "
          "Not uploaded: the team decides.")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="sub_blend")
    ap.add_argument("--models", help="comma list of OOF run names (equal weights, no shrinkage) instead of the blend")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)
    choice = None
    if a.models:
        reg = {v["run"]: v for v in registry.load().values()}
        runs = a.models.split(",")
        missing = [r for r in runs if r not in reg]
        if missing:
            raise SystemExit(f"not in results/06_models.json: {', '.join(missing)}")
        choice = {"models": [{"run": r, "module": reg[r]["module"], "params": reg[r]["params"]} for r in runs],
                  "weights": None, "shrink": None}
    make_submission(a.name, choice, refresh=a.refresh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
