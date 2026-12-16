"""STEP 5 - Assemble the feature table for every bench fold, and F2026 for the submission.

    python 05_features/build.py                 # main + new-location folds + F2026 (cached)
    python 05_features/build.py --force         # rebuild even if cached
    python 05_features/build.py --only M2021    # one fold

Writes data/processed/features/<fold>.parquet: key (Env, Hybrid_canon), role (train/test), then
every builder's columns. F2026 = trained on all 2014-2025 rows, applied to the template.
A table is rebuilt only when a builder version, the fold or an input file changed.

Builders (5a -> 5b -> 5d -> 5e -> 5c). Those that need farm files are skipped until the farm
cleaner has run; the report says which.
Reports: results/05_feature_report.csv, results/05_oof_check.csv (leakage check: for every
yield-trained feature, its within-Env r with the target on train rows vs test rows).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.paths import (DNA_RAW01, DNA_STD, ENV_EC, ENV_TABLE, ENV_TRIAL_INFO, PROCESSED_DIR,  # noqa: E402
                          RESULTS_DIR, TEMPLATE_KEYS, WEATHER_DAILY, YIELD_CLEAN, add_step_folder)

add_step_folder("04_bench")
import dna_feats  # noqa: E402
import fcommon as C  # noqa: E402
import farm_feats  # noqa: E402
import flowering  # noqa: E402
import folds as F  # noqa: E402
import novelty  # noqa: E402
import targets as T  # noqa: E402
import twins  # noqa: E402

FEAT_DIR = PROCESSED_DIR / "features"
KEY = ["Env", "Hybrid_canon", "role"]
TEST_COLS = ["Env", "Year", "Location", "Field_Location", "Hybrid_canon", "Hybrid", "Parent1", "Parent2",
             "Parent1_orig", "Parent2_orig"]
INPUTS = [YIELD_CLEAN, DNA_STD, DNA_RAW01, WEATHER_DAILY, ENV_TABLE, ENV_EC, ENV_TRIAL_INFO, TEMPLATE_KEYS]
VERSIONS = {"dna": dna_feats.VERSION, "farm": farm_feats.VERSION, "novelty": novelty.VERSION,
            "twins": twins.VERSION, "flowering": flowering.VERSION, "build": "5-1",
            "target": f"{T.DEFAULT_KIND}/{T.DEFAULT_WEIGHTING}"}
YIELD_TRAINED = ["dna_gauss", "parent1_gca", "parent2_gca", "parent_dna_mean1", "parent_dna_mean2",
                 "dna_trait_silk", "dna_trait_height", "dna_trait_moist"]


def load_ctx(proc: Path = PROCESSED_DIR) -> dict:
    def opt(name):
        p = proc / name
        return pd.read_parquet(p) if p.exists() else None
    return {"seed": 42, "proc_dir": proc, "feat_dir": proc / "features", "dna_std": opt(DNA_STD),
            "dna_raw01": opt(DNA_RAW01), "env_table": opt(ENV_TABLE), "weather_daily": opt(WEATHER_DAILY),
            "env_ec": opt(ENV_EC), "env_trial_info": opt(ENV_TRIAL_INFO), "template_keys": opt(TEMPLATE_KEYS)}


def signature(name: str, fold_def: dict, proc: Path) -> str:
    stats = {}
    for f in INPUTS:
        p = proc / f
        stats[f] = [p.stat().st_size, p.stat().st_mtime_ns] if p.exists() else None
    blob = json.dumps({"fold": name, "def": fold_def, "inputs": stats, "versions": VERSIONS}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def make_apply(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    te = test[[c for c in TEST_COLS if c in test.columns]].copy()
    return pd.concat([train.assign(role="train"), te.assign(role="test")], ignore_index=True)


def build_table(train: pd.DataFrame, test: pd.DataFrame, ctx: dict) -> tuple[pd.DataFrame, dict]:
    apply_df = make_apply(train, test)
    info: dict = {"skipped": []}
    parts = [apply_df[KEY]]
    d = dna_feats.build(train, apply_df, ctx)
    parts.append(d)
    f = farm_feats.build(train, apply_df, ctx)
    if f.attrs.get("skipped"):
        info["skipped"].append(f"farm: {f.attrs['skipped']}")
    else:
        info["gdd_silk_med"] = f.attrs.get("gdd_silk_med")
    parts.append(f)
    parts.append(novelty.build(train, apply_df, ctx))
    if f.attrs.get("env_features") is not None:
        parts.append(twins.build(train, apply_df, ctx, f.attrs["env_features"]))
    else:
        info["skipped"].append("twins: needs farm features")
    fl = flowering.build(train, apply_df, ctx)
    if fl.attrs.get("skipped"):
        info["skipped"].append(f"flowering: {fl.attrs['skipped']}")
    else:
        info["heldout_r_gdd_to_silk"] = fl.attrs.get("heldout_r_gdd_to_silk")
        info["env_r_pred_silk_dap"] = fl.attrs.get("env_r_pred_silk_dap")
    parts.append(fl)
    table = pd.concat(parts, axis=1)
    for c in table.columns:
        if c not in KEY and c != "tester" and pd.api.types.is_float_dtype(table[c]):
            table[c] = table[c].astype(np.float32)
    table["tester"] = table["tester"].astype(str)
    return table, info


def oof_check(table: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame | None) -> list[dict]:
    """Within-Env r between each yield-trained feature and the yield z-score, train vs test rows.
    Test truth is used ONLY for this report, after the features are built."""
    if test is None or "Yield_Mg_ha" not in test.columns:
        return []
    truth = pd.concat([train["Yield_Mg_ha"], test["Yield_Mg_ha"]], ignore_index=True)
    env = table["Env"]
    rows = []
    for c in [c for c in YIELD_TRAINED if c in table.columns]:
        res = {"feature": c}
        for role in ("train", "test"):
            m = (table["role"] == role).to_numpy()
            res[f"r_{role}"] = C.mean_env_r(env[m], table.loc[m, c], truth[m])
        res["gap"] = res["r_train"] - res["r_test"]
        rows.append(res)
    return rows


def build_fold(name: str, train: pd.DataFrame, test: pd.DataFrame, ctx: dict, fold_def: dict,
               force: bool = False, truth_test: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    out_dir = Path(ctx["feat_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path, meta_path = out_dir / f"{name}.parquet", out_dir / f"{name}.meta.json"
    sig = signature(name, fold_def, Path(ctx["proc_dir"]))
    if not force and path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("signature") == sig:
            return pd.read_parquet(path), {**meta.get("info", {}), "cached": True}
    table, info = build_table(train, test, {**ctx, "fold": name})
    info["oof_check"] = oof_check(table, train, truth_test)
    table.to_parquet(path, index=False)
    meta_path.write_text(json.dumps({"signature": sig, "versions": VERSIONS, "info": info}, indent=1, default=float) + "\n")
    return table, {**info, "cached": False}


def template_test(tmpl: pd.DataFrame) -> pd.DataFrame:
    t = tmpl.copy()
    t["Env"] = t["Env"].str.strip()
    return t.drop_duplicates(["Env", "Hybrid_canon"])[[c for c in TEST_COLS if c in t.columns]].reset_index(drop=True)


NOVELTY_COLS = ["sim_max", "sim_top5", "parents_seen", "is_seen"]
TWIN_COLS = ["env_novelty"]


def feature_groups(columns) -> dict:
    """Feature column -> the builder that made it: dna (5a), farm (5b), flowering (5c),
    novelty (5d), twins (5e). Step-6 models use it to switch builders on and off."""
    fl = set(flowering.COLUMNS)
    out = {}
    for c in columns:
        if c in KEY:
            continue
        if c.startswith("dna_") or c in ("het_rate", "tester") or c.startswith(("parent1_", "parent2_", "parent_dna")):
            out[c] = "dna"
        elif c in fl:
            out[c] = "flowering"
        elif c in NOVELTY_COLS:
            out[c] = "novelty"
        elif c in TWIN_COLS:
            out[c] = "twins"
        else:
            out[c] = "farm"
    return out


def load_features(name: str, feat_dir: Path = FEAT_DIR) -> pd.DataFrame:
    """For Step-6 models: the feature table of one fold (or 'F2026')."""
    return pd.read_parquet(Path(feat_dir) / f"{name}.parquet")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", help="build one fold (e.g. M2021 or F2026)")
    ap.add_argument("--proc-dir", type=Path, default=PROCESSED_DIR)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--fold-dir", type=Path, help="saved bench folds (default outputs/bench/folds)")
    a = ap.parse_args(argv)
    ctx = load_ctx(a.proc_dir)
    yc = pd.read_parquet(a.proc_dir / YIELD_CLEAN)
    tmpl = ctx["template_keys"]
    fold_dir = a.fold_dir or (F.FOLD_DIR if a.proc_dir == PROCESSED_DIR else a.proc_dir / "folds")
    fold_list = F.get_folds(yc, "main", tmpl, fold_dir) + F.get_folds(yc, "newloc", tmpl, fold_dir)
    rep, oof_rows = [], []
    jobs = [(f.name, f) for f in fold_list] + [("F2026", None)]
    for name, f in jobs:
        if a.only and name != a.only:
            continue
        if f is None:
            if tmpl is None:
                print("F2026: skipped (template_keys.parquet not found: add the submission template)")
                rep.append({"fold": "F2026", "skipped": "template not found"})
                continue
            train, test = yc, template_test(tmpl)
            fold_def = {"template_rows": len(tmpl)}
            truth = None
        else:
            train, test = f.split(yc)
            fold_def = {k: v for k, v in f.__dict__.items() if k not in ("mix", "data_sig")}
            truth = test
        table, info = build_fold(name, train, test, {**ctx, "feat_dir": a.proc_dir / "features"}, fold_def,
                                 a.force, truth)
        feats = [c for c in table.columns if c not in KEY]
        all_nan = [c for c in feats if table[c].isna().all()]
        rep.append({"fold": name, "rows": len(table), "test_rows": int((table.role == "test").sum()),
                    "features": len(feats), "all_nan_cols": len(all_nan), "cached": info.get("cached"),
                    "gdd_silk_med": info.get("gdd_silk_med"), "heldout_r_gdd_to_silk": info.get("heldout_r_gdd_to_silk"),
                    "env_r_pred_silk_dap": info.get("env_r_pred_silk_dap"), "skipped": " | ".join(info.get("skipped", []))})
        for r in info.get("oof_check", []):
            oof_rows.append({"fold": name, **r})
        print(f"{name:<10} {len(table):>7,} rows, {len(feats)} features"
              f"{' (cached)' if info.get('cached') else ''}{'; all-NaN: ' + ', '.join(all_nan[:5]) if all_nan else ''}")
        if name == "F2026" and tmpl is not None:
            k = tmpl.assign(Env=tmpl["Env"].str.strip()).merge(table[table.role == "test"][["Env", "Hybrid_canon"]],
                                                                on=["Env", "Hybrid_canon"], how="left", indicator=True)
            print(f"F2026: {int((k['_merge'] == 'both').sum()):,} of {len(tmpl):,} template rows have features")
    a.results_dir.mkdir(parents=True, exist_ok=True)
    rep = pd.DataFrame(rep)
    rep.to_csv(a.results_dir / "05_feature_report.csv", index=False, float_format="%.4f")
    if oof_rows:
        oc = pd.DataFrame(oof_rows)
        oc.to_csv(a.results_dir / "05_oof_check.csv", index=False, float_format="%.4f")
        print("\nOOF check (mean within-Env r with yield; train rows vs test rows, averaged over folds):")
        print(oc.groupby("feature")[["r_train", "r_test", "gap"]].mean().round(3).to_string())
    if rep.get("skipped") is not None and rep["skipped"].fillna("").str.len().gt(0).any():
        print("\nSkipped: " + "; ".join(sorted(set(s for s in rep["skipped"].dropna() if s))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
