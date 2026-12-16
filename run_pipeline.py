"""Run the whole pipeline in order, from the raw files to the latest finished step.

    python run_pipeline.py                          # data already in data/raw/
    python run_pipeline.py --from ~/Downloads/G2F   # copy the downloaded files in first
    python run_pipeline.py --only 2b                # run a single step
    python run_pipeline.py --until 2c               # data steps only (0 -> 2c)
    python run_pipeline.py --only 5                 # rebuild the feature tables
    python run_pipeline.py --only 8                 # re-blend after a model changed
    python run_pipeline.py --warn-only              # carry on while the template is still missing

Each step is a standalone script, so any step can also be run on its own. The pipeline stops at
the first step that fails. New steps are added to STEPS as they are built.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# (number, name, script, extra arguments, takes --raw-dir/--out-dir)
STEPS = [
    ("0", "raw data inventory", "00_raw_data/manifest.py", [], True),
    ("1", "loaders + key-matching report", "01_loaders/loaders.py", ["--report"], True),
    ("2a", "clean yields", "02_cleaners/clean_yield.py", [], True),
    ("2b", "clean DNA", "02_cleaners/clean_dna.py", [], True),
    ("2c", "clean farm data (meta, soil, weather, EC)", "02_cleaners/clean_farm.py", [], True),
    ("3", "target (summary of the variants)", "03_target/targets.py", [], False),
    ("4", "test bench: baseline Gaussian DNA model", "04_bench/run.py", ["--model", "gauss_dna", "--no-log"], False),
    ("5", "feature tables for every fold + F2026", "05_features/build.py", [], False),
    ("6", "G×E analysis", "06_mathematical_model_GXE/run_gxe_analysis.py", [], False),
    ("6a", "M1 Gaussian DNA model", "06_mathematical_model_GXE/m1_gauss.py", [], False),
    ("6b", "M2 LightGBM (+ feature-group ablation)", "06_mathematical_model_GXE/m2_lgbm.py",
     ["--ablation", "--twin", "--flw-only"], False),
    ("6c", "M3 PyTorch ranker", "06_mathematical_model_GXE/m3_ranker.py", [], False),
    ("6d", "M4 reaction norm (skips itself without farm features)", "06_mathematical_model_GXE/m4_reaction_norm.py", [], False),
    ("8", "blend + shrinkage (step 7 inside)", "08_ensemble/blend.py", [], False),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="source", help="folder with the downloaded files (step 0 copies them in)")
    ap.add_argument("--link", action="store_true", help="step 0 symlinks instead of copying")
    ap.add_argument("--warn-only", action="store_true", help="step 0 does not stop if the template is missing")
    ap.add_argument("--robust", action="store_true", help="step 2a: median/MAD outlier rule")
    ap.add_argument("--spatial", action="store_true", help="step 2a: also output Yield_adj")
    ap.add_argument("--raw-dir", help="default data/raw")
    ap.add_argument("--out-dir", help="default data/processed")
    ap.add_argument("--only", help="run only this step (e.g. 2b or 5)")
    ap.add_argument("--until", help="stop after this step (e.g. 2c)")
    args = ap.parse_args()

    numbers = [s[0] for s in STEPS]
    for flag in ("only", "until"):
        if getattr(args, flag) and getattr(args, flag) not in numbers:
            ap.error(f"--{flag} must be one of {', '.join(numbers)}")

    for num, name, script, extra, dirs in STEPS:
        if args.only is not None and num != args.only:
            continue
        cmd = [sys.executable, str(ROOT / script), *extra]
        if dirs:
            cmd += (["--raw-dir", args.raw_dir] if args.raw_dir else []) + (["--out-dir", args.out_dir] if args.out_dir else [])
        if num == "0":
            cmd += (["--from", args.source] if args.source else []) + (["--link"] if args.link else [])
            cmd += ["--warn-only"] if args.warn_only else []
        if num == "5" and args.out_dir:
            cmd += ["--proc-dir", args.out_dir]
        if num == "2a":
            cmd += (["--robust"] if args.robust else []) + (["--spatial"] if args.spatial else [])
        print(f"\n{'=' * 70}\nSTEP {num}: {name}   ({script})\n{'=' * 70}", flush=True)
        t0 = time.time()
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            print(f"\nStopped: step {num} ({name}) failed. Fix it and run again.")
            return 1
        print(f"-- step {num} done in {time.time() - t0:.0f} s", flush=True)
        if args.until == num:
            break
    print("\nAll steps finished. Data report: docs/data_report.md; bench scores: results/bench_log.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
