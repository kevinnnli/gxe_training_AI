"""Run the whole pipeline in order, from loading the data to the latest finished step.

    python run_pipeline.py                         # data already in data/raw/
    python run_pipeline.py --from ~/Downloads/G2F  # import the data first, then run
    python run_pipeline.py --only 1                # run a single step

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

STEPS = [
    ("0", "load + check data", "00_data_loader/load_data.py"),
    ("1", "clean", "01_cleaner/clean.py"),
    ("2", "G×E analysis", "02_mathematical_model_GXE/run_gxe_analysis.py"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="source", help="folder with the downloaded data files (step 0 imports them)")
    ap.add_argument("--link", action="store_true", help="step 0 links instead of copying")
    ap.add_argument("--only", help="run only this step number")
    args = ap.parse_args()

    for num, name, script in STEPS:
        if args.only is not None and num != args.only:
            continue
        cmd = [sys.executable, str(ROOT / script)]
        if num == "0":
            cmd += (["--from", args.source] if args.source else []) + (["--link"] if args.link else [])
        print(f"\n{'=' * 70}\nSTEP {num}: {name}   ({script})\n{'=' * 70}", flush=True)
        t0 = time.time()
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            print(f"\nStopped: step {num} ({name}) failed. Fix it and run again.")
            return 1
        print(f"-- step {num} done in {time.time() - t0:.0f} s")
    print("\nAll steps finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
