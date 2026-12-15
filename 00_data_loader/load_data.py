"""STEP 0 - Load the raw data: bring the organisers' files in, check them, report what can run.

The code in this repo only says WHAT to do. The data comes from us. This step is where we hand
the data over:

  1. IMPORT (optional): copy the organisers' files from wherever you downloaded them
     (e.g. your Downloads folder) into data/raw/. Only files the pipeline knows are copied;
     names are kept. Git ignores data/raw/, so nothing is uploaded to GitHub.
  2. CHECK: find every expected file, read it, check its columns and size.
  3. REPORT: which pipeline steps can run with the files present, and what is missing.

Usage:
    python 00_data_loader/load_data.py                       # check what is in data/raw/
    python 00_data_loader/load_data.py --from ~/Downloads/G2F  # import, then check
    python 00_data_loader/load_data.py --from DIR --link       # link instead of copy (saves disk)

Exit code 0 if the pipeline can start (yield file present and valid), 1 otherwise.
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data import RAW_FILES, check_all  # noqa: E402
from common.paths import PROCESSED_DIR, RAW_DIR  # noqa: E402

FARM_FILES = ["train_meta", "train_soil", "train_weather", "train_ec",
              "test_meta", "test_soil", "test_weather", "test_ec"]

# Which steps need which files.
STEP_NEEDS = [
    ("1 cleaner", ["trait"]),
    ("2 G×E analysis", ["trait"]),
    ("3 DNA loader", ["genotype"]),
    ("4-5 bench + baseline model", ["trait", "genotype"]),
    ("6-7 farm features + G×E prediction", ["trait", "genotype", *FARM_FILES]),
    ("9 submission", ["trait", "genotype", "template"]),
]


def import_files(source: Path, raw_dir: Path, link: bool = False) -> list[str]:
    """Copy (or link) every recognised data file under `source` into raw_dir."""
    if not source.is_dir():
        raise SystemExit(f"--from folder not found: {source}")
    raw_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        if not any(fnmatch.fnmatch(path.name, f.pattern) for f in RAW_FILES):
            continue
        dest = raw_dir / path.name
        if dest.exists() and dest.stat().st_size == path.stat().st_size:
            done.append(f"already there  {path.name}")
            continue
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        if link:
            os.symlink(path.resolve(), dest)
        else:
            shutil.copy2(path, dest)
        done.append(f"{'linked' if link else 'copied'}         {path.name}")
    return done


def readiness(status: pd.DataFrame) -> pd.DataFrame:
    ok = dict(zip(status.key, status.ok))
    rows = []
    for step, needs in STEP_NEEDS:
        missing = [k for k in needs if not ok.get(k, False)]
        rows.append({"step": step, "can_run": not missing,
                     "missing": ", ".join(missing) if missing else ""})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="source", type=Path, help="folder with the downloaded files")
    ap.add_argument("--link", action="store_true", help="link instead of copying")
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    args = ap.parse_args()

    if args.source:
        print(f"Importing from {args.source} ...")
        for line in import_files(args.source.expanduser(), args.raw_dir, args.link) or ["no recognised files found"]:
            print("  " + line)
        print()

    status = check_all(args.raw_dir)
    print("Data files:")
    for r in status.itertuples():
        mark = "OK " if r.ok else ("BAD" if r.present else "-- ")
        print(f"  [{mark}] {r.file:<62} {r.details}")

    ready = readiness(status)
    print("\nPipeline steps:")
    for r in ready.itertuples():
        print(f"  [{'yes' if r.can_run else 'no '}] {r.step:<38} {'' if r.can_run else 'needs: ' + r.missing}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    status.to_csv(PROCESSED_DIR / "00_data_status.csv", index=False)

    can_start = bool(status.loc[status.key == "trait", "ok"].iloc[0])
    if not can_start:
        print("\nCannot start: put 1_Training_Trait_Data_2014_2025.csv in data/raw/ "
              "(see data/raw/README.md).")
    return 0 if can_start else 1


if __name__ == "__main__":
    sys.exit(main())
