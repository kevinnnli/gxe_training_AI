"""STEP 0 - Raw data: put the organisers' files in data/raw/ and take an inventory.

    python 00_raw_data/manifest.py                          # files already in data/raw/
    python 00_raw_data/manifest.py --from ~/Downloads/G2F   # copy them in first (--link to symlink)

For every expected file: found or missing, path, size, rows, columns, unique Env and Hybrid,
compared with the organisers' README (MISMATCH lines are warnings). Every file under data/raw/
is printed, so a name the patterns miss is obvious.

Writes data/processed/manifest.json and the "Raw file inventory" section of docs/data_report.md.
Exits with an error if the trait file, the numeric DNA file or the submission template is
missing (use --warn-only while you are still collecting files).

Raw files are read-only: this script never edits anything in data/raw/.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import raw_files as rf  # noqa: E402
from common.paths import MANIFEST, PROCESSED_DIR, RAW_DIR  # noqa: E402
from common.report import md_table, write_section  # noqa: E402


def import_files(source: Path, raw_dir: Path, link: bool = False) -> list[str]:
    """Copy (or symlink) every file in `source` whose name matches a known pattern."""
    source = Path(source).expanduser()
    if not source.is_dir():
        raise SystemExit(f"--from folder not found: {source}")
    raw_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for p in sorted(source.rglob("*")):
        if not p.is_file() or not any(rf.matches(f, p.name) for f in rf.RAW_FILES):
            continue
        dest = raw_dir / p.name
        if dest.exists() and dest.stat().st_size == p.stat().st_size:
            continue
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        if link:
            os.symlink(p.resolve(), dest)
        else:
            shutil.copy2(p, dest)
        done.append(p.name)
    return done


def _count_lines(path: Path) -> int:
    with open(path, "rb") as fh:
        return sum(1 for _ in fh)


def inspect(f: rf.RawFile, path: Path | None) -> dict:
    row = {"key": f.key, "description": f.description, "found": path is not None,
           "path": str(path) if path else None, "size_mb": None, "rows": None, "columns": None,
           "envs": None, "hybrids": None, "mismatch": [], "error": None}
    if path is None:
        return row
    row["size_mb"] = round(path.stat().st_size / 1e6, 2)
    if not f.countable:
        return row
    try:
        if f.key == "dna_numeric":
            with open(path) as fh:
                first = fh.readline()
                header = fh.readline() if first.startswith("<Numeric>") else first
            sep = "\t" if "\t" in header else ","
            row["columns"] = len(header.rstrip("\n").split(sep)) - 1   # SNPs (first column = name)
            n_header = 2 if first.startswith("<Numeric>") else 1
            row["rows"] = row["hybrids"] = _count_lines(path) - n_header
        else:
            head = pd.read_csv(path, nrows=0)
            row["columns"] = len(head.columns)
            row["rows"] = _count_lines(path) - 1
            keys = [c for c in ("Env", "Hybrid") if c in head.columns]
            if keys:
                k = pd.read_csv(path, usecols=keys, dtype=str, keep_default_na=False)
                if "Env" in keys:
                    row["envs"] = int(k["Env"].str.strip().replace("", pd.NA).nunique())
                if "Hybrid" in keys:
                    row["hybrids"] = int(k["Hybrid"].replace("", pd.NA).nunique())
    except Exception as exc:  # report unreadable files instead of crashing
        row["error"] = str(exc)
    for what in ("rows", "envs", "hybrids"):
        exp, got = getattr(f, what), row[what]
        if exp is not None and got is not None and exp != got:
            row["mismatch"].append(f"{what}: expected {exp:,}, found {got:,}")
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="source", help="folder with the downloaded files; copied into --raw-dir")
    ap.add_argument("--link", action="store_true", help="with --from: symlink instead of copying")
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    ap.add_argument("--report-file", type=Path, default=None)
    ap.add_argument("--warn-only", action="store_true", help="do not fail when a required file is missing")
    a = ap.parse_args(argv)

    if a.source:
        new = import_files(Path(a.source), a.raw_dir, a.link)
        print(f"Imported {len(new)} file(s) from {a.source} into {a.raw_dir}")
        for n in new:
            print(f"  + {n}")

    every = rf.all_raw_files(a.raw_dir)
    print(f"\nEvery file under {a.raw_dir}:")
    for p in every:
        known = [f.key for f in rf.RAW_FILES if rf.matches(f, p.name)]
        print(f"  {p.relative_to(a.raw_dir)}   -> {', '.join(known) if known else 'NOT RECOGNISED'}")
    if not every:
        print("  (empty)")

    rows = [inspect(f, rf.find(f.key, a.raw_dir)) for f in rf.RAW_FILES]
    print("\nInventory:")
    for r in rows:
        if not r["found"]:
            print(f"  [--] {r['key']:<22} MISSING ({rf.BY_KEY[r['key']].pattern})")
            continue
        bits = [f"{r['size_mb']:,.1f} MB"]
        bits += [f"{r[k]:,} {k}" for k in ("rows", "columns", "envs", "hybrids") if r[k] is not None]
        print(f"  [OK] {r['key']:<22} {Path(r['path']).name}: {', '.join(bits)}")
        if r["error"]:
            print(f"       ERROR reading: {r['error']}")
        for m in r["mismatch"]:
            print(f"       MISMATCH {m}")

    unrecognised = [p.name for p in every if not any(rf.matches(f, p.name) for f in rf.RAW_FILES)]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"raw_dir": str(a.raw_dir), "files": rows, "unrecognised": unrecognised}
    (a.out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")

    table = [{"file": r["key"], "found": "yes" if r["found"] else "MISSING",
              "name": Path(r["path"]).name if r["path"] else "", "MB": r["size_mb"] or "",
              "rows": r["rows"] if r["rows"] is not None else "", "cols": r["columns"] or "",
              "Envs": r["envs"] or "", "hybrids": r["hybrids"] or "",
              "mismatch": "; ".join(r["mismatch"]) or ""} for r in rows]
    body = md_table(table)
    if unrecognised:
        body += "\n\nFiles under data/raw/ not recognised: " + ", ".join(unrecognised)
    write_section("Raw file inventory", body, a.report_file)

    missing = [r["key"] for r in rows if not r["found"] and rf.BY_KEY[r["key"]].required]
    found = sum(r["found"] for r in rows)
    print(f"\n{found} of {len(rows)} expected files found. Manifest -> {a.out_dir / MANIFEST}")
    if missing:
        msg = f"Required file(s) missing: {', '.join(missing)}"
        if a.warn_only:
            print(f"WARNING: {msg} (continuing because of --warn-only)")
        else:
            print(f"ERROR: {msg}. Put them in {a.raw_dir} (or run with --warn-only).")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
