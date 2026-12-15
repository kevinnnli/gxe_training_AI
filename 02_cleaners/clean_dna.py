"""STEP 2b - DNA cleaner: a clean, standardised hybrid x SNP matrix whose names match the yields.

    python 02_cleaners/clean_dna.py [--raw-dir ...] [--out-dir ...]

  1. load with load_dna()
  2. canonicalise names (A/B == B/A); on a collision keep the first row, report whether the
     colliding rows had the same genotypes
  3. SNP QC: drop > 20% missing, minor-allele frequency < 0.01, near-zero variance (std < 1e-3)
  4. hybrid QC: flag (not drop) hybrids with > 20% missing SNPs
  5. fill missing values with the SNP mean
  6. save the 0/0.5/1 version and a standardised version (each SNP mean 0, sd 1)
Using every hybrid (2026 ones included) for SNP means/sds is allowed: DNA only, no yields.

Outputs (data/processed/): dna_raw01.parquet, dna_std.parquet, dna_snp_info.parquet
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.keys import canonical_hybrid  # noqa: E402
from common.paths import (DNA_RAW01, DNA_SNP_INFO, DNA_STD, PROCESSED_DIR, RAW_DIR,  # noqa: E402
                          TEMPLATE_KEYS, YIELD_CLEAN, add_step_folder)
from common.report import write_section  # noqa: E402

add_step_folder("01_loaders")
import loaders as L  # noqa: E402

MAX_SNP_MISSING = 0.20
MIN_MAF = 0.01
MIN_STD = 1e-3
MAX_HYBRID_MISSING = 0.20


def canonicalise(g: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    canon = pd.Index([canonical_hybrid(h) for h in g.index], name="Hybrid_canon")
    dup = canon.duplicated(keep="first")
    info = {"collisions": int(dup.sum()), "identical": 0, "different": 0, "examples": []}
    if dup.any():
        X = g.to_numpy()
        first_pos = {}
        for i, c in enumerate(canon):
            first_pos.setdefault(c, i)
        for i in np.flatnonzero(dup):
            a, b = X[first_pos[canon[i]]], X[i]
            both = ~np.isnan(a) & ~np.isnan(b)
            same = bool(np.allclose(a[both], b[both]))
            info["identical" if same else "different"] += 1
            if len(info["examples"]) < 5:
                agree = float((a[both] == b[both]).mean()) if both.any() else float("nan")
                info["examples"].append(f"{g.index[first_pos[canon[i]]]} / {g.index[i]} "
                                        f"(agree on {agree:.1%} of SNPs)")
    out = g[~dup].copy()
    out.index = canon[~dup]
    return out, info


def snp_qc(g: pd.DataFrame) -> pd.DataFrame:
    """One row per SNP: missing %, MAF, std and why it was dropped (filters applied in order)."""
    X = g.to_numpy(dtype=np.float64)
    miss = np.isnan(X).mean(axis=0)
    with warnings.catch_warnings():          # all-missing SNPs give NaN (and are dropped anyway)
        warnings.simplefilter("ignore", RuntimeWarning)
        p = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
    maf = np.minimum(p, 1 - p)
    reason = np.where(miss > MAX_SNP_MISSING, "missing > 20%",
                      np.where(maf < MIN_MAF, "MAF < 0.01",
                               np.where(std < MIN_STD, "std < 1e-3", "")))
    return pd.DataFrame({"snp": g.columns, "missing_pct": 100 * miss, "maf": maf, "std": std,
                         "kept": reason == "", "drop_reason": reason})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    ap.add_argument("--report-file", type=Path, default=None)
    a = ap.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    raw = L.load_dna(a.raw_dir)
    g, coll = canonicalise(raw)
    info = snp_qc(g)
    kept = info.loc[info.kept, "snp"].tolist()
    g = g[kept]

    hyb_miss = g.isna().mean(axis=1)
    flagged = hyb_miss[hyb_miss > MAX_HYBRID_MISSING].sort_values(ascending=False)

    X = g.to_numpy(dtype=np.float64)
    mean = np.nanmean(X, axis=0)
    X = np.where(np.isnan(X), mean, X)
    std = X.std(axis=0)
    raw01 = pd.DataFrame(X.astype(np.float32), index=g.index, columns=kept)
    stdz = pd.DataFrame(((X - mean) / std).astype(np.float32), index=g.index, columns=kept)
    raw01.to_parquet(a.out_dir / DNA_RAW01)
    stdz.to_parquet(a.out_dir / DNA_STD)
    info.to_parquet(a.out_dir / DNA_SNP_INFO, index=False)

    # Coverage
    cover = []
    yc_path, tk_path = a.out_dir / YIELD_CLEAN, a.out_dir / TEMPLATE_KEYS
    if yc_path.exists():
        yc = pd.read_parquet(yc_path, columns=["Env", "Hybrid_canon"])
        has = yc["Hybrid_canon"].isin(raw01.index)
        top = yc.loc[~has, "Hybrid_canon"].value_counts().head(20)
        cover.append(f"- yield_clean rows with DNA: {has.mean():.1%} ({(~has).sum():,} rows without, "
                     f"{yc.loc[~has, 'Hybrid_canon'].nunique():,} hybrids)")
        cover.append("- Most common trait hybrids WITHOUT DNA (rows): "
                     + ", ".join(f"{h} ({n})" for h, n in top.items()))
    else:
        cover.append("- yield_clean.parquet not found (run clean_yield.py first for this check)")
    if tk_path.exists():
        tk = pd.read_parquet(tk_path, columns=["Hybrid_canon"])
        has_t = tk["Hybrid_canon"].isin(raw01.index)
        cover.append(f"- template rows with DNA: {has_t.mean():.1%} ({(~has_t).sum()} rows without)")
    else:
        cover.append("- template_keys.parquet not found: template coverage not checked")

    counts = info["drop_reason"].value_counts()
    print(f"Loaded {raw.shape[0]:,} hybrids x {raw.shape[1]:,} SNPs ({np.isnan(raw.to_numpy()).mean():.1%} missing)")
    print(f"Canonical names: {coll['collisions']} collisions ({coll['identical']} identical genotypes, "
          f"{coll['different']} different) -> {g.shape[0]:,} hybrids")
    for r in ("missing > 20%", "MAF < 0.01", "std < 1e-3"):
        print(f"  SNPs dropped, {r}: {int(counts.get(r, 0))}")
    print(f"Kept {len(kept):,} SNPs. Hybrids with > 20% missing (flagged, kept): {len(flagged)}")
    print("\n".join(cover))

    body = "\n".join([
        f"Loaded {raw.shape[0]:,} hybrids x {raw.shape[1]:,} SNPs, "
        f"{np.isnan(raw.to_numpy()).mean():.1%} missing. " + " ".join(raw.attrs.get("notes", [])),
        "",
        f"- Canonical names: {coll['collisions']} rows collided with an earlier row (first kept); "
        f"{coll['identical']} had identical genotypes, {coll['different']} differed."
        + (f" Examples: {'; '.join(coll['examples'])}." if coll["examples"] else ""),
        f"- SNP QC (in order): missing > 20%: {int(counts.get('missing > 20%', 0))}; "
        f"MAF < 0.01: {int(counts.get('MAF < 0.01', 0))}; std < 1e-3: {int(counts.get('std < 1e-3', 0))}.",
        f"- Hybrids with > 20% missing SNPs (flagged, kept): {len(flagged)}"
        + (f" (worst: {', '.join(f'{h} {v:.0%}' for h, v in flagged.head(5).items())})" if len(flagged) else "")
        + ".",
        f"- Missing values filled with the SNP mean: {int(np.isnan(g.to_numpy()).sum()):,}.",
        f"- Result: `dna_raw01.parquet` and `dna_std.parquet`, {raw01.shape[0]:,} hybrids x {raw01.shape[1]:,} SNPs.",
        "",
        "Coverage:", *cover,
    ])
    write_section("DNA cleaning (step 2b)", body, a.report_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
