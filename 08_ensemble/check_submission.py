"""Check a submission file before anyone uploads it.

    python 08_ensemble/check_submission.py outputs/submissions/sub_blend.csv

Checks: columns Env, Hybrid, Yield_Mg_ha; one row per template row, with the template's original
Env and Hybrid strings in the template's order; no missing or infinite yields; no field where
every hybrid has the same yield; yields between 1 and 25 Mg/ha. Exit code 1 if anything fails.
(The team's own check_submission.py is not in this repo; this one covers the same rules.)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import raw_files as rf  # noqa: E402
from common.paths import PROCESSED_DIR, RAW_DIR, TEMPLATE_KEYS  # noqa: E402

COLUMNS = ["Env", "Hybrid", "Yield_Mg_ha"]
Y_RANGE = (1.0, 25.0)


def template_strings(proc: Path = PROCESSED_DIR, raw: Path = RAW_DIR) -> pd.DataFrame:
    """The template's Env and Hybrid exactly as the organisers wrote them, in their order."""
    p = rf.find("template", raw)
    if p is not None:
        return pd.read_csv(p, dtype=str, keep_default_na=False)[["Env", "Hybrid"]]
    t = pd.read_parquet(Path(proc) / TEMPLATE_KEYS).sort_values("row_id")
    return t[["Env", "Hybrid"]].reset_index(drop=True)


def check(sub: pd.DataFrame, template: pd.DataFrame) -> list[str]:
    problems = []
    if list(sub.columns) != COLUMNS:
        problems.append(f"columns are {list(sub.columns)}, expected {COLUMNS}")
        return problems
    if len(sub) != len(template):
        problems.append(f"{len(sub):,} rows, the template has {len(template):,}")
    else:
        bad = (sub["Env"].astype(str).to_numpy() != template["Env"].astype(str).to_numpy()) | \
              (sub["Hybrid"].astype(str).to_numpy() != template["Hybrid"].astype(str).to_numpy())
        if bad.any():
            problems.append(f"{int(bad.sum()):,} rows differ from the template's Env/Hybrid strings or order "
                            f"(first: row {int(np.flatnonzero(bad)[0])})")
    y = pd.to_numeric(sub["Yield_Mg_ha"], errors="coerce")
    if y.isna().any() or not np.isfinite(y.fillna(0)).all():
        problems.append(f"{int(y.isna().sum() + (~np.isfinite(y.fillna(0))).sum()):,} missing / non-numeric yields")
    flat = y.groupby(sub["Env"]).std().fillna(0)
    if (flat <= 1e-9).any():
        problems.append(f"fields with every yield equal: {', '.join(flat.index[flat <= 1e-9][:5])}")
    out = (y < Y_RANGE[0]) | (y > Y_RANGE[1])
    if out.any():
        problems.append(f"{int(out.sum()):,} yields outside {Y_RANGE[0]}-{Y_RANGE[1]} Mg/ha")
    return problems


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    sub = pd.read_csv(argv[0], dtype={"Env": str, "Hybrid": str}, keep_default_na=False,
                      na_values={"Yield_Mg_ha": ["", "NA", "NaN"]})
    problems = check(sub, template_strings())
    if problems:
        print("SUBMISSION CHECK FAILED:\n  - " + "\n  - ".join(problems))
        return 1
    print(f"Submission check passed: {len(sub):,} rows, {sub['Env'].nunique()} fields.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
