"""Make the repo root and the numbered step folders importable in tests."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests", ROOT / "00_raw_data", ROOT / "01_loaders", ROOT / "02_cleaners",
          ROOT / "03_target", ROOT / "04_bench", ROOT / "05_features", ROOT / "06_mathematical_model_GXE",
          ROOT / "07_shrinkage", ROOT / "08_ensemble"):
    sys.path.insert(0, str(p))
