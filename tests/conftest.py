"""Make the repo root and the numbered step folders importable in tests."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests", ROOT / "00_raw_data", ROOT / "01_loaders", ROOT / "02_cleaners",
          ROOT / "03_mathematical_model_GXE"):
    sys.path.insert(0, str(p))
