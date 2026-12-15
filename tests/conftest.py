"""Make the repo root and the numbered step folders importable in tests."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "00_data_loader", ROOT / "01_cleaner", ROOT / "02_mathematical_model_GXE"):
    sys.path.insert(0, str(p))
