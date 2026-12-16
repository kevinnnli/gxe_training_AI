"""Which run of each model is the current best: results/06_models.json.

Each model's script records its chosen run here (the OOF file name, the module and the params),
so Step 8 knows what to blend and final.py knows how to retrain each model for 2026.
"""
from __future__ import annotations

import datetime as dt
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.paths import RESULTS_DIR  # noqa: E402

PATH = RESULTS_DIR / "06_models.json"


def load(path: Path = PATH) -> dict:
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def record(slot: str, run_name: str, module: str, params: dict, bench: float, path: Path = PATH,
           **extra) -> None:
    reg = load(path)
    reg[slot] = {"run": run_name, "module": module, "params": params, "BENCH": round(float(bench), 4),
                 "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), **extra}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(reg, indent=1, sort_keys=True) + "\n")


def fit_function(module: str):
    return importlib.import_module(module).fit_predict
