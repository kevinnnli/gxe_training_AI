"""Pieces shared by the Step-6 models (M1-M4), Step 7 (shrinkage) and Step 8 (ensemble).

Every model is a plain function  fit_predict(train_df, test_df, ctx) -> one score per test row,
run on the bench (04_bench/run.py) and, for the submission, on all 2014-2025 rows -> the template.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.paths import OUTPUTS_DIR, PROCESSED_DIR, YIELD_CLEAN, add_step_folder  # noqa: E402

add_step_folder("03_target")
add_step_folder("04_bench")
add_step_folder("05_features")
import build as B  # noqa: E402
import run as R  # noqa: E402
import targets as T  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)
PRED_DIR = OUTPUTS_DIR / "preds_2026"
MIN_ENV_ROWS = 10
_TABLES: dict = {}


# ------------------------------------------------------------------------------------------
# within-Env helpers
# ------------------------------------------------------------------------------------------
def env_z(scores, env_ids) -> np.ndarray:
    """z-score inside each Env (an Env with no spread gets 0)."""
    s = pd.Series(np.asarray(scores, float))
    g = s.groupby(np.asarray(env_ids), sort=False)
    sd = g.transform("std", ddof=0).replace(0, np.nan)
    return ((s - g.transform("mean")) / sd).fillna(0.0).to_numpy()


def seed_average(preds: list, env_ids) -> np.ndarray:
    """Overall rule 3: mean over seeds of each seed's within-Env z-scored prediction."""
    return np.mean([env_z(p, env_ids) for p in preds], axis=0)


def env_r_groups(env_ids, min_n: int = MIN_ENV_ROWS) -> list[np.ndarray]:
    """Row positions of each Env with >= min_n rows (for fast repeated within-Env r)."""
    codes = pd.factorize(np.asarray(env_ids))[0]
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    return [g for g in np.split(order, bounds) if len(g) >= min_n]


def mean_env_r(y: np.ndarray, pred: np.ndarray, groups: list[np.ndarray]) -> float:
    rs = []
    for g in groups:
        a, b = y[g] - y[g].mean(), pred[g] - pred[g].mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        if den > 1e-12:
            rs.append((a * b).sum() / den)
    return float(np.mean(rs)) if rs else 0.0


# ------------------------------------------------------------------------------------------
# inner validation (spec 6, "Inner validation")
# ------------------------------------------------------------------------------------------
def inner_valid_year(years) -> int | None:
    """The latest EVEN year among the fold's training years (N2024 -> 2022); None if that would
    leave nothing to train on."""
    ys = sorted(set(int(y) for y in years))
    even = [y for y in ys if y % 2 == 0]
    if not even or len(ys) < 2:
        return None
    v = even[-1]
    return v if any(y != v for y in ys) else None


# ------------------------------------------------------------------------------------------
# step-5 feature tables
# ------------------------------------------------------------------------------------------
def feat_dir(ctx: dict) -> Path:
    return Path(ctx.get("feat_dir") or Path(ctx.get("proc_dir", PROCESSED_DIR)) / "features")


def feature_table(fold: str, folder: Path) -> pd.DataFrame:
    p = Path(folder) / f"{fold}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: run 05_features/build.py first")
    key = (str(p), p.stat().st_mtime_ns)
    if key not in _TABLES:
        _TABLES.clear()
        _TABLES[key] = pd.read_parquet(p)
    return _TABLES[key]


def rows_for(df: pd.DataFrame, tab: pd.DataFrame, fold: str, what: str) -> pd.DataFrame:
    """The feature rows of df's (Env, Hybrid_canon), in df's order; refuse a stale table."""
    keys = df[["Env", "Hybrid_canon"]].reset_index(drop=True)
    m = keys.merge(tab, on=["Env", "Hybrid_canon"], how="left", validate="one_to_one", indicator=True)
    if len(tab) != len(df) or not (m["_merge"] == "both").all():
        raise RuntimeError(f"{fold}: the feature table's {what} rows do not match this fold "
                           f"({len(tab):,} vs {len(df):,}). Rebuild: python 05_features/build.py")
    return m.drop(columns="_merge")


def fold_features(train_df: pd.DataFrame, test_df: pd.DataFrame, ctx: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(train feature rows, test feature rows, column -> builder) for ctx['fold']."""
    fold = ctx["fold"]
    table = feature_table(fold, feat_dir(ctx))
    tr = rows_for(train_df, table[table["role"] == "train"], fold, "train")
    te = rows_for(test_df, table[table["role"] == "test"], fold, "test")
    return tr, te, B.feature_groups(table.columns)


def target(train_df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    p = ctx.get("params", {})
    return T.make_target(train_df, p.get("target", T.DEFAULT_KIND), p.get("weighting", T.DEFAULT_WEIGHTING),
                         ctx.get("env_trial_info"))


def twin_env_weight(fold: str, train_envs, test_envs, ctx: dict, clip=(0.2, 3.0)) -> pd.Series:
    """Spec M2: a training Env's twin weight = its mean similarity to the fold's test Envs,
    rescaled to mean 1 over the training Envs, clipped. All 1 when there is no twins file."""
    envs = pd.Index(pd.unique(np.asarray(train_envs)))
    p = feat_dir(ctx) / "twins" / f"{fold}.parquet"
    if not p.exists():
        return pd.Series(1.0, index=envs)
    t = pd.read_parquet(p)
    t = t[t["test_env"].isin(set(np.asarray(test_envs)))]
    w = t.groupby("train_env")["similarity"].mean().reindex(envs).fillna(0.0)
    w = w / w.mean() if w.mean() > 0 else pd.Series(1.0, index=envs)
    return w.clip(*clip)


# ------------------------------------------------------------------------------------------
# 2026 predictions (spec 6, overall rule 5)
# ------------------------------------------------------------------------------------------
def predict_2026(fit_predict, name: str, params: dict | None = None, ctx: dict | None = None,
                 yc: pd.DataFrame | None = None, out_dir: Path = PRED_DIR) -> pd.DataFrame | None:
    """Train on every 2014-2025 row (F2026 features), predict the template.
    Writes outputs/preds_2026/<name>.parquet: row_id, Env, Hybrid_canon, score (no NaN)."""
    ctx = ctx if ctx is not None else R.load_ctx()
    tmpl = ctx.get("template_keys")
    if tmpl is None:
        print(f"{name}: predict_2026 skipped (template_keys.parquet not found: add the submission template)")
        return None
    yc = yc if yc is not None else pd.read_parquet(Path(ctx["proc_dir"]) / YIELD_CLEAN)
    test = B.template_test(tmpl)
    test_df = test[[c for c in R.TEST_COLS if c in test.columns]].copy()
    pred = np.asarray(fit_predict(yc.copy(), test_df, {**ctx, "fold": "F2026", "params": dict(params or {})}), float)
    scores = pd.DataFrame({"Env": test_df["Env"].to_numpy(), "Hybrid_canon": test_df["Hybrid_canon"].to_numpy(),
                           "score": np.nan_to_num(pred, nan=0.0)})
    out = (tmpl[["row_id", "Env", "Hybrid_canon"]].assign(Env_key=tmpl["Env"].str.strip())
           .merge(scores.rename(columns={"Env": "Env_key"}), on=["Env_key", "Hybrid_canon"], how="left")
           .drop(columns="Env_key"))
    out["score"] = out["score"].fillna(0.0)
    assert len(out) == len(tmpl) and out["row_id"].is_unique
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / f"{name}.parquet", index=False)
    print(f"{name}: 2026 predictions for {len(out):,} template rows -> {out_dir / (name + '.parquet')}")
    return out
