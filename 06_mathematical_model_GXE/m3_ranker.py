"""STEP 6 / M3 - G×E ranker (PyTorch), trained on the competition score itself.

    python 06_mathematical_model_GXE/m3_ranker.py              # base: k = 8, with x_rel, with MSE
    python 06_mathematical_model_GXE/m3_ranker.py --variants   # k 4/8/16, without x_rel, without MSE

    s(e, h) = a(h) + <u(h), v(e)> + w . x_rel(e, h)
      a(h) = MLP(g_h) -> 1     general strength of the hybrid (DNA features)
      u(h) = MLP(g_h) -> k     the hybrid's DNA "profile"
      v(e) = MLP(f_e) -> k     the farm's "profile" (5b farm features)
      x_rel = 5c *_rel features (the hybrid's own flowering conditions vs its field's average)

Loss on a batch of WHOLE fields (8 fields, up to 256 hybrids each):
    mean over fields of (1 - Pearson(s, target)) weighted by the step-3 Env weight
    + 0.1 * MSE(s, target),   AdamW lr 1e-3, weight decay 1e-4.
Early stopping on the inner-valid year (latest even training year) mean within-field r, patience
8, at most 60 epochs; then a refit on all training years for that many epochs. 5 seeds; prediction
= mean of the seeds' within-field z-scores. Without farm features the <u, v> term is left out;
without flowering features the x_rel term is left out (the report says so).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcommon as MC  # noqa: E402
import registry  # noqa: E402
from mcommon import R  # noqa: E402

NAME = "m3_ranker"
VERSION = "m3-1"
BASE = {"k": 8, "x_rel": True, "mse": 0.1}
HIDDEN, DROPOUT = 64, 0.2
LR, WD = 1e-3, 1e-4
MAX_EPOCHS, PATIENCE = 60, 8
ENVS_PER_BATCH, MAX_PER_ENV = 8, 256
EPS = 1e-6
THREADS = 1                      # tiny layers: one thread is faster
MIN_TRAIN_ROWS = 200
INFO: dict = {}


# ------------------------------------------------------------------------------------------
# inputs
# ------------------------------------------------------------------------------------------
def input_columns(groups_of: dict, tr: pd.DataFrame, use_xrel: bool) -> dict:
    num = lambda c: pd.api.types.is_numeric_dtype(tr[c])  # noqa: E731
    g = [c for c, b in groups_of.items() if b == "dna" and num(c)]
    f = [c for c, b in groups_of.items() if b == "farm" and num(c)]
    x = [c for c, b in groups_of.items() if b == "flowering" and c.endswith("_rel") and num(c)] if use_xrel else []
    return {"g": g, "f": f, "x": x}


class Scaler:
    """Standardise on the fold's training rows. g, x: NaN -> 0 (the mean). f: one row per field,
    NaN -> the median over training fields, then standardised over training fields."""

    def __init__(self, tr: pd.DataFrame, cols: dict):
        self.cols = cols
        self.mu = {k: tr[v].mean().fillna(0.0) for k, v in cols.items() if k != "f"}
        self.sd = {k: tr[v].std().replace(0, 1).fillna(1.0) for k, v in cols.items() if k != "f"}
        if cols["f"]:
            env = tr.groupby("Env")[cols["f"]].first()
            self.f_med = env.median().fillna(0.0)
            envf = env.fillna(self.f_med)
            self.f_mu, self.f_sd = envf.mean(), envf.std().replace(0, 1).fillna(1.0)

    def transform(self, d: pd.DataFrame) -> dict:
        out = {}
        for k in ("g", "x"):
            c = self.cols[k]
            out[k] = (((d[c] - self.mu[k]) / self.sd[k]).fillna(0.0).to_numpy(np.float32) if c
                      else np.zeros((len(d), 0), np.float32))
        c = self.cols["f"]
        out["f"] = (((d[c].fillna(self.f_med) - self.f_mu) / self.f_sd).fillna(0.0).to_numpy(np.float32) if c
                    else np.zeros((len(d), 0), np.float32))
        return out


def _mlp(d_in: int, d_out: int) -> nn.Module:
    return nn.Sequential(nn.Linear(d_in, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(HIDDEN, d_out))


class Ranker(nn.Module):
    def __init__(self, dg: int, df: int, dx: int, k: int):
        super().__init__()
        self.a = _mlp(dg, 1)
        self.u = _mlp(dg, k) if df else None
        self.v = _mlp(df, k) if df else None
        self.w = nn.Linear(dx, 1, bias=False) if dx else None

    def forward(self, g, f, x):
        s = self.a(g).squeeze(-1)
        if self.u is not None:
            s = s + (self.u(g) * self.v(f)).sum(-1)
        if self.w is not None:
            s = s + self.w(x).squeeze(-1)
        return s


def pearson_loss(s, y, env_idx, n_env, env_w):
    """Weighted mean over the batch's fields of (1 - Pearson), centred vectors, eps 1e-6."""
    ones = torch.ones_like(s)
    cnt = torch.zeros(n_env).index_add_(0, env_idx, ones)
    ms = torch.zeros(n_env).index_add_(0, env_idx, s) / cnt
    my = torch.zeros(n_env).index_add_(0, env_idx, y) / cnt
    a, b = s - ms[env_idx], y - my[env_idx]
    num = torch.zeros(n_env).index_add_(0, env_idx, a * b)
    den = torch.sqrt(torch.zeros(n_env).index_add_(0, env_idx, a * a)
                     * torch.zeros(n_env).index_add_(0, env_idx, b * b)) + EPS
    r = num / den
    return ((1 - r) * env_w).sum() / env_w.sum()


def batches(env_rows: list[np.ndarray], rng: np.random.Generator):
    """One epoch: fields in random order, 8 per batch; each field contributes up to 256 of its rows."""
    order = rng.permutation(len(env_rows))
    for i in range(0, len(order), ENVS_PER_BATCH):
        envs = order[i:i + ENVS_PER_BATCH]
        parts = []
        for j, e in enumerate(envs):
            rows = env_rows[e]
            if len(rows) > MAX_PER_ENV:
                rows = rng.choice(rows, MAX_PER_ENV, replace=False)
            parts.append((rows, np.full(len(rows), j)))
        yield envs, np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def _tensors(X: dict, rows=None):
    sel = (lambda a: a) if rows is None else (lambda a: a[rows])
    return tuple(torch.from_numpy(np.ascontiguousarray(sel(X[k]))) for k in ("g", "f", "x"))


def train_one(X: dict, y: np.ndarray, env: np.ndarray, env_w: pd.Series, seed: int, cfg: dict,
              epochs: int, valid: tuple | None = None) -> tuple[nn.Module, dict]:
    """Train for up to `epochs` epochs; with `valid` (X, y, env), stop early on its mean field r."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    codes, names = pd.factorize(env)
    env_rows = [np.flatnonzero(codes == i) for i in range(len(names))]
    w_env = torch.tensor(env_w.reindex(names).fillna(1.0).to_numpy(np.float32))
    model = Ranker(X["g"].shape[1], X["f"].shape[1], X["x"].shape[1], cfg["k"])
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    yt = torch.from_numpy(y.astype(np.float32))
    hist = {"loss": [], "valid_r": [], "batch_envs": []}
    best_r, best_state, best_ep, bad = -np.inf, None, 0, 0
    if valid is not None:
        Xv, yv, envv = valid
        gv = MC.env_r_groups(envv)
        tv = _tensors(Xv)
    for ep in range(epochs):
        model.train()
        losses = []
        for envs, rows, local in batches(env_rows, rng):
            if ep == 0 and len(hist["batch_envs"]) < 3:
                hist["batch_envs"].append((names[envs].tolist(), codes[rows].tolist()))
            g, f, x = _tensors(X, rows)
            s = model(g, f, x)
            yy = yt[rows]
            loss = pearson_loss(s, yy, torch.from_numpy(local), len(envs), w_env[envs])
            if cfg["mse"]:
                loss = loss + cfg["mse"] * torch.mean((s - yy) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        hist["loss"].append(float(np.mean(losses)))
        if valid is not None:
            model.eval()
            with torch.no_grad():
                r = MC.mean_env_r(yv, model(*tv).numpy(), gv)
            hist["valid_r"].append(r)
            if r > best_r + 1e-6:
                best_r, best_ep, bad = r, ep + 1, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if valid is not None and best_state is not None:
        model.load_state_dict(best_state)
        hist["best_epoch"], hist["best_valid_r"] = best_ep, best_r
    return model, hist


def fit(train_df: pd.DataFrame, test_df: pd.DataFrame, ctx: dict) -> tuple[np.ndarray, dict]:
    p = ctx.get("params", {})
    cfg = {**BASE, **{k: p[k] for k in BASE if k in p}}
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    tr, te, groups_of = MC.fold_features(train_df, test_df, ctx)
    tgt = MC.target(train_df, ctx)
    keep = tgt["keep"].to_numpy()
    if keep.sum() < MIN_TRAIN_ROWS:
        fb = te["dna_gauss"] if "dna_gauss" in te.columns else pd.Series(0.0, index=te.index)
        return fb.fillna(0.0).to_numpy(float), {"fallback": True}
    cols = input_columns(groups_of, tr, cfg["x_rel"])
    trk = tr[keep].reset_index(drop=True)
    sc = Scaler(trk, cols)
    X = sc.transform(trk)
    Xte = sc.transform(te)
    y = tgt["target"].to_numpy(float)[keep]
    env = train_df["Env"].to_numpy()[keep]
    env_w = pd.Series(tgt["weight"].to_numpy(float)[keep]).groupby(env).mean()
    year = train_df["Year"].astype(int).to_numpy()[keep]
    vy = MC.inner_valid_year(year)
    preds, hists = [], []
    for s in p.get("seeds", MC.SEEDS):
        epochs = int(p.get("max_epochs", MAX_EPOCHS))
        if vy is not None:
            va = year == vy
            sub = {k: v[~va] for k, v in X.items()}
            _, h = train_one(sub, y[~va], env[~va], env_w, s, cfg, epochs,
                             valid=({k: v[va] for k, v in X.items()}, y[va], env[va]))
            epochs = max(1, h.get("best_epoch", epochs))
        else:
            h = {}
        model, h2 = train_one(X, y, env, env_w, s, cfg, epochs)
        model.eval()
        with torch.no_grad():
            preds.append(model(*_tensors(Xte)).numpy().astype(float))
        hists.append({**h, "refit_epochs": epochs, "refit_loss": h2["loss"], "batch_envs": h.get("batch_envs")})
    info = {"cfg": cfg, "inputs": {k: len(v) for k, v in cols.items()}, "valid_year": vy, "history": hists}
    return MC.seed_average(preds, test_df["Env"].to_numpy()), info


def fit_predict(train_df: pd.DataFrame, test_df: pd.DataFrame, ctx: dict) -> np.ndarray:
    pred, info = fit(train_df, test_df, ctx)
    INFO[ctx["fold"]] = info
    return pred


def run_name(cfg: dict) -> str:
    return f"{NAME}_k{cfg['k']}" + ("" if cfg["x_rel"] else "_noxrel") + ("" if cfg["mse"] else "_nomse")


def bench(cfg: dict, ctx, yc, compare_to=None, notes="", log=True, **kw) -> dict:
    INFO.clear()
    params = {**cfg, "version": VERSION, **kw.pop("params", {})}
    res = R.run_bench(fit_predict, kw.pop("name", None) or run_name(cfg), params, compare_to=compare_to,
                      notes=notes, ctx=ctx, yc=yc, log=log, **kw)
    res["info"] = dict(INFO)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", action="store_true")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args(argv)
    ctx = R.load_ctx()
    yc = pd.read_parquet(Path(ctx["proc_dir"]) / R.YIELD_CLEAN)
    reg = registry.load()
    best_other = reg.get("m2", reg.get("m1", {})).get("run")
    base = bench(BASE, ctx, yc, compare_to=best_other, notes="M3 base", log=not a.no_log)
    inp = next(iter(base["info"].values()))["inputs"]
    if not inp["f"]:
        print("M3: no farm features yet, so the <u(h), v(e)> term is off (k has no effect)")
    if not inp["x"]:
        print("M3: no flowering features yet, so the x_rel term is off")
    best = base
    if a.variants:
        variants = []
        if inp["f"]:
            variants += [{**BASE, "k": 4}, {**BASE, "k": 16}]
        if inp["x"]:
            variants.append({**BASE, "x_rel": False})
        variants.append({**BASE, "mse": 0.0})
        for v in variants:
            r = bench(v, ctx, yc, compare_to=base["name"], notes="M3 variant", log=not a.no_log)
            if r["compare"].get("kept") and r["BENCH"] > best["BENCH"]:
                best = r
    cfg = {k: best["params"][k] for k in BASE}
    registry.record("m3", best["name"], "m3_ranker", {**cfg, "version": VERSION}, best["BENCH"])
    MC.predict_2026(fit_predict, best["name"], {**cfg, "version": VERSION}, ctx, yc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
