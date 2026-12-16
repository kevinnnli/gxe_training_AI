"""STEP 4 - Test-bench folds: practice exams that look like 2026.

Why: odd years mostly RE-TEST last year's hybrids, so a plain "train on earlier years" exam on
an odd year is far too easy. 2026 is mostly new crosses of known parents.

  main   A. natural  N2018 N2020 N2022 N2024   train = all rows with Year < test year
         B. masked   M2019 M2021 M2023 M2025   train = Year < test year, minus hidden hybrids and
                                               every hybrid of hidden parents, so the test rows'
                                               novelty mix is close to 2026's. Hybrids whose two
                                               parents stay in training are hidden first, else
                                               "both parents seen" (55% in 2026) can't be reached
  newloc C. NL2024_k test = 2024 rows at the 2026 locations that have history (+1 random one);
                     ALL rows of those locations are removed from training (diagnostic only).
                     Locations go in groups of <= 5, one sub-fold per group
  legacy    N2018..N2024 + L2019..L2025: the prototype's "hide 75% of test hybrids" folds, kept
            only to check the bench reproduces the prototype (Gaussian DNA ~0.246)

Each fold's hidden lists are saved to outputs/bench/folds/<fold>.json, so every model sees the
same exam. Deterministic: seed 42, sorted lists before every random draw.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.keys import UNKNOWN  # noqa: E402
from common.novelty import CATEGORIES, SHARE_2026, classify_novelty, mix, training_sets  # noqa: E402
from common.paths import OUTPUTS_DIR  # noqa: E402

SEED = 42
NATURAL = (2018, 2020, 2022, 2024)
MASKED = (2019, 2021, 2023, 2025)
NEWLOC_YEAR = 2024
NEWLOC_GROUP = 5
HIDE_SEEN_TARGET = 0.80      # share of test rows that must stop being "seen"
TOL = 0.05                   # +- 5 points on every novelty share
LEGACY_HIDE = 0.75
FOLD_DIR = OUTPUTS_DIR / "bench" / "folds"


@dataclass
class Fold:
    name: str
    kind: str                       # natural / masked / newloc / legacy
    test_year: int
    hidden_hybrids: list = field(default_factory=list)
    hidden_parents: list = field(default_factory=list)
    hidden_locations: list = field(default_factory=list)
    mix: dict = field(default_factory=dict)
    note: str = ""
    data_sig: str = ""              # which yield_clean / template the fold was drawn from

    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(train rows, test rows) of yield_clean for this fold."""
        year = df["Year"].astype(int)
        test = df[year == self.test_year]
        train = df[year < self.test_year]
        if self.hidden_locations:
            test = test[test["Location"].isin(self.hidden_locations)]
            train = train[~train["Location"].isin(self.hidden_locations)]
        if self.hidden_hybrids:
            train = train[~train["Hybrid_canon"].isin(set(self.hidden_hybrids))]
        if self.hidden_parents:
            hp = set(self.hidden_parents)
            train = train[~(train["Parent1"].isin(hp) | train["Parent2"].isin(hp))]
        return train, test

    def save(self, folder: Path = FOLD_DIR) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{self.name}.json").write_text(json.dumps(self.__dict__, indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "Fold":
        return cls(**json.loads(Path(path).read_text()))


def _distance(m: dict) -> float:
    return sum(abs(m[c] - SHARE_2026[c]) for c in CATEGORIES)


def masked_fold(df: pd.DataFrame, year: int, rng: np.random.Generator) -> Fold:
    """Hide hybrids, then parents, until the test rows' novelty mix is close to 2026's.

    Works on unique hybrids (weighted by their number of test rows), so each try is fast."""
    yr = df["Year"].astype(int)
    test = df[yr == year]
    base_h = (df.loc[yr < year, ["Hybrid_canon", "Parent1", "Parent2"]]
              .drop_duplicates("Hybrid_canon").sort_values("Hybrid_canon").reset_index(drop=True))
    test_h = (test.groupby("Hybrid_canon").agg(Parent1=("Parent1", "first"), Parent2=("Parent2", "first"),
                                               n=("Env", "size")).sort_index().reset_index())
    w = test_h["n"].to_numpy(float) / test_h["n"].sum()

    # integer codes so each try is a few numpy operations
    par_codes, par_names = pd.factorize(pd.concat([base_h["Parent1"], base_h["Parent2"],
                                                   test_h["Parent1"], test_h["Parent2"]]).to_numpy(object))
    nb, nt = len(base_h), len(test_h)
    bp1, bp2 = par_codes[:nb], par_codes[nb:2 * nb]
    tp1, tp2 = par_codes[2 * nb:2 * nb + nt], par_codes[2 * nb + nt:]
    unknown = np.array([n == UNKNOWN for n in par_names])
    code_of = {n: i for i, n in enumerate(par_names)}
    base_pos = {h: i for i, h in enumerate(base_h["Hybrid_canon"])}
    t_base = np.array([base_pos.get(h, -1) for h in test_h["Hybrid_canon"]])

    def current(hh: set, hp: set) -> dict:
        keep = np.ones(nb, bool)
        idx = [base_pos[h] for h in hh if h in base_pos]
        keep[idx] = False
        if hp:
            hid = np.zeros(len(par_names), bool)
            hid[[code_of[p] for p in hp]] = True
            keep &= ~(hid[bp1] | hid[bp2])
        present = np.bincount(np.r_[bp1[keep], bp2[keep]], minlength=len(par_names)) > 0
        present &= ~unknown
        seen = (t_base >= 0) & keep[np.maximum(t_base, 0)]
        n_par = present[tp1].astype(int) + present[tp2].astype(int)
        lab = np.select([seen, n_par == 2, n_par == 1], ["seen", "both", "one"], "none")
        return {c: float(w[lab == c].sum()) for c in CATEGORIES}

    # 1-2. hide random test hybrids until >= 80% of test rows are no longer "seen".
    # Hybrids whose two parents also appear in OTHER training hybrids go first (random order
    # inside each group): hiding them makes "both parents seen" rows, which 2026 is full of.
    base_set = set(base_pos)
    counts = test_h.set_index("Hybrid_canon")["n"]
    par_n = pd.Series(np.bincount(np.r_[bp1, bp2], minlength=len(par_names)), index=par_names)
    own = (t_base >= 0).astype(int)                     # the hybrid itself counts once per parent
    both_ok = ((par_n.to_numpy()[tp1] - own > 0) & (par_n.to_numpy()[tp2] - own > 0)
               & ~unknown[tp1] & ~unknown[tp2])
    perm = rng.permutation(nt)
    rank = np.empty(nt, int)
    rank[perm] = np.arange(nt)
    order = list(counts.index[np.lexsort((rank, ~both_ok))])
    hidden, not_seen = [], int(counts[t_base < 0].sum())
    for h in order:
        if not_seen >= HIDE_SEEN_TARGET * len(test):
            break
        if h in base_set:
            hidden.append(h)
            not_seen += int(counts[h])
    hh, hp = set(hidden), set()
    m = current(hh, hp)

    # 3. hide parents (never the two most common testers) to make "one" / "none" rows
    testers = df.loc[yr < year, "Parent2_orig"].value_counts()
    protected = set(testers.index[:2])
    cand = sorted((set(test_h["Parent1"]) | set(test_h["Parent2"])) - protected - {UNKNOWN})
    cand = [cand[i] for i in rng.permutation(len(cand))]
    for p in cand:
        if all(abs(m[c] - SHARE_2026[c]) <= TOL for c in CATEGORIES):
            break
        trial = current(hh, hp | {p})
        if _distance(trial) < _distance(m):
            hp.add(p)
            m = trial
    reached = all(abs(m[c] - SHARE_2026[c]) <= TOL for c in CATEGORIES)
    note = "" if reached else "closest mix reached; " + ", ".join(
        f"{c} {m[c]:.0%} (target {SHARE_2026[c]:.0%})" for c in CATEGORIES if abs(m[c] - SHARE_2026[c]) > TOL)
    return Fold(f"M{year}", "masked", year, sorted(hh), sorted(hp), [], m, note)


def newloc_folds(df: pd.DataFrame, template: pd.DataFrame | None, rng: np.random.Generator) -> list[Fold]:
    """Test 2024 at locations whose whole history is removed from training (like SDH2_2026).
    Locations are split into groups of <= NEWLOC_GROUP, one sub-fold per group, so each training
    set only loses a few locations."""
    yr = df["Year"].astype(int)
    test_locs = set(df.loc[yr == NEWLOC_YEAR, "Location"])
    hist_locs = set(df.loc[yr < NEWLOC_YEAR, "Location"])
    if template is not None:
        locs = sorted(set(template["Location"]) & test_locs & hist_locs)
        note = "2026 template locations with history"
    else:
        locs = sorted(test_locs & hist_locs)
        note = "template not found: every 2024 location with history"
    others = sorted((test_locs & hist_locs) - set(locs))
    if others:
        locs.append(others[rng.integers(len(others))])
        note += " + 1 random location"
    locs = [locs[i] for i in rng.permutation(len(locs))]
    groups = [sorted(locs[i:i + NEWLOC_GROUP]) for i in range(0, len(locs), NEWLOC_GROUP)]
    out = []
    for k, g in enumerate(groups, start=1):
        f = Fold(f"NL{NEWLOC_YEAR}_{k}", "newloc", NEWLOC_YEAR, hidden_locations=g, note=note)
        tr, te = f.split(df)
        f.mix = mix(classify_novelty(tr, te))
        out.append(f)
    return out


def make_folds(df: pd.DataFrame, which: str = "main", template: pd.DataFrame | None = None,
               save: bool = True, folder: Path = FOLD_DIR) -> list[Fold]:
    """which = main (8 folds) | newloc | legacy (8 folds)."""
    years = set(df["Year"].astype(int))
    folds: list[Fold] = []
    if which in ("main", "legacy"):
        for y in NATURAL:
            if y in years:
                f = Fold(f"N{y}", "natural", y)
                tr, te = f.split(df)
                f.mix = mix(classify_novelty(tr, te))
                folds.append(f)
    rng = np.random.default_rng(SEED)
    if which == "main":
        folds += [masked_fold(df, y, rng) for y in MASKED if y in years]
    elif which == "legacy":
        for y in MASKED:
            if y not in years:
                continue
            te = df[df["Year"].astype(int) == y]
            hyb = np.array(sorted(te["Hybrid_canon"].unique()))
            hide = sorted(rng.choice(hyb, int(LEGACY_HIDE * len(hyb)), replace=False))
            f = Fold(f"L{y}", "legacy", y, hidden_hybrids=list(hide))
            tr, te2 = f.split(df)
            f.mix = mix(classify_novelty(tr, te2))
            folds.append(f)
    elif which == "newloc":
        if NEWLOC_YEAR in years:
            folds += newloc_folds(df, template, rng)
    else:
        raise ValueError("which must be main, newloc or legacy")
    if save:
        for f in folds:
            f.save(folder)
    return folds


def data_signature(df: pd.DataFrame, template: pd.DataFrame | None) -> str:
    """Short fingerprint of the data a fold set was drawn from (rows, Envs, hybrids, template)."""
    import hashlib
    parts = [len(df), df["Env"].nunique(), df["Hybrid_canon"].nunique(),
             ",".join(sorted(map(str, df["Year"].astype(int).unique()))),
             0 if template is None else len(template),
             "" if template is None else ",".join(sorted(template["Location"].astype(str).unique()))]
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12]


def get_folds(df: pd.DataFrame, which: str = "main", template: pd.DataFrame | None = None,
              folder: Path = FOLD_DIR, verbose: bool = True) -> list[Fold]:
    """The saved folds of this set (outputs/bench/folds/*.json), so every model and every feature
    table uses exactly the same folds. Drawn (and saved) only when missing or when the data changed."""
    folder = Path(folder)
    sig = data_signature(df, template)
    years = set(df["Year"].astype(int))
    if which == "main":
        names = [f"N{y}" for y in NATURAL if y in years] + [f"M{y}" for y in MASKED if y in years]
        paths = [folder / f"{n}.json" for n in names]
    elif which == "legacy":
        names = [f"N{y}" for y in NATURAL if y in years] + [f"L{y}" for y in MASKED if y in years]
        paths = [folder / f"{n}.json" for n in names]
    elif which == "newloc":
        paths = sorted(folder.glob(f"NL{NEWLOC_YEAR}_*.json"), key=lambda q: int(q.stem.split("_")[-1]))
    else:
        raise ValueError("which must be main, newloc or legacy")
    if paths and all(q.exists() for q in paths):
        folds = [Fold.load(q) for q in paths]
        if all(f.data_sig == sig for f in folds):
            return folds
        if verbose:
            print(f"folds ({which}): the data changed since they were drawn; drawing them again")
    if which == "newloc":
        for q in folder.glob(f"NL{NEWLOC_YEAR}_*.json"):
            q.unlink()
    folds = make_folds(df, which, template, save=False)
    for f in folds:
        f.data_sig = sig
        f.save(folder)
    return folds


def print_mix(folds: list[Fold]) -> None:
    print(f"{'fold':<8}" + "".join(f"{c:>8}" for c in CATEGORIES) + "  hidden hyb / parents / locs")
    print(f"{'2026':<8}" + "".join(f"{SHARE_2026[c]:>8.0%}" for c in CATEGORIES))
    for f in folds:
        print(f"{f.name:<8}" + "".join(f"{f.mix.get(c, 0):>8.0%}" for c in CATEGORIES)
              + f"  {len(f.hidden_hybrids)} / {len(f.hidden_parents)} / {len(f.hidden_locations)}"
              + (f"   NOTE: {f.note}" if f.note else ""))


if __name__ == "__main__":
    from common.paths import PROCESSED_DIR, TEMPLATE_KEYS, YIELD_CLEAN
    yc = pd.read_parquet(PROCESSED_DIR / YIELD_CLEAN)
    tk = PROCESSED_DIR / TEMPLATE_KEYS
    tmpl = pd.read_parquet(tk) if tk.exists() else None
    for w in ("main", "newloc", "legacy"):
        print(f"\n== {w} ==")
        print_mix(make_folds(yc, w, tmpl))
