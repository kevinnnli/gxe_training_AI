"""How new is a hybrid, compared with the hybrids a model was trained on?

    seen  : the exact hybrid is in training
    both  : not seen, but both parents appear in training hybrids
    one   : only one parent appears in training
    none  : neither parent appears

2026's template is about 20% seen / 55% both / 22% one / 3% none. The bench's masked folds
copy this mix, and scores are also reported per group.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.keys import UNKNOWN

CATEGORIES = ["seen", "both", "one", "none"]
SHARE_2026 = {"seen": 0.20, "both": 0.55, "one": 0.22, "none": 0.03}


def training_sets(train: pd.DataFrame) -> tuple[set, set]:
    """(hybrids, parents) present in a training table with Hybrid_canon, Parent1, Parent2."""
    hyb = set(train["Hybrid_canon"].to_numpy(object))
    par = set(train["Parent1"].to_numpy(object)) | set(train["Parent2"].to_numpy(object))
    par.discard(UNKNOWN)
    return hyb, par


def classify_novelty(train: pd.DataFrame | tuple[set, set], test: pd.DataFrame) -> pd.Series:
    """One label per test row (index aligned). `train` may be a table or (hybrids, parents)."""
    hyb, par = train if isinstance(train, tuple) else training_sets(train)

    def member(col: str, ref: set) -> np.ndarray:   # python sets: much faster than Arrow isin
        v = test[col].to_numpy(object)
        return np.fromiter((x in ref for x in v), dtype=bool, count=len(v))
    seen = member("Hybrid_canon", hyb)
    n_par = member("Parent1", par).astype(int) + member("Parent2", par).astype(int)
    lab = np.select([seen, n_par == 2, n_par == 1], ["seen", "both", "one"], "none")
    return pd.Series(lab, index=test.index, name="novelty")


def mix(labels: pd.Series) -> dict:
    """Share of rows in each group."""
    vc = labels.value_counts(normalize=True)
    return {c: float(vc.get(c, 0.0)) for c in CATEGORIES}
