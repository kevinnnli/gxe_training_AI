"""Name and key helpers. EVERY step uses these, so a hybrid or field is spelled the same everywhere.

    clean_name("  b73/mo17 ")     -> "B73/MO17"
    split_parents("A/B")          -> ("A", "B")        no "/" -> (name, "UNKNOWN")
    canonical_hybrid("MO17/B73")  -> "B73/MO17"        A/B and B/A are the same cross
    location_of("DEH1_2014")      -> "DEH1"
    year_of("DEH1_2014")          -> 2014
"""
from __future__ import annotations

import re

import pandas as pd

UNKNOWN = "UNKNOWN"


def clean_name(s) -> str:
    """Strip spaces and upper-case. None/NaN -> ""."""
    if s is None:
        return ""
    try:
        if pd.isna(s):
            return ""
    except (TypeError, ValueError):
        pass
    return str(s).strip().upper()


def split_parents(hybrid) -> tuple[str, str]:
    """Split on the FIRST "/" only. A name without "/" gets parent 2 = UNKNOWN."""
    name = clean_name(hybrid)
    if "/" not in name:
        return name, UNKNOWN
    p1, p2 = name.split("/", 1)
    return p1.strip(), (p2.strip() or UNKNOWN)


def canonical_hybrid(hybrid) -> str:
    """Upper case, parents sorted. Use this key for EVERY join (yields, DNA, 2026 template)."""
    p1, p2 = split_parents(hybrid)
    if p2 == UNKNOWN:
        return p1
    a, b = sorted((p1, p2))
    return f"{a}/{b}"


def location_of(env) -> str:
    """Text before the last "_": "DEH1_2014" -> "DEH1"."""
    s = str(env).strip()
    return s.rsplit("_", 1)[0] if "_" in s else s


def year_of(env) -> int | None:
    """Number after the last "_": "DEH1_2014" -> 2014 (None if there is none)."""
    s = str(env).strip()
    try:
        return int(s.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return None


def snake_case(name: str) -> str:
    """Safe column name: "Organic Matter LOI %" -> "organic_matter_loi_pct"."""
    s = str(name).replace("%", " pct ").replace("#", " num ")
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s).strip("_").lower()
    s = re.sub(r"_+", "_", s)
    if not s:
        return "col"
    return f"x{s}" if s[0].isdigit() else s


def norm(name: str) -> str:
    """Letters and digits only, lower-case. Used to match long headers by prefix."""
    return re.sub(r"[^0-9a-z]", "", str(name).lower())


# ------------------------------------------------------------------------------------------
# Vectorised versions for whole columns (map over unique values: fast on 200k rows)
# ------------------------------------------------------------------------------------------
def hybrid_key_columns(hybrids: pd.Series) -> pd.DataFrame:
    """Hybrid_orig_str, Hybrid_clean, Hybrid_canon, Parent1/2 (canonical order),
    Parent1_orig/Parent2_orig (original order; Parent2_orig is usually the tester)."""
    uniq = pd.Series(hybrids.dropna().unique())
    rows = {}
    for h in uniq:
        p1o, p2o = split_parents(h)
        canon = canonical_hybrid(h)
        p1, p2 = split_parents(canon)
        rows[h] = (clean_name(h), canon, p1, p2, p1o, p2o)
    cols = ["Hybrid_clean", "Hybrid_canon", "Parent1", "Parent2", "Parent1_orig", "Parent2_orig"]
    table = pd.DataFrame.from_dict(rows, orient="index", columns=cols)
    out = table.reindex(hybrids.to_numpy())
    out.index = hybrids.index
    out.insert(0, "Hybrid_orig_str", hybrids)
    return out


def multi_slash(hybrids: pd.Series) -> pd.Series:
    """Hybrid names that would split into more than 2 parts (reported, not changed)."""
    s = hybrids.dropna().astype(str)
    return pd.Series(sorted(s[s.str.count("/") > 1].unique()), dtype=object)
