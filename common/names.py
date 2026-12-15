"""Hybrid name rules. A hybrid is 'PARENT1/PARENT2'; A/B and B/A are the same plant cross."""
from __future__ import annotations

UNKNOWN = "UNKNOWN"


def split_parents(hybrid: str) -> tuple[str, str]:
    """'b73/Mo17 ' -> ('B73', 'MO17'). A name without '/' gets parent 2 = UNKNOWN."""
    parts = str(hybrid).strip().upper().split("/", 1)
    p1 = parts[0].strip()
    p2 = parts[1].strip() if len(parts) > 1 and parts[1].strip() else UNKNOWN
    return p1, p2


def canonical_hybrid(hybrid: str) -> str:
    """Upper case, parents sorted: 'MO17/b73' and 'B73/MO17' both -> 'B73/MO17'.

    Use this key for EVERY join (yields, DNA, 2026 template)."""
    p1, p2 = split_parents(hybrid)
    if p2 == UNKNOWN:
        return p1
    a, b = sorted((p1, p2))
    return f"{a}/{b}"
