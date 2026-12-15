"""Step 1 rules on tiny hand-made data."""
import numpy as np
import pandas as pd

from clean import clean_plots, collapse_reps
from common.names import canonical_hybrid, split_parents


def test_names_are_order_and_case_insensitive():
    assert canonical_hybrid("mo17/B73") == canonical_hybrid(" B73/MO17 ") == "B73/MO17"
    assert split_parents("ABC") == ("ABC", "UNKNOWN")


def plots(n_hyb=12, reps=2):
    rows = []
    for h in range(n_hyb):
        for r in range(reps):
            rows.append(dict(Env="X_2020", Year=2020, Field_Location="X", Hybrid=f"P{h}/T1",
                             Yield_Mg_ha=10 + 0.1 * h + 0.01 * r, Stand_Count_plants=50,
                             Date_Planted="5/1/20", Date_Harvested="10/1/20"))
    return pd.DataFrame(rows)


def test_bad_plots_removed():
    df = plots()
    extra = pd.DataFrame([
        dict(Env="X_2020", Year=2020, Hybrid="P0/T1", Yield_Mg_ha=np.nan, Stand_Count_plants=50),
        dict(Env="X_2020", Year=2020, Hybrid="P0/T1", Yield_Mg_ha=-1, Stand_Count_plants=50),
        dict(Env="X_2020", Year=2020, Hybrid="P0/T1", Yield_Mg_ha=10, Stand_Count_plants=0),
        dict(Env="X_2020", Year=2020, Hybrid="LOCAL_CHECK", Yield_Mg_ha=10, Stand_Count_plants=50),
        dict(Env="X_2020", Year=2020, Hybrid="P1/T1", Yield_Mg_ha=99, Stand_Count_plants=50),  # outlier
    ])
    kept, removed = clean_plots(pd.concat([df, extra], ignore_index=True))
    assert len(kept) == len(df)
    assert sum(removed.values()) == len(extra)


def test_reversed_names_collapse_into_one_row():
    df = plots()
    df.loc[1, "Hybrid"] = "T1/P0"            # same cross, written the other way round
    kept, _ = clean_plots(df)
    cells = collapse_reps(kept)
    assert len(cells) == 12
    row = cells[cells.Hybrid_canon == "P0/T1"].iloc[0]
    assert row.n_reps == 2
    assert abs(cells.z.mean()) < 1e-9 and abs(cells.z.std() - 1) < 1e-9
