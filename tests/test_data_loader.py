"""Step 0: import, check and load raw files (tiny fake files in a temp folder)."""
import numpy as np
import pandas as pd

from common.data import check_all, load_genotypes
from load_data import import_files, readiness

TRAIT_COLS = ["Env", "Year", "Hybrid", "Yield_Mg_ha", "Stand_Count_plants", "Date_Planted",
              "Date_Harvested", "Field_Location"]


def write_trait(path):
    pd.DataFrame([["A_2020", 2020, "X/Y", 10.0, 50, "5/1/20", "10/1/20", "A"]],
                 columns=TRAIT_COLS).to_csv(path, index=False)


def write_geno(path):
    path.write_text("<Numeric>\n<Marker>\tS1\tS2\nb/a\t0\t0.5\nC/D\t1\tNA\n")


def test_import_copies_only_known_files_and_check_reports(tmp_path):
    src, raw = tmp_path / "downloads" / "Training_Data", tmp_path / "raw"
    src.mkdir(parents=True)
    write_trait(src / "1_Training_Trait_Data_2014_2025.csv")
    write_geno(src / "5_Genotype_Data_All_2014_2027_hybrids_2kSites_numeric.txt")
    (src / "holiday_photo.jpg").write_text("not data")
    done = import_files(tmp_path / "downloads", raw)
    assert len(done) == 2 and not (raw / "holiday_photo.jpg").exists()
    assert len(import_files(tmp_path / "downloads", raw)) == 2   # second run: already there

    status = check_all(raw).set_index("key")
    assert status.loc["trait", "ok"] and status.loc["genotype", "ok"]
    assert not status.loc["template", "present"]
    ready = readiness(status.reset_index()).set_index("step")
    assert ready.loc["1 cleaner", "can_run"] and not ready.loc["9 submission", "can_run"]


def test_check_flags_wrong_columns(tmp_path):
    pd.DataFrame({"Env": ["A"], "Yield": [1]}).to_csv(tmp_path / "1_Training_Trait_Data_2014_2025.csv", index=False)
    row = check_all(tmp_path).set_index("key").loc["trait"]
    assert row.present and not row.ok and "missing columns" in row.details


def test_genotypes_use_canonical_names_and_nan(tmp_path):
    p = tmp_path / "g_2kSites_numeric.txt"
    write_geno(p)
    g = load_genotypes(path=p)
    assert list(g.index) == ["A/B", "C/D"] and list(g.columns) == ["S1", "S2"]
    assert np.isnan(g.loc["C/D", "S2"]) and g.loc["A/B", "S2"] == 0.5
