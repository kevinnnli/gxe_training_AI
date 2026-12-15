"""Acceptance checks for steps 0-2 (raw data, loaders, cleaners).

Most checks run on small FAKE files (tests/synthetic.py) with every file type, so they work on
any computer. Checks marked `real` use the organisers' files when they are in data/raw/.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import clean_dna
import clean_farm
import clean_yield
import loaders as L
import manifest
from common import raw_files as rf
from common.keys import canonical_hybrid, clean_name, location_of, snake_case, split_parents, year_of
from common.paths import RAW_DIR
from synthetic import make_raw

OUTPUTS = ["template_keys.parquet", "yield_clean.parquet", "env_trial_info.parquet", "dna_raw01.parquet",
           "dna_std.parquet", "dna_snp_info.parquet", "env_meta.parquet", "env_meta_full.parquet",
           "env_soil.parquet", "weather_daily.parquet", "env_ec.parquet", "env_table.parquet"]


def run_all(raw: Path, out: Path, report: Path) -> None:
    common = ["--raw-dir", str(raw), "--out-dir", str(out), "--report-file", str(report)]
    assert manifest.main(common) == 0
    assert L.main(["--report", "--raw-dir", str(raw), "--report-file", str(report)]) == 0
    assert clean_yield.main(common + ["--spatial"]) == 0
    assert clean_dna.main(common) == 0
    assert clean_farm.main(common) == 0


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    base = tmp_path_factory.mktemp("syn")
    info = make_raw(base / "raw")
    run_all(base / "raw", base / "out", base / "report.md")
    return {"base": base, "raw": base / "raw", "out": base / "out", "report": base / "report.md", **info}


def read(syn, name):
    return pd.read_parquet(syn["out"] / name)


# ---------------------------------------------------------------- keys
def test_keys():
    assert clean_name("  b73/mo17 ") == "B73/MO17"
    assert clean_name(None) == "" and clean_name(float("nan")) == ""
    assert canonical_hybrid("b73/mo17") == "B73/MO17"
    assert canonical_hybrid("B/A") == canonical_hybrid("A/B") == "A/B"
    assert canonical_hybrid("MO17/B73") == canonical_hybrid(" B73/MO17 ")
    assert split_parents("DKC64-69RIB") == ("DKC64-69RIB", "UNKNOWN")
    assert canonical_hybrid("DKC64-69RIB") == "DKC64-69RIB"
    assert split_parents("A/B/C") == ("A", "B/C")          # split on the FIRST "/" only
    assert location_of("DEH1_2014") == "DEH1" and year_of("DEH1_2014") == 2014
    assert snake_case("Organic Matter LOI %") == "organic_matter_loi_pct"


# ---------------------------------------------------------------- step 0
def test_manifest_finds_files_in_subfolders(syn):
    import json
    m = json.loads((syn["out"] / "manifest.json").read_text())
    found = {f["key"] for f in m["files"] if f["found"]}
    assert {"trait", "dna_numeric", "template", "train_meta", "test_ec", "train_weather_full"} <= found


def test_manifest_fails_without_required_file(tmp_path):
    make_raw(tmp_path / "raw")
    next((tmp_path / "raw").rglob("*Submission_Template*")).unlink()
    args = ["--raw-dir", str(tmp_path / "raw"), "--out-dir", str(tmp_path / "out"),
            "--report-file", str(tmp_path / "r.md")]
    assert manifest.main(args) == 1
    assert manifest.main(args + ["--warn-only"]) == 0


# ---------------------------------------------------------------- step 1
def test_loaders(syn):
    t = L.load_trait(syn["raw"])
    assert all(c in t.columns for c in L.TRAIT_COLUMNS)
    assert t["Date_Planted"].notna().all() and t["Plant_DOY"].between(120, 140).all()   # M/D/YY and M/D/YYYY
    assert {"Hybrid_orig_str", "Hybrid_canon", "Parent1_orig", "Location"} <= set(t.columns)
    w = L.load_weather("train", "full_year", syn["raw"])
    assert (w[L.WEATHER_VARS].fillna(0) > -990).all().all()
    ec = L.load_ec("train", syn["raw"])
    assert set(ec.attrs["ec_map"]["ec_stage"].dropna()) <= set(L.EC_STAGES)


def test_dna_loader_fails_loudly_on_bad_file(tmp_path):
    p = tmp_path / "x_Genotype_numeric.txt"
    p.write_text("Taxa,S1,S2\nA/B,0,1\n")
    with pytest.raises(ValueError, match="SNP columns"):
        L.load_dna(path=p)


# ---------------------------------------------------------------- step 2a
def test_yield_clean(syn):
    yc = read(syn, "yield_clean.parquet")
    assert not yc.duplicated(["Env", "Hybrid_canon"]).any()
    assert (yc["Yield_Mg_ha"] > 0).all()
    assert not yc["Hybrid_canon"].str.contains("CHECK").any()
    assert not yc["Hybrid_canon"].eq("DKC99-99").any()                 # all-NA-trait check dropped
    assert yc["Yield_Mg_ha"].max() < 30                                 # planted 60 Mg/ha outlier dropped
    assert "Yield_adj" in yc.columns and yc["Yield_adj"].corr(yc["Yield_Mg_ha"]) > 0.9
    assert {"Silk_DAP_days", "Twt_kg_m3", "Stand_Count_plants", "Parent2_orig"} <= set(yc.columns)
    # never averaged across Envs: each hybrid appears once per Env it was grown in
    assert yc.groupby("Hybrid_canon")["Env"].nunique().max() == len(syn["train_envs"])


def test_collapse_keeps_envs_apart():
    plots = pd.DataFrame({"Env": ["A_2020", "A_2020", "B_2020"], "Hybrid_canon": ["X/Y"] * 3,
                          "Yield_Mg_ha": [10.0, 12.0, 4.0]})
    for c in ["Year", "Location", "Hybrid", "Parent1", "Parent2", "Parent1_orig", "Parent2_orig",
              "Field_Location", *clean_yield.AVG_TRAITS]:
        plots[c] = 1
    out = clean_yield.collapse(plots).set_index("Env")
    assert out.loc["A_2020", "Yield_Mg_ha"] == 11.0 and out.loc["B_2020", "Yield_Mg_ha"] == 4.0


def test_env_trial_info(syn):
    e = read(syn, "env_trial_info.parquet")
    assert len(e) == len(syn["train_envs"]) and e["plant_date"].notna().all()
    assert {"env_rep_r", "env_flag_small", "env_flag_const", "env_n_plots", "plant_doy"} <= set(e.columns)


def test_template_keys_keep_strings_and_order(syn):
    raw = pd.read_csv(next(syn["raw"].rglob("*Submission_Template*")), dtype=str, keep_default_na=False)
    tk = read(syn, "template_keys.parquet")
    assert len(tk) == len(raw) == syn["template_rows"]
    assert tk["row_id"].tolist() == list(range(len(raw)))
    assert tk["Env"].tolist() == raw["Env"].tolist() and tk["Hybrid"].tolist() == raw["Hybrid"].tolist()
    assert tk.loc[3, "Hybrid"] == raw.loc[3, "Hybrid"] and tk.loc[3, "Hybrid"].islower()


# ---------------------------------------------------------------- step 2b
def test_dna_clean(syn):
    d = read(syn, "dna_raw01.parquet")
    s = read(syn, "dna_std.parquet")
    info = read(syn, "dna_snp_info.parquet")
    assert d.index.is_unique and not d.isna().any().any()
    assert set(d.index) == set(s.index) and d.shape == s.shape
    assert (~info["kept"]).sum() == 8 and d.shape[1] == info["kept"].sum()   # 5 empty + 3 monomorphic
    assert np.allclose(s.mean(), 0, atol=1e-4) and np.allclose(s.std(ddof=0), 1, atol=1e-3)
    tk = read(syn, "template_keys.parquet")
    assert tk["Hybrid_canon"].isin(d.index).all()
    assert "INB001/LH244" in d.index


# ---------------------------------------------------------------- step 2c
def test_env_table(syn):
    t = read(syn, "env_table.parquet")
    assert t["Env"].is_unique
    test = t[t.split == "test"]
    assert set(test["Env"]) == set(syn["test_envs"])
    assert t["plant_date"].notna().all()
    assert {"coord_source", "plant_date_source", "soil_source", "ec_source"} <= set(t.columns)
    assert not {"env_yield_mean", "env_yield_sd"} & set(t.columns)       # an Env's own yields: never a feature
    assert t.set_index("Env").loc["SDH2_2026", "has_history"] == False  # noqa: E712
    assert t.set_index("Env").loc["IAH1_2024", "coord_source"] == "corners"   # swapped lat/lon repaired
    assert t["lat"].dropna().between(20, 55).all() and t["lon"].dropna().between(-130, -60).all()


def test_soil_and_ec_fills(syn):
    s = read(syn, "env_soil.parquet").set_index("Env")
    assert s.loc["DEH1_2023", "soil_source"] == "same_location"
    assert s.loc["SDH2_2026", "soil_source"] == "missing"
    assert s["soil_ph"].notna().sum() >= len(s) - 1
    ec = read(syn, "env_ec.parquet").set_index("Env")
    assert ec.loc["DEH1_2023", "ec_source"] == "same_location"
    assert "CONST_GerEme" not in ec.columns and "SPARSE_GerEme" not in ec.columns


def test_weather_daily(syn):
    w = read(syn, "weather_daily.parquet")
    assert not set(clean_farm.RADIATION) & set(w.columns)
    assert list(w.columns) == clean_farm.WEATHER_OUT
    assert (w.select_dtypes("number").fillna(0) > -990).all().all()
    assert w["DAP"].between(*clean_farm.WINDOW).all()
    for env in syn["test_envs"]:
        d = w[(w.Env == env) & w.DAP.between(0, 150)]
        assert d["T2M"].notna().sum() == 151
    assert w["T2M"].isna().sum() == 0                      # the 2-day -999 gaps were interpolated
    assert w["RH2M"].isna().sum() > 0                      # the 6-day gaps were not
    assert (w.groupby("Env")["cum_GDD"].diff().dropna() >= 0).all()


def test_report_has_every_section(syn):
    text = syn["report"].read_text()
    for s in ("Raw file inventory", "Key matching (step 1)", "Yield cleaning (step 2a)",
              "DNA cleaning (step 2b)", "Farm cleaning (step 2c)"):
        assert text.count(f"## {s}") == 1


def test_deterministic(syn, tmp_path):
    run_all(syn["raw"], tmp_path / "out", tmp_path / "report.md")
    for name in OUTPUTS:
        a = hashlib.md5((syn["out"] / name).read_bytes()).hexdigest()
        b = hashlib.md5((tmp_path / "out" / name).read_bytes()).hexdigest()
        assert a == b, name
    assert syn["report"].read_text() == (tmp_path / "report.md").read_text().replace(str(tmp_path), str(syn["base"]))


# ---------------------------------------------------------------- real organisers' files
real_trait = pytest.mark.skipif(rf.find("trait", RAW_DIR) is None, reason="real trait file not in data/raw")
real_dna = pytest.mark.skipif(rf.find("dna_numeric", RAW_DIR) is None, reason="real DNA file not in data/raw")


@real_trait
def test_real_trait_loader():
    t = L.load_trait()
    assert len(t) == 203_185 and all(c in t.columns for c in L.TRAIT_COLUMNS)
    assert t["Yield_Mg_ha"].notna().sum() == 192_974


@real_trait
def test_real_yield_clean(tmp_path):
    assert clean_yield.main(["--out-dir", str(tmp_path), "--report-file", str(tmp_path / "r.md")]) == 0
    yc = pd.read_parquet(tmp_path / "yield_clean.parquet")
    assert abs(len(yc) - 128_051) < 500 and yc["Env"].nunique() == 321
    assert not yc.duplicated(["Env", "Hybrid_canon"]).any() and (yc["Yield_Mg_ha"] > 0).all()


@real_dna
def test_real_dna():
    g = L.load_dna()
    assert g.shape == (6_277, 2_425)
    clean, coll = clean_dna.canonicalise(g)
    info = clean_dna.snp_qc(clean)
    assert clean.shape[0] == 6_263 and abs(int(info["kept"].sum()) - 2_302) < 20
