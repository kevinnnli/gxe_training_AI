"""Small FAKE versions of every organisers' file, with the same names, headers and formats.

Used by the tests so every step (including the farm cleaner) can run without the real data.
Nothing here is real data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LOCS = {"DEH1": (38.6, -75.4), "IAH1": (42.0, -93.7), "NEH1": (41.2, -96.5), "TXH1": (30.6, -96.3)}
TRAIN_YEARS = (2023, 2024, 2025)
TEST_ENVS = ["DEH1_2026", "IAH1_2026", "NEH1_2026", "SDH2_2026"]  # SDH2 = new location
N_SNPS = 2050


def _hybrids(rng, n=40):
    inbreds = [f"INB{i:03d}" for i in range(30 if n <= 40 else n)]
    testers = ["LH244", "PHZ51", "PHP02"]
    return sorted({f"{rng.choice(inbreds)}/{rng.choice(testers)}" for _ in range(n * 2)})[:n]


def make_raw(raw: Path, seed: int = 0, years: tuple = TRAIN_YEARS, n_hybrids: int = 40) -> dict:
    """Write the fake raw files. years / n_hybrids: more of both for the step 3-5 tests."""
    rng = np.random.default_rng(seed)
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "Training_Data").mkdir(exist_ok=True)
    (raw / "Testing_Data").mkdir(exist_ok=True)
    hybs = _hybrids(rng, n_hybrids)
    effects = dict(zip(hybs, rng.normal(0, 1, len(hybs))))
    silk_g = dict(zip(hybs, rng.normal(0, 3, len(hybs))))       # genetic flowering time

    # ---- trait (plot level, 26 columns) ----
    rows = []
    train_envs = [f"{loc}_{y}" for y in years for loc in LOCS]
    for env in train_envs:
        y = int(env[-4:])
        env_mean = rng.normal(10, 2)
        for h in hybs:
            for rep in (1, 2):
                yld = env_mean + effects[h] + rng.normal(0, 0.8)
                rows.append({"Env": env, "Year": y, "Field_Location": env[:-5], "Experiment": "G2F",
                             "Replicate": rep, "Block": rep * 10 + rng.integers(1, 4), "Plot": len(rows),
                             "Range": 1.0, "Pass": 1.0, "Hybrid": h, "Hybrid_orig_name": h,
                             "Hybrid_Parent1": h.split("/")[0], "Hybrid_Parent2": h.split("/")[1],
                             "Plot_Area_ha": 0.0007,
                             "Date_Planted": f"5/{10 + rng.integers(0, 3)}/{y % 100 if y < 2025 else y}",
                             "Date_Harvested": f"10/15/{y % 100}", "Stand_Count_plants": 70.0,
                             "Pollen_DAP_days": 65.0, "Silk_DAP_days": round(66 + silk_g[h] + rng.normal(0, 1), 1),
                             "Plant_Height_cm": 200.0 + 10 * effects[h] + rng.normal(0, 5),
                             "Ear_Height_cm": 100.0, "Root_Lodging_plants": np.nan, "Stalk_Lodging_plants": 1.0,
                             "Yield_Mg_ha": round(yld, 3), "Grain_Moisture": 18.0 + rng.normal(0, 1), "Twt_kg_m3": 750.0})
        # one check, one failed stand, one wild outlier, one missing yield
        base = dict(rows[-1])
        rows.append({**base, "Hybrid": "LOCAL_CHECK_X", "Hybrid_orig_name": "LOCAL_CHECK_X", "Yield_Mg_ha": 9.0})
        rows.append({**base, "Hybrid": "DKC99-99", "Hybrid_orig_name": "DKC99-99", "Yield_Mg_ha": 9.5,
                     **{t: np.nan for t in ("Pollen_DAP_days", "Silk_DAP_days", "Plant_Height_cm",
                                            "Ear_Height_cm", "Grain_Moisture", "Twt_kg_m3")}})
        rows.append({**base, "Stand_Count_plants": 0.0, "Yield_Mg_ha": 3.0})
        rows.append({**base, "Yield_Mg_ha": 60.0, "Replicate": 3})
        rows.append({**base, "Yield_Mg_ha": np.nan})
    trait = pd.DataFrame(rows)
    trait.to_csv(raw / "Training_Data" / "1_Training_Trait_Data_2014_2025.csv", index=False)

    # ---- DNA (TASSEL numeric) ----
    test_hybs = [f"NEW{i:02d}/LH244" for i in range(6)] + hybs[:6]
    dna_names = hybs + [f"NEW{i:02d}/LH244" for i in range(6)] + ["LH244/INB001"]  # reversed duplicate
    X = rng.choice([0.0, 0.5, 1.0], size=(len(dna_names), N_SNPS), p=[0.45, 0.1, 0.45]).astype(object)
    X[rng.random(X.shape) < 0.03] = "NA"
    X[:, :5] = "NA"                       # 5 SNPs fully missing -> dropped by QC
    X[:, 5:8] = 1.0                       # 3 monomorphic SNPs -> dropped by QC
    lines = ["<Numeric>", "\t".join(["<Marker>"] + [f"S{i}" for i in range(N_SNPS)])]
    lines += ["\t".join([n] + [str(v) for v in row]) for n, row in zip(dna_names, X)]
    (raw / "5_Genotype_Data_All_2014_2027_hybrids_2kSites_numeric.txt").write_text("\n".join(lines) + "\n")

    # ---- template (original strings, specific order, one lower-case name) ----
    t_rows = [{"Env": e, "Hybrid": h, "Yield_Mg_ha": ""} for e in TEST_ENVS for h in test_hybs]
    t_rows[3]["Hybrid"] = t_rows[3]["Hybrid"].lower()
    pd.DataFrame(t_rows).to_csv(raw / "Testing_Data" / "1_Submission_Template_2026.csv", index=False)

    # ---- meta ----
    def meta_rows(envs, test):
        out = []
        for i, e in enumerate(envs):
            loc = e[:-5]
            lat, lon = LOCS.get(loc, (44.3, -96.8))
            r = {"Year": int(e[-4:]), "Env": e, "Experiment_Code": "G2F", "Treatment": "Standard",
                 "City": "x", "Farm": "x", "Field": "x", "Trial_ID (Assigned by collaborator for internal reference)": "t",
                 "Soil_Taxonomic_ID and horizon description, if known": "",
                 "Weather_Station_Serial_Number (Last four digits, e.g. m2700s#####)": "1234",
                 "Weather_Station_Latitude (in decimal numbers NOT DMS)": lat + 0.01,
                 "Weather_Station_Longitude (in decimal numbers NOT DMS)": lon + 0.01,
                 "Previous_Crop": ["soybean", "Corn", "wheat/soy", None][i % 4],
                 "Type_of_planter (fluted cone; belt cone; air planter)": "cone",
                 "Irrigated": ["no", "Yes", None, "rainfed"][i % 4],
                 "Issue/comment_#1": ["Hail damage in July", None, "", "Severe drought"][i % 4],
                 "Issue/comment_#2": None}
            for k, (dy, dx) in enumerate([(0, 0), (0, .001), (.001, .001), (.001, 0)], start=1):
                r[f"Latitude_of_Field_Corner_#{k} (lower left)"] = lat + dy
                r[f"Longitude_of_Field_Corner_#{k} (lower left)"] = lon + dx
            if e == "IAH1_2024":   # swapped corners
                for k in range(1, 5):
                    a, b = f"Latitude_of_Field_Corner_#{k} (lower left)", f"Longitude_of_Field_Corner_#{k} (lower left)"
                    r[a], r[b] = r[b], r[a]
            if e == "TXH1_2025":   # no corners -> station
                for k in range(1, 5):
                    r[f"Latitude_of_Field_Corner_#{k} (lower left)"] = None
            if test:
                r["Date_Planted"] = "5/12/26"
                r["Plot_Area_ha"] = 0.0007
            out.append(r)
        return pd.DataFrame(out)
    meta_train = meta_rows([e for e in train_envs if e != "TXH1_2023"], False)   # one Env without meta
    meta_train.to_csv(raw / "Training_Data" / "2_Training_Meta_Data_2014_2025.csv", index=False)
    meta_rows(TEST_ENVS, True).to_csv(raw / "Testing_Data" / "2_Testing_Meta_Data_2026.csv", index=False)

    # ---- soil (one Env with 2 rows; test soil only for 2 of 4) ----
    def soil_rows(envs):
        out = []
        for e in envs:
            out.append({"Year": int(e[-4:]), "Env": e, "LabID": 1, "Date Received": "1/1/24", "E Depth": "0-6",
                        "1:1 Soil pH": rng.uniform(5.5, 7.5), "WDRF Buffer pH": 6.8, "1:1 S Salts mmho/cm": 0.3,
                        "Texture No": 4, "Organic Matter LOI %": rng.uniform(1, 4), "Nitrate-N ppm N": 10,
                        "lbs N/A": 30, "Potassium ppm K": 150, "Calcium ppm Ca": 1500, "Magnesium ppm Mg": 200,
                        "CEC/Sum of Cations me/100g": 12, "Mehlich P-III ppm P": 40, "% Sand": 30, "% Silt": 50,
                        "% Clay": 20, "Texture": "Silt Loam", "Comments": ""})
        return out
    s_train = soil_rows([e for e in train_envs if not e.endswith("2023")])
    s_train.append({**s_train[0], "1:1 Soil pH": 6.0})
    pd.DataFrame(s_train).to_csv(raw / "Training_Data" / "3_Training_Soil_Data_2015_2025.csv", index=False)
    pd.DataFrame(soil_rows(TEST_ENVS[:2])).to_csv(raw / "Testing_Data" / "3_Testing_Soil_Data_2026.csv", index=False)

    # ---- weather: full year and seasons-only ----
    def weather(envs, end=None):
        out = []
        for e in envs:
            y = int(e[-4:])
            days = pd.date_range(f"{y}-01-01", end or f"{y}-12-31", freq="D")
            doy = days.day_of_year.to_numpy()
            t = 12 + 14 * np.sin((doy - 100) / 365 * 2 * np.pi) + rng.normal(0, 2, len(days))
            d = pd.DataFrame({"Env": e, "Date": days.strftime("%Y%m%d"), "T2M": t, "T2M_MIN": t - 6,
                              "T2M_MAX": t + 6, "ALLSKY_SFC_SW_DWN": 20.0, "PS": 97.0, "RH2M": 70.0,
                              "T2MDEW": t - 4, "T2MWET": t - 2, "WS2M": 3.0, "ALLSKY_SFC_PAR_TOT": 100.0,
                              "QV2M": 10.0, "GWETTOP": 0.5, "GWETROOT": 0.5, "GWETPROF": 0.5,
                              "ALLSKY_SFC_SW_DNI": 5.0, "PRECTOTCORR": rng.exponential(2.5, len(days))})
            d.loc[d.index[150:152], "T2M"] = -999          # 2-day gap -> interpolated
            d.loc[d.index[200:206], "RH2M"] = -999         # 6-day gap -> stays NaN
            out.append(d)
        return pd.concat(out)
    wx_envs = [e for e in train_envs if e != "NEH1_2024"]  # one training Env without weather
    full = weather(wx_envs)
    full.to_csv(raw / "Training_Data" / "4_Training_Weather_Data_2014_2025_full_year.csv", index=False)
    d = pd.to_datetime(full["Date"], format="%Y%m%d")
    full[(d.dt.month >= 4) & (d.dt.month <= 9)].to_csv(
        raw / "Training_Data" / "4_Training_Weather_Data_2014_2025_seasons_only.csv", index=False)  # too short
    tfull = weather(TEST_ENVS, end="2026-11-09")
    tfull.to_csv(raw / "Testing_Data" / "4_Testing_Weather_Data_2026_full_year.csv", index=False)
    td = pd.to_datetime(tfull["Date"], format="%Y%m%d")
    tfull[td >= "2026-04-15"].to_csv(raw / "Testing_Data" / "4_Testing_Weather_Data_2026_seasons_only.csv", index=False)

    # ---- EC (one test Env missing; one constant column; one mostly-missing column) ----
    def ec(envs):
        d = pd.DataFrame({"Env": envs})
        for v in ("SDR", "TT", "ESW", "PP", "RAD", "WAT"):
            for s in ("GerEme", "EmeEnJ", "FloFla"):
                d[f"{v}_{s}"] = rng.normal(0, 1, len(envs))
        d["CONST_GerEme"] = 1.0
        d["SPARSE_GerEme"] = [1.0] + [np.nan] * (len(envs) - 1)
        return d
    ec([e for e in train_envs if e != "DEH1_2023"]).to_csv(raw / "Training_Data" / "6_Training_EC_Data_2014_2025.csv", index=False)
    ec(TEST_ENVS[:3]).to_csv(raw / "Testing_Data" / "6_Testing_EC_Data_2026.csv", index=False)
    return {"train_envs": train_envs, "test_envs": TEST_ENVS, "template_rows": len(t_rows),
            "hybrids": hybs, "test_hybrids": test_hybs}
