"""STEP 2c - Farm cleaner: per-Env environment data for train AND test with the SAME columns,
and daily weather lined up on the growing season.

    python 02_cleaners/clean_farm.py [--raw-dir ...] [--out-dir ...]

Needs env_trial_info.parquet from clean_yield.py (training Envs and their planting dates).
Training Envs = every Env in the trait file; test Envs = the 27 Envs of the submission template
(or of the 2026 meta file if the template is not there yet).

Outputs (data/processed/):
  env_meta.parquet       coordinates, planting date, irrigation, previous crop, comment flags
  env_meta_full.parquet  the same plus every original meta column (admin columns included)
  env_soil.parquet       lab soil per Env; missing Envs filled from the same Location / nearest field
  weather_daily.parquet  Env x day, 14 days before to 180 days after planting, plus GDD, VPD, ...
  env_ec.parquet         organisers' crop-model covariates; missing Envs filled from the same Location
  env_table.parquet      one row per Env (train + test): meta + core soil + trial info + EC link
Every filled value carries a *_source column. Seasonal summaries are NOT made here (later step).
No outside data is used, and NEVER outside 2026 weather (competition rule).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.keys import location_of, norm, snake_case, year_of  # noqa: E402
from common.paths import (ENV_EC, ENV_META, ENV_META_FULL, ENV_SOIL, ENV_TABLE, ENV_TRIAL_INFO,  # noqa: E402
                          PROCESSED_DIR, RAW_DIR, TEMPLATE_KEYS, WEATHER_DAILY, add_step_folder)
from common.report import md_table, write_section  # noqa: E402

add_step_folder("01_loaders")
import loaders as L  # noqa: E402

LAT_RANGE, LON_RANGE = (20.0, 55.0), (-130.0, -60.0)
SOIL_NEAREST_KM = 100.0
WINDOW = (-14, 180)                # days after planting kept in weather_daily
TEST_COVER = (0, 150)              # every test Env must have weather for these DAP
MAX_INTERP_GAP = 3                 # days; longer gaps stay NaN
RADIATION = ["ALLSKY_SFC_SW_DWN", "ALLSKY_SFC_PAR_TOT", "ALLSKY_SFC_SW_DNI"]  # incomplete in 2026
WEATHER_KEEP = ["T2M", "T2M_MIN", "T2M_MAX", "PS", "RH2M", "T2MDEW", "T2MWET", "WS2M", "QV2M",
                "GWETTOP", "GWETROOT", "GWETPROF", "PRECTOTCORR"]
WEATHER_OUT = ["Env", "Date", "DOY", "DAP", *WEATHER_KEEP, "GDD", "cum_GDD", "VPD", "hot30", "hot35", "dry_day"]

IRRIGATED_YES = {"yes", "y", "irrigated", "true", "1", "irrigation", "irrigate"}
IRRIGATED_NO = {"no", "n", "rainfed", "false", "0", "none", "dryland", "not irrigated", "non-irrigated"}
COMMENT_FLAGS = {
    "flag_hail": ["hail"],
    "flag_drought": ["drought", "dry ", "dry,", "dry.", "water stress", "moisture stress"],
    "flag_flood": ["flood", "standing water", "excess water", "excessive rain", "waterlog", "ponding"],
    "flag_wind": ["wind", "derecho", "tornado", "storm"],
    "flag_lodging": ["lodg", "green snap", "greensnap"],
    "flag_replant": ["replant"],
    "flag_herbicide": ["herbicide", "drift", "spray injury", "chemical injury"],
}
ADMIN_PREFIXES = ["Trial_ID", "Type_of_planter", "System_Determining_Moisture", "Pounds_Needed",
                  "Weather_Station_Serial", "Date_weather_station"]
SOIL_CORE = {   # output name -> test on the normalised original header
    "soil_ph": lambda n: n.startswith("11soilph") or n == "soilph" or n == "ph",
    "soil_om_pct": lambda n: n.startswith("organicmatter"),
    "soil_sand_pct": lambda n: n in ("sand", "sandpct", "pctsand"),
    "soil_silt_pct": lambda n: n in ("silt", "siltpct", "pctsilt"),
    "soil_clay_pct": lambda n: n in ("clay", "claypct", "pctclay"),
    "soil_cec": lambda n: n.startswith("cec"),
    "soil_nitrate_ppm": lambda n: n.startswith("nitrate"),
    "soil_p_ppm": lambda n: n.startswith("mehlichp") or n.startswith("phosphorus"),
    "soil_k_ppm": lambda n: n.startswith("potassium"),
    "soil_ca_ppm": lambda n: n.startswith("calcium"),
    "soil_mg_ppm": lambda n: n.startswith("magnesium"),
    "soil_salts": lambda n: "salts" in n,
}


# ------------------------------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------------------------------
def valid_coord(lat, lon) -> np.ndarray:
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    return (lat >= LAT_RANGE[0]) & (lat <= LAT_RANGE[1]) & (lon >= LON_RANGE[0]) & (lon <= LON_RANGE[1])


def fix_coord(lat: pd.Series, lon: pd.Series, counts: dict) -> tuple[pd.Series, pd.Series]:
    """Repair swapped lat/lon and a missing minus sign on the longitude; invalid -> NaN."""
    lat, lon = lat.astype(float).copy(), lon.astype(float).copy()
    swapped = ~valid_coord(lat, lon) & valid_coord(lon, lat)
    lat[swapped], lon[swapped] = lon[swapped].to_numpy(), lat[swapped].to_numpy()
    sign = ~valid_coord(lat, lon) & valid_coord(lat, -lon)
    lon[sign] = -lon[sign]
    bad = ~valid_coord(lat, lon) & lat.notna() & lon.notna()
    counts["swapped"] = counts.get("swapped", 0) + int(swapped.sum())
    counts["sign_fixed"] = counts.get("sign_fixed", 0) + int(sign.sum())
    counts["invalid"] = counts.get("invalid", 0) + int(bad.sum())
    ok = valid_coord(lat, lon)
    return lat.where(ok), lon.where(ok)


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def map_irrigated(v) -> float:
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    if s in IRRIGATED_YES or s.startswith("yes") or s.startswith("irrig"):
        return 1.0
    if s in IRRIGATED_NO or s.startswith("no") or "rainfed" in s or "dryland" in s:
        return 0.0
    return np.nan


def map_previous_crop(v) -> str:
    if pd.isna(v) or str(v).strip().lower() in ("", "unknown", "na", "n/a", "none listed", "?"):
        return "unknown"
    s = str(v).lower()
    if "soy" in s:
        return "soybean"
    if "corn" in s or "maize" in s:
        return "corn"
    if "wheat" in s:
        return "wheat"
    return "fallow_other"


def map_treatment(v) -> str:
    if pd.isna(v) or not str(v).strip():
        return "unknown"
    s = str(v).strip().lower()
    return "standard" if "standard" in s else snake_case(s)


def value_map(raw: pd.Series, mapped: pd.Series) -> list[dict]:
    t = pd.DataFrame({"raw": raw.astype(object).where(raw.notna(), "(empty)"), "mapped": mapped})
    t["mapped"] = t["mapped"].astype(object).where(t["mapped"].notna(), "NaN")
    g = t.groupby(["raw", "mapped"], dropna=False).size().reset_index(name="Envs")
    return g.sort_values("Envs", ascending=False).to_dict("records")


def concat_splits(train: pd.DataFrame | None, test: pd.DataFrame | None) -> pd.DataFrame | None:
    parts = [d for d in (train, test) if d is not None]
    if not parts:
        return None
    out = pd.concat(parts, ignore_index=True, sort=False)
    return out


# ------------------------------------------------------------------------------------------
# Which Envs
# ------------------------------------------------------------------------------------------
def env_list(trial: pd.DataFrame, template: pd.DataFrame | None, test_meta: pd.DataFrame | None) -> pd.DataFrame:
    train = pd.DataFrame({"Env": trial["Env"], "split": "train"})
    if template is not None:
        test_envs = template["Env"].str.strip().drop_duplicates()
    elif test_meta is not None:
        test_envs = test_meta["Env"].dropna().drop_duplicates()
    else:
        test_envs = pd.Series([], dtype=object)
    test = pd.DataFrame({"Env": test_envs.to_numpy(), "split": "test"})
    envs = pd.concat([train, test[~test.Env.isin(train.Env)]], ignore_index=True)
    envs["Year"] = envs["Env"].map(year_of).astype("Int64")
    envs["Location"] = envs["Env"].map(location_of)
    return envs.sort_values(["split", "Env"], ascending=[False, True]).reset_index(drop=True)


# ------------------------------------------------------------------------------------------
# 2c-1 Meta
# ------------------------------------------------------------------------------------------
def clean_meta(envs: pd.DataFrame, meta: pd.DataFrame | None, trial: pd.DataFrame,
               notes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    out = envs.copy().set_index("Env")
    if meta is not None:
        dup = meta["Env"].duplicated()
        if dup.any():
            notes.append(f"meta: {int(dup.sum())} duplicate Env rows; the first was kept")
        meta = meta[~dup & meta["Env"].notna()].set_index("Env")
        no_meta = sorted(set(out.index) - set(meta.index))
        notes.append(f"meta: {len(no_meta)} Envs have no meta row"
                     + (f" ({', '.join(no_meta[:12])}{' ...' if len(no_meta) > 12 else ''})" if no_meta else ""))
        m = meta.reindex(out.index)
    else:
        notes.append("meta: no meta files found; coordinates, irrigation, previous crop unknown")
        m = pd.DataFrame(index=out.index)
    out["has_meta"] = m.notna().any(axis=1) if len(m.columns) else False

    # Coordinates: corners -> station -> same Location other years -> missing
    counts: dict = {}
    lat_c = [c for c in m.columns if norm(c).startswith("latitudeoffieldcorner")]
    lon_c = [c for c in m.columns if norm(c).startswith("longitudeoffieldcorner")]
    corner_lat, corner_lon = [], []
    for la, lo in zip(sorted(lat_c), sorted(lon_c)):
        a, b = fix_coord(m[la], m[lo], counts)
        corner_lat.append(a)
        corner_lon.append(b)
    out["lat"], out["lon"] = np.nan, np.nan
    out["coord_source"] = "missing"
    if corner_lat:
        clat = pd.concat(corner_lat, axis=1).mean(axis=1)
        clon = pd.concat(corner_lon, axis=1).mean(axis=1)
        ok = clat.notna() & clon.notna()
        out.loc[ok, ["lat", "lon"]] = np.c_[clat[ok], clon[ok]]
        out.loc[ok, "coord_source"] = "corners"
    sla, slo = L.find_col(m, "Weather_Station_Latitude"), L.find_col(m, "Weather_Station_Longitude")
    if sla and slo:
        a, b = fix_coord(m[sla], m[slo], counts)
        ok = out["lat"].isna() & a.notna() & b.notna()
        out.loc[ok, ["lat", "lon"]] = np.c_[a[ok], b[ok]]
        out.loc[ok, "coord_source"] = "station"
    known = out[out["lat"].notna()].groupby("Location")[["lat", "lon"]].mean()
    need = out["lat"].isna() & out["Location"].isin(known.index)
    out.loc[need, "lat"] = out.loc[need, "Location"].map(known["lat"])
    out.loc[need, "lon"] = out.loc[need, "Location"].map(known["lon"])
    out.loc[need, "coord_source"] = "location_fallback"
    notes.append(f"coordinates: lat/lon swapped and fixed {counts.get('swapped', 0)}, longitude sign fixed "
                 f"{counts.get('sign_fixed', 0)}, invalid points discarded {counts.get('invalid', 0)}; "
                 + ", ".join(f"{k} {v}" for k, v in out["coord_source"].value_counts().items()))

    # Planting date: trial plot median (train) / meta Date_Planted (test) -> Location -> global
    tri = trial.set_index("Env")
    out["plant_date"] = pd.to_datetime(tri["plant_date"].reindex(out.index))
    out["plant_date_source"] = np.where(out["plant_date"].notna(), "trial_median", "missing")
    dp = L.find_col(m, "Date_Planted")
    if dp:
        use = out["plant_date"].isna() & m[dp].notna()
        out.loc[use, "plant_date"] = pd.to_datetime(m.loc[use, dp])
        out.loc[use, "plant_date_source"] = "meta"
    out["plant_doy"] = out["plant_date"].dt.day_of_year
    loc_doy = out[out["plant_date"].notna()].groupby("Location")["plant_doy"].median()
    glob_doy = float(out["plant_doy"].median()) if out["plant_doy"].notna().any() else 130.0
    for env in out.index[out["plant_date"].isna()]:
        loc, yr = out.at[env, "Location"], out.at[env, "Year"]
        if loc in loc_doy.index:
            doy, src = float(loc_doy[loc]), "location_fallback"
        else:
            doy, src = glob_doy, "global_fallback"
        if pd.notna(yr):
            out.at[env, "plant_date"] = pd.Timestamp(int(yr), 1, 1) + pd.Timedelta(days=round(doy) - 1)
            out.at[env, "plant_date_source"] = src
    out["plant_doy"] = out["plant_date"].dt.day_of_year.astype("Int64")
    out["harvest_date"] = pd.to_datetime(tri["harvest_date"].reindex(out.index))
    out["harvest_doy"] = out["harvest_date"].dt.day_of_year.astype("Int64")
    notes.append("planting date: " + ", ".join(f"{k} {v}" for k, v in out["plant_date_source"].value_counts().items()))

    # Irrigation, previous crop, treatment
    col = L.find_col(m, "Irrigated")
    raw = m[col] if col else pd.Series(np.nan, index=out.index)
    out["irrigated"] = raw.map(map_irrigated).astype(float)
    maps = {"irrigated": value_map(raw, out["irrigated"])}
    col = L.find_col(m, "Previous_Crop")
    raw = m[col] if col else pd.Series(np.nan, index=out.index)
    out["previous_crop"] = raw.map(map_previous_crop)
    maps["previous_crop"] = value_map(raw, out["previous_crop"])
    col = L.find_col(m, "Treatment")
    raw = m[col] if col else pd.Series(np.nan, index=out.index)
    out["treatment"] = raw.astype(object).where(raw.notna(), None)
    out["treatment_cat"] = raw.map(map_treatment)
    maps["treatment"] = value_map(raw, out["treatment_cat"])

    # Season comments + keyword flags
    com = L.find_cols(m, "Issue")
    text = (m[com].astype("string").apply(lambda r: " | ".join(v.strip() for v in r.dropna() if v.strip()), axis=1)
            if com else pd.Series("", index=out.index))
    out["season_comments"] = text.where(text.str.len() > 0, None)
    out["has_comments"] = out["season_comments"].notna()
    low = out["season_comments"].fillna("").str.lower() + " "
    for flag, words in COMMENT_FLAGS.items():
        out[flag] = low.apply(lambda s, w=words: any(k in s for k in w)).astype(int)
    notes.append("comment flags (Envs): " + ", ".join(f"{f} {int(out[f].sum())}" for f in COMMENT_FLAGS)
                 + f"; Envs with comments {int(out['has_comments'].sum())}")

    feature_cols = ["split", "Year", "Location", "has_meta", "lat", "lon", "coord_source", "plant_date",
                    "plant_doy", "plant_date_source", "harvest_date", "harvest_doy", "irrigated",
                    "previous_crop", "treatment", "treatment_cat", "has_comments", *COMMENT_FLAGS,
                    "season_comments"]
    env_meta = out[feature_cols].reset_index()

    # Full version: every original meta column (snake_case), admin columns included
    full = m.drop(columns=[c for c in ("Location", "Year") if c in m.columns])
    full.columns = [f"meta_{snake_case(c)}" for c in full.columns]
    full = full.loc[:, ~full.columns.duplicated()]
    env_meta_full = env_meta.join(full, on="Env")
    admin = [c for c in m.columns if any(norm(c).startswith(norm(p)) for p in ADMIN_PREFIXES)]
    notes.append(f"meta: admin columns left out of env_meta (kept in env_meta_full): {', '.join(admin) or 'none'}")
    for c in env_meta_full.columns:            # mixed-type object columns -> text for parquet
        if env_meta_full[c].dtype == object:
            env_meta_full[c] = env_meta_full[c].map(lambda v: None if pd.isna(v) else str(v))
    return env_meta, env_meta_full, maps


# ------------------------------------------------------------------------------------------
# 2c-2 Soil
# ------------------------------------------------------------------------------------------
def clean_soil(envs: pd.DataFrame, soil: pd.DataFrame | None, env_meta: pd.DataFrame,
               notes: list[str]) -> pd.DataFrame:
    base = envs[["Env", "Location", "Year"]].set_index("Env")
    if soil is None:
        notes.append("soil: no soil files found")
        out = base.copy()
        for c in SOIL_CORE:
            out[c] = np.nan
        out["soil_texture"], out["soil_source"], out["soil_source_env"] = None, "missing", None
        return out.reset_index()

    text = set(L.soil_text_columns(soil)) | {"Year", "Location"}
    num_cols = [c for c in soil.columns if c not in text and pd.api.types.is_numeric_dtype(soil[c])]
    rename, used = {}, set()
    for c in num_cols:
        core = next((k for k, test in SOIL_CORE.items() if test(norm(c)) and k not in used), None)
        rename[c] = core or f"soil_{snake_case(c)}"
        if core:
            used.add(core)
    missing_core = [k for k in SOIL_CORE if k not in used]
    if missing_core:
        notes.append(f"soil: core columns not found in the files: {', '.join(missing_core)}")
    tex = next((c for c in soil.columns if norm(c) == "texture"), None)
    s = soil[soil["Env"].notna()].rename(columns=rename)
    num = list(rename.values())
    agg = s.groupby("Env")[num].mean()
    agg["soil_texture"] = s.groupby("Env")[tex].first() if tex else None
    multi = int((s["Env"].value_counts() > 1).sum())
    notes.append(f"soil: {multi} Envs had more than one row (numeric columns averaged, first Texture kept)")
    for c in SOIL_CORE:
        if c not in agg.columns:
            agg[c] = np.nan

    out = base.join(agg, how="left")
    out["soil_source"] = np.where(out[list(SOIL_CORE)].notna().any(axis=1), "measured", "missing")
    out["soil_source_env"] = np.where(out["soil_source"] == "measured", out.index, None)
    measured = out[out["soil_source"] == "measured"]
    value_cols = [c for c in agg.columns if c != "soil_texture"]

    # 1. same Location, other years (mean)
    loc_mean = measured.groupby("Location")[value_cols].mean()
    loc_tex = measured.groupby("Location")["soil_texture"].agg(lambda x: x.dropna().iloc[0] if x.notna().any() else None)
    need = (out["soil_source"] == "missing") & out["Location"].isin(loc_mean.index)
    out.loc[need, value_cols] = loc_mean.loc[out.loc[need, "Location"]].to_numpy()
    out.loc[need, "soil_texture"] = out.loc[need, "Location"].map(loc_tex)
    out.loc[need, "soil_source"] = "same_location"
    out.loc[need, "soil_source_env"] = out.loc[need, "Location"] + "_*"

    # 2. nearest measured Env within 100 km
    coords = env_meta.set_index("Env")[["lat", "lon"]]
    mc = coords.reindex(measured.index).dropna()
    for env in out.index[out["soil_source"] == "missing"]:
        if env not in coords.index or coords.loc[env].isna().any() or mc.empty:
            continue
        d = haversine_km(coords.at[env, "lat"], coords.at[env, "lon"], mc["lat"].to_numpy(), mc["lon"].to_numpy())
        i = int(np.argmin(d))
        if d[i] <= SOIL_NEAREST_KM:
            src = mc.index[i]
            out.loc[env, value_cols] = measured.loc[src, value_cols].to_numpy()
            out.loc[env, "soil_texture"] = measured.at[src, "soil_texture"]
            out.loc[env, "soil_source"] = "nearest"
            out.loc[env, "soil_source_env"] = f"{src} ({d[i]:.0f} km)"
    notes.append("soil source: " + ", ".join(f"{k} {v}" for k, v in out["soil_source"].value_counts().items())
                 + ". Soil from another year of the same field is environment data (no yields), so allowed.")
    test_missing = out[(envs.set_index("Env")["split"] == "test") & (out["soil_source"] == "missing")]
    if len(test_missing):
        notes.append(f"soil: test Envs still without soil: {', '.join(test_missing.index)}")
    core_first = ["Location", "Year", "soil_source", "soil_source_env", *SOIL_CORE, "soil_texture"]
    rest = [c for c in out.columns if c not in core_first]
    out = out[core_first + rest]
    out["soil_texture"] = out["soil_texture"].map(lambda v: None if pd.isna(v) else str(v))
    out["soil_source_env"] = out["soil_source_env"].map(lambda v: None if pd.isna(v) else str(v))
    return out.reset_index()


# ------------------------------------------------------------------------------------------
# 2c-3 Weather
# ------------------------------------------------------------------------------------------
def fill_short_gaps(s: pd.Series, max_gap: int = MAX_INTERP_GAP) -> tuple[pd.Series, int, list[int]]:
    """Linear interpolation of NaN runs of <= max_gap days that have data on both sides."""
    na = s.isna()
    if not na.any():
        return s, 0, []
    run_id = (na != na.shift()).cumsum()
    run_len = na.groupby(run_id).transform("size")
    inside = na & s.ffill().notna() & s.bfill().notna()
    fillable = inside & (run_len <= max_gap)
    long_runs = [int(n) for rid, n in run_len[na & ~fillable].groupby(run_id[na & ~fillable]).first().items()]
    filled = s.where(~fillable, s.interpolate(limit_area="inside"))
    return filled, int(fillable.sum()), long_runs


def clean_weather(envs: pd.DataFrame, env_meta: pd.DataFrame, seasons: dict, full: dict,
                  notes: list[str]) -> pd.DataFrame:
    plant = env_meta.set_index("Env")["plant_date"]
    split_of = envs.set_index("Env")["split"]
    pieces, from_full, no_wx, long_gaps = [], [], [], []
    n_filled = n_clip_t = n_clip_p = 0
    by_env = {k: (d.groupby("Env") if d is not None else None) for k, d in seasons.items()}
    by_env_full = {k: (d.groupby("Env") if d is not None else None) for k, d in full.items()}
    cols = ["Date", *WEATHER_KEEP]

    for env in envs["Env"]:
        sp = split_of[env]
        p = plant.get(env)
        g, gf = by_env.get(sp), by_env_full.get(sp)
        d = g.get_group(env)[cols] if g is not None and env in g.groups else None
        if pd.isna(p) or (d is None and (gf is None or env not in gf.groups)):
            no_wx.append(env)
            continue
        start, end = p + pd.Timedelta(days=WINDOW[0]), p + pd.Timedelta(days=WINDOW[1])
        if gf is not None and env in gf.groups and (d is None or d["Date"].min() > start or d["Date"].max() < end):
            f = gf.get_group(env)[cols]
            f = f[(f["Date"] >= start) & (f["Date"] <= end)]
            add = f if d is None else f[~f["Date"].isin(d["Date"])]
            if len(add):
                d = add if d is None else pd.concat([d, add])
                from_full.append(env)
        d = d.dropna(subset=["Date"]).drop_duplicates("Date").sort_values("Date")
        d = d[(d["Date"] >= start) & (d["Date"] <= end)]
        if d.empty:
            no_wx.append(env)
            continue
        d = d.set_index("Date").reindex(pd.date_range(d["Date"].min(), d["Date"].max(), freq="D"))
        d.index.name = "Date"
        if "T2M_MAX" in d:
            m = d["T2M_MAX"] > 50
            n_clip_t += int(m.sum())
            d.loc[m, "T2M_MAX"] = np.nan
        if "PRECTOTCORR" in d:
            m = d["PRECTOTCORR"] < 0
            n_clip_p += int(m.sum())
            d.loc[m, "PRECTOTCORR"] = np.nan
        for c in WEATHER_KEEP:
            if c not in d:
                d[c] = np.nan
                continue
            d[c], n, runs = fill_short_gaps(d[c])
            n_filled += n
            long_gaps += [(env, c, r) for r in runs]
        d = d.reset_index()
        d.insert(0, "Env", env)
        d["DAP"] = (d["Date"] - p).dt.days
        pieces.append(d)

    if not pieces:
        notes.append("weather: no weather files found")
        return pd.DataFrame(columns=WEATHER_OUT)
    w = pd.concat(pieces, ignore_index=True)
    w["DOY"] = w["Date"].dt.day_of_year
    tmax, tmin = w["T2M_MAX"].clip(upper=30), w["T2M_MIN"].clip(lower=10)
    w["GDD"] = ((tmax + tmin) / 2 - 10).clip(lower=0)
    es = 0.6108 * np.exp(17.27 * w["T2M"] / (w["T2M"] + 237.3))
    w["VPD"] = es * (1 - w["RH2M"] / 100)
    for name, cond, src in (("hot30", w["T2M_MAX"] > 30, "T2M_MAX"), ("hot35", w["T2M_MAX"] > 35, "T2M_MAX"),
                            ("dry_day", w["PRECTOTCORR"] < 1, "PRECTOTCORR")):
        w[name] = cond.astype(float).where(w[src].notna())
    w["cum_GDD"] = w["GDD"].where(w["DAP"] >= 0, 0).fillna(0).groupby(w["Env"]).cumsum()
    w = w[WEATHER_OUT].sort_values(["Env", "Date"]).reset_index(drop=True)

    notes.append(f"weather: {w['Env'].nunique()} Envs, DAP {WINDOW[0]}..{WINDOW[1]}; "
                 f"{len(from_full)} Envs extended from full_year (-999 counts are in the loader notes above); "
                 f"impossible values cleared: T2M_MAX>50 {n_clip_t}, PRECTOTCORR<0 {n_clip_p}; "
                 f"short gaps (<= {MAX_INTERP_GAP} days) interpolated: {n_filled:,} values; "
                 f"longer gaps left NaN: {len(long_gaps)}")
    notes.append(f"weather: radiation variables dropped (incomplete in 2026 after Aug 30 / Sep 6): "
                 f"{', '.join(RADIATION)}")
    train_no = [e for e in no_wx if split_of[e] == "train"]
    test_no = [e for e in no_wx if split_of[e] == "test"]
    notes.append(f"weather: training Envs with no weather: {len(train_no)}"
                 + (f" ({', '.join(train_no[:15])})" if train_no else "")
                 + f"; test Envs with no weather: {len(test_no)}" + (f" ({', '.join(test_no)})" if test_no else ""))
    if long_gaps:
        ex = "; ".join(f"{e} {c} {n} days" for e, c, n in long_gaps[:8])
        notes.append(f"weather: longest-gap examples: {ex}")
    test_envs = envs.loc[envs["split"] == "test", "Env"]
    short = []
    for env in test_envs:
        d = w[(w["Env"] == env) & w["DAP"].between(*TEST_COVER)]
        have = d.dropna(subset=["T2M", "PRECTOTCORR"])["DAP"].nunique()
        if have < TEST_COVER[1] - TEST_COVER[0] + 1:
            short.append(f"{env} ({have} of {TEST_COVER[1] - TEST_COVER[0] + 1} days)")
    if len(test_envs):
        notes.append(f"weather: test Envs NOT covering DAP {TEST_COVER[0]}-{TEST_COVER[1]}: "
                     + (", ".join(short) if short else "none"))
    w.attrs["test_short"] = short
    return w


# ------------------------------------------------------------------------------------------
# 2c-4 EC
# ------------------------------------------------------------------------------------------
def clean_ec(envs: pd.DataFrame, ec: pd.DataFrame | None, notes: list[str]) -> pd.DataFrame:
    base = envs[["Env", "Location", "Year"]].set_index("Env")
    if ec is None:
        notes.append("EC: no EC files found")
        out = base.copy()
        out["ec_source"] = "missing"
        return out.reset_index()
    cols = [c for c in ec.columns if c not in ("Env", "Location", "Year")]
    e = ec[ec["Env"].notna()].groupby("Env")[cols].mean()
    miss = e.isna().mean()
    const = e.nunique(dropna=True) <= 1
    drop = sorted(set(miss[miss > 0.5].index) | set(const[const].index))
    notes.append(f"EC: {len(cols)} columns; dropped {len(drop)} constant or > 50% missing"
                 + (f" ({', '.join(drop[:12])}{' ...' if len(drop) > 12 else ''})" if drop else ""))
    keep = [c for c in cols if c not in drop]
    out = base.join(e[keep], how="left")
    out["ec_source"] = np.where(out[keep].notna().any(axis=1), "measured", "missing") if keep else "missing"
    meas = out[out["ec_source"] == "measured"]
    loc_mean = meas.groupby("Location")[keep].mean()
    need = (out["ec_source"] == "missing") & out["Location"].isin(loc_mean.index)
    if keep and need.any():
        out.loc[need, keep] = loc_mean.loc[out.loc[need, "Location"]].to_numpy()
        out.loc[need, "ec_source"] = "same_location"
    notes.append("EC source: " + ", ".join(f"{k} {v}" for k, v in out["ec_source"].value_counts().items()))
    test_missing = out[(envs.set_index("Env")["split"] == "test") & (out["ec_source"] != "measured")]
    if len(test_missing):
        notes.append("EC: test Envs not measured: " + ", ".join(f"{e} ({s})" for e, s in test_missing["ec_source"].items()))
    out = out[["Location", "Year", "ec_source", *keep]]
    return out.reset_index()


# ------------------------------------------------------------------------------------------
# 2c-5 Combined table
# ------------------------------------------------------------------------------------------
TRIAL_COLS = ["env_n_hybrids", "env_n_plots", "env_rep_r", "env_flag_small", "env_flag_const"]


def env_table(envs, env_meta, env_soil, trial, env_ec, template, notes) -> pd.DataFrame:
    """One row per Env (train + test). env_yield_mean/sd are left out on purpose: they are the
    Env's own yields and must never become a model input."""
    t = env_meta.drop(columns=["season_comments"]).set_index("Env")
    soil = env_soil.set_index("Env")[["soil_source", *SOIL_CORE, "soil_texture"]]
    t = t.join(soil)
    t = t.join(trial.set_index("Env")[TRIAL_COLS])
    ec = env_ec.set_index("Env")["ec_source"]
    t["ec_source"] = ec.reindex(t.index).fillna("missing")
    t["has_ec"] = t["ec_source"] != "missing"
    train = t[t["split"] == "train"]
    first_year = train.groupby("Location")["Year"].min()
    t["has_history"] = [bool(loc in first_year.index and first_year[loc] < yr) if pd.notna(yr) else False
                        for loc, yr in zip(t["Location"], t["Year"])]
    t = t.reset_index().sort_values(["split", "Env"], ascending=[False, True]).reset_index(drop=True)
    if template is not None:
        tenv = set(template["Env"].str.strip())
        counts = t[t["Env"].isin(tenv)]["Env"].value_counts()
        bad = sorted(tenv - set(counts[counts == 1].index))
        notes.append(f"env_table: template Envs with exactly one row: {len(tenv) - len(bad)} of {len(tenv)}"
                     + (f"; PROBLEM: {', '.join(bad)}" if bad else ""))
    test = t[t["split"] == "test"]
    if len(test):
        only_train = [c for c in t.columns if c not in TRIAL_COLS and t.loc[t.split == "train", c].notna().any()
                      and test[c].isna().all()]
        notes.append("env_table: columns empty for every test Env (besides trial info): "
                     + (", ".join(only_train) if only_train else "none"))
        notes.append(f"env_table: test Locations with no earlier history: "
                     f"{', '.join(test.loc[~test['has_history'], 'Env']) or 'none'}")
    return t


# ------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    ap.add_argument("--report-file", type=Path, default=None)
    a = ap.parse_args(argv)

    trial_path = a.out_dir / ENV_TRIAL_INFO
    if not trial_path.exists():
        print(f"ERROR: {trial_path} not found. Run 02_cleaners/clean_yield.py first.")
        return 1
    trial = pd.read_parquet(trial_path)
    template = pd.read_parquet(a.out_dir / TEMPLATE_KEYS) if (a.out_dir / TEMPLATE_KEYS).exists() else None

    files = {s: {k: None for k in ("meta", "soil", "seasons", "full", "ec")} for s in ("train", "test")}
    for s in ("train", "test"):
        files[s]["meta"] = L.load_meta(s, a.raw_dir)
        files[s]["soil"] = L.load_soil(s, a.raw_dir)
        files[s]["seasons"] = L.load_weather(s, "seasons_only", a.raw_dir)
        files[s]["full"] = L.load_weather(s, "full_year", a.raw_dir)
        files[s]["ec"] = L.load_ec(s, a.raw_dir)
    if all(v is None for s in files.values() for v in s.values()):
        msg = ("SKIPPED: no farm files (meta, soil, weather, EC) in data/raw yet. "
               "Add them and run this step again.")
        print(msg)
        write_section("Farm cleaning (step 2c)", msg, a.report_file)
        return 0

    notes: list[str] = []
    for s in files.values():
        for d in s.values():
            if d is not None:
                notes += d.attrs.get("notes", [])
    envs = env_list(trial, template, files["test"]["meta"])
    meta = concat_splits(files["train"]["meta"], files["test"]["meta"])
    soil = concat_splits(files["train"]["soil"], files["test"]["soil"])
    ec = concat_splits(files["train"]["ec"], files["test"]["ec"])

    env_meta, env_meta_full, maps = clean_meta(envs, meta, trial, notes)
    env_soil = clean_soil(envs, soil, env_meta, notes)
    weather = clean_weather(envs, env_meta,
                            {s: files[s]["seasons"] for s in files}, {s: files[s]["full"] for s in files}, notes)
    env_ec = clean_ec(envs, ec, notes)
    table = env_table(envs, env_meta, env_soil, trial, env_ec, template, notes)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    env_meta.to_parquet(a.out_dir / ENV_META, index=False)
    env_meta_full.to_parquet(a.out_dir / ENV_META_FULL, index=False)
    env_soil.to_parquet(a.out_dir / ENV_SOIL, index=False)
    weather.to_parquet(a.out_dir / WEATHER_DAILY, index=False)
    env_ec.to_parquet(a.out_dir / ENV_EC, index=False)
    table.to_parquet(a.out_dir / ENV_TABLE, index=False)

    n_train, n_test = int((envs.split == "train").sum()), int((envs.split == "test").sum())
    print(f"Envs: {n_train} train + {n_test} test")
    for n in notes:
        print(f"  - {n}")
    print(f"weather_daily: {len(weather):,} rows; env_table: {len(table)} rows x {table.shape[1]} columns")

    body = "\n".join(
        [f"Envs: {n_train} train + {n_test} test.", ""] + [f"- {n}" for n in notes]
        + ["", "Value maps (raw -> normalised, number of Envs):", ""]
        + sum(([f"**{k}**", "", md_table(v[:25]), ""] for k, v in maps.items()), [])
        + [f"Outputs: env_meta {env_meta.shape}, env_soil {env_soil.shape}, weather_daily {weather.shape}, "
           f"env_ec {env_ec.shape}, env_table {table.shape}."])
    write_section("Farm cleaning (step 2c)", body, a.report_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
