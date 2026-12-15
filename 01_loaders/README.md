# Step 1: loaders

`loaders.py` has one function per file type. Every later step reads the raw files through
these, never directly.

| Function | Returns |
|---|---|
| `load_trait()` | plot yields, 26 original columns, dates parsed, plus `Plant_DOY` and `Harvest_DOY` |
| `load_dna()` | hybrids × SNPs, float32 0 / 0.5 / 1. Names upper-cased but **not yet** canonical. Fails if fewer than 2,000 SNPs are read |
| `load_meta(split)` | field info per Env; `split` = `"train"` or `"test"` (test also has `Date_Planted`) |
| `load_soil(split)` | soil lab results (an Env can have several rows) |
| `load_weather(split, version)` | daily weather, `seasons_only` or `full_year`; -999 becomes NaN |
| `load_ec(split)` | crop-model covariates; `attrs["ec_map"]` splits each column into variable and stage |
| `load_template()` | the 2026 rows: exact original strings and row order kept, `row_id` 0…n−1 |

## Rules

- **Read only.** Loaders never drop rows or change values. Text that can't be read as a number
  becomes NaN and is counted in `df.attrs["notes"]`.
- **Keys added everywhere:**
  - `Env` (spaces stripped), `Location`, `Year` (the file's `Year` is checked against the Env);
  - `Hybrid_orig_str`, `Hybrid_clean`, `Hybrid_canon` (A/B == B/A), `Parent1`/`Parent2`
    (sorted) and `Parent1_orig`/`Parent2_orig` (original order; `Parent2_orig` is usually the
    tester).
- **Long headers** such as `Weather_Station_Latitude (in decimal numbers NOT DMS)` are found by
  prefix (`find_col`), not by their full text.
- The name helpers (`clean_name`, `split_parents`, `canonical_hybrid`, `location_of`,
  `year_of`, `snake_case`) are in `common/keys.py`. Every step uses them.

## Key-matching report

```bash
python 01_loaders/loaders.py --report
```

Loads everything and writes "Key matching (step 1)" in `docs/data_report.md`. It covers:

- loader notes;
- which Envs are missing from meta / soil / weather / EC;
- DNA coverage of the trait rows and the template;
- test fields with no history;
- how new the 2026 hybrids are (seen / both parents seen / one / none);
- the snake_case column map.
