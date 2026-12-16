# Step 2: cleaners

Each cleaner reads through the step 1 loaders. **Every dropped row and every filled value is
counted** in `docs/data_report.md`. Small or noisy fields are only flagged here, never dropped.

```bash
python 02_cleaners/clean_yield.py     # 2a  (--robust, --spatial optional)
python 02_cleaners/clean_dna.py       # 2b
python 02_cleaners/clean_farm.py      # 2c  (needs 2a's env_trial_info)
```

## 2a. Yields: `clean_yield.py`

| # | Plot filter | Real data |
|---|---|---|
| 1 | missing Env, Hybrid or yield | −10,211 |
| 2 | yield ≤ 0 | 0 |
| 3 | 0 plants (NA stand counts kept) | 0 |
| 4 | checks: `LOCAL…CHECK` names, hybrids with every trait NA | 0 (they have no yields, so filter 1 already removed them) |
| 5 | lodged plots are **kept**: lodging is genetic, and 2026 includes them | — |
| 6 | > 3 SD from the field's mean (`--robust`: median/MAD > 4, which would drop 754) | −1,446 |

Plots are then averaged per (Env, hybrid). A hybrid is **never** averaged across fields.

`--spatial` also writes `Yield_adj`: the hybrid's yield after removing replicate and block
effects. Blocks are shrunk, mixed-model style, because a hybrid that sits in one block can't
be separated from it by plain least squares. Later steps test whether it scores better than
the raw mean. Correlation with the raw mean on the real data: 0.99.

| Output | Rows | Content |
|---|---|---|
| `yield_clean.parquet` | 128,051 | (Env, hybrid): yield, `n_reps`, replicate spread, parents, flowering / height / moisture / test weight / lodging / stand |
| `env_trial_info.parquet` | 321 | per field: size, yield mean / SD, planting and harvest date (median over plots), replicate agreement `env_rep_r`, flags |
| `template_keys.parquet` | 9,489 | 2026 rows with exact original strings, `row_id` order and canonical keys |

## 2b. DNA: `clean_dna.py`

1. Canonical names. 14 rows collide (A/B vs B/A); all 14 have identical genotypes. The first
   row is kept.
2. SNP QC: drop SNPs with > 20% missing (123 dropped), minor allele frequency < 0.01 (0) or
   std < 1e-3 (0).
3. Flag, but keep, hybrids with > 20% missing SNPs (63).
4. Fill gaps with the SNP mean.
5. Save `dna_raw01.parquet` (0/0.5/1 values) and `dna_std.parquet` (each SNP mean 0, SD 1),
   both **6,263 hybrids × 2,302 SNPs**, plus `dna_snp_info.parquet`.

98.5% of `yield_clean` rows have DNA. Using 2026 hybrids for the SNP means is allowed: it's DNA,
not yields.

## 2c. Farm: `clean_farm.py`

Processes the training fields and the 27 test fields together, so they get **the same
columns**. Every filled block has a `*_source` column.

| Output | Content |
|---|---|
| `env_meta.parquet` | Coordinates: corners → weather station → same field other years (swapped lat/lon and a missing minus sign are repaired). Planting date: plot median (train) or meta (test) → same field's usual date → overall median. Plus irrigation 1/0, previous crop (soybean / corn / wheat / fallow_other / unknown), treatment, comment flags (hail, drought, flood, wind, lodging, replant, herbicide) |
| `env_meta_full.parquet` | the same plus every original meta column, admin columns included |
| `env_soil.parquet` | lab soil (rows of one field averaged). Missing: same field other years → nearest field within 100 km → NaN. Core: pH, organic matter, sand / silt / clay, CEC, nitrate, P, K, Ca, Mg, salts |
| `weather_daily.parquet` | Env × day, 14 days before to 180 days after planting. `seasons_only`, extended from `full_year` where too short. -999 and impossible values → NaN. Gaps ≤ 3 days interpolated. **Radiation dropped** (2026 is missing it after Aug 30 / Sep 6). Adds `GDD`, `cum_GDD`, `VPD`, `hot30`, `hot35`, `dry_day`. Checks that every test field covers days 0–150 |
| `env_ec.parquet` | organisers' crop-model covariates. Constant or > 50%-missing columns dropped. Missing fields filled from the same field in other years |
| `env_table.parquet` | one row per field, train + test: meta + core soil + trial info + EC link + `has_history` |

`env_table` deliberately leaves out each field's own yield mean / SD. Those are targets, never
inputs.

**Status:** the farm files aren't downloaded yet, so 2c prints `SKIPPED` on the real data. It is
tested on fake files with the organisers' exact headers (`tests/synthetic.py`). Once the real
files are in, its report section in `docs/data_report.md` is the thing to read first.
