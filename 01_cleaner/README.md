# Step 1: Cleaner

**Input:** `data/raw/1_Training_Trait_Data_2014_2025.csv` (203,185 plot rows), plus the 2026
template if present.

**Run:** `python 01_cleaner/clean.py`

## Rules, in order

| # | Rule | Why |
|---|---|---|
| 1 | Drop plots with no field, hybrid or yield, or yield ≤ 0 | Nothing to learn from |
| 2 | Drop plots with 0 plants | A yield with no plants is a recording error |
| 3 | Drop local checks | A different variety in every field under the same name |
| 4 | Upper-case names, treat A/B = B/A | The same cross is written both ways |
| 5 | Drop plots more than 3 SD from their field's mean | Measurement errors |
| 6 | Average replicate plots | One row per (field, hybrid) |
| 7 | Add the field's size, mean and SD, plus a within-field z-score | Used by step 2 and the models |

Lodged plots are **kept**. Falling over is a genetic weakness, and it's part of the real yield.
Hybrids are never averaged across fields here, because that would erase G×E.

## Outputs (`data/processed/`)

| File | Rows | Content |
|---|---|---|
| `train_clean.parquet` | 128,051 | one row per (field, hybrid): yield, plot noise, secondary traits, z |
| `env_info.parquet` | 321 | one row per field: location, planting and harvest date, mean, SD |
| `test_template.parquet` | 9,489 | 2026 rows with normalised names (only if the template is present) |

`results/01_cleaning_report.csv` records how many rows each rule removed. On the current data:
10,211 with no yield and 1,446 outliers; 191,528 plots kept, giving 128,051 rows, 321 fields and
6,013 hybrids.
