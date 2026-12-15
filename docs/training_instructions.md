# How our models train

This file is the recipe every model in this repo follows. It starts where the cleaner
(`01_cleaner/clean.py`) stops. Folders are numbered in pipeline order (see `README.md`).
If code and this file disagree, fix one of them.

## 0. Words used here

| Word | Meaning |
|---|---|
| **Env** | One field in one year, e.g. `INH1_2014`. The unit the competition scores on. |
| **Hybrid** | One maize variety, written `PARENT1/PARENT2`. |
| **Training** | Fitting a formula's numbers so its predictions match past yields. |
| **Fold** | One practice exam: hide some data, train on the rest, score on the hidden part. |
| **Leakage** | The model seeing anything from the exam during training. It makes scores look better than they will be in 2026. |
| **z-score** | A yield as "SDs above or below its Env's average". |

## 1. Inputs

| File in `data/raw/` | Needed for | Status |
|---|---|---|
| `1_Training_Trait_Data_2014_2025.csv` | everything | have |
| `5_Genotype_Data_All_2014_2027_hybrids_2kSites_numeric.txt` | DNA models | have |
| `1_Submission_Template_2026.csv` | every submission (the cleaner skips it if missing) | get from the organisers' Drive |
| Training and 2026 meta / soil / weather / EC | G×E prediction model (step 8) | get from the organisers' Drive |

## 2. Step 1: clean (built: `01_cleaner/clean.py`)

```bash
python 01_cleaner/clean.py
```

It drops plots with missing or non-positive yield, plots with 0 plants and local checks. It
normalises names (upper case, A/B == B/A) and removes yields more than 3 SD from their Env's mean.
It then averages replicate plots.

**Output:** `data/processed/train_clean.parquet`, one row per (Env, hybrid), about 128k rows:

| Column | Use in training |
|---|---|
| `Env`, `Year` | grouping and fold splits |
| `Hybrid_canon` | **the hybrid key.** Join DNA and the template on this, never on raw `Hybrid` |
| `Parent1`, `Parent2` | parent effects (sorted order) |
| `Parent1_orig`, `Parent2_orig` | original order; `Parent2_orig` is usually the tester |
| `Yield_Mg_ha` | raw yield (mean of reps) |
| `n_reps` | how many plots were averaged |
| `yield_rep_var` | spread between replicate plots (plot noise, used by the G×E analysis) |
| flowering, height, moisture, test weight | averaged secondary traits, for later steps |
| `env_n_hybrids`, `env_mean`, `env_sd` | per-Env size and yield level |
| `z`, `z_usable` | within-Env z-score on all data (for analysis; models recompute it per fold) |

It also writes `data/processed/env_info.parquet` (one row per Env: location, planting date,
mean, SD) and, if the template is present, `data/processed/test_template.parquet`.

## 3. The target (built: `common/targets.py`)

```python
z, keep = within_env_zscore(train)   # z = (yield - Env mean) / Env SD
train = train.assign(z=z)[keep]
```

- **Why:** the score only looks at the ranking inside each Env. Raw yield mixes in "good field,
  bad field", which is noise for us.
- Envs with fewer than 10 hybrids or zero spread are skipped **as training targets only**.
  They are never dropped from scoring or from the 2026 template.

## 4. Step 3: turn DNA into numbers

The input is a matrix of hybrids × 2,425 SNPs coded 0 / 0.5 / 1.

1. Convert SNP row names with `canonical_hybrid()` so they match `Hybrid_canon`.
2. Drop SNPs with more than 20% missing values or a minor allele frequency below 0.01.
3. Fill each remaining gap with that SNP's average.
4. Standardise each SNP (subtract its mean, divide by its SD).

- **Inside a fold**, compute the missing-value shares, means and SDs from the training hybrids
  only.
- Using test hybrids' **DNA** is allowed. Using their **yields** is not.

## 5. Step 4: fit the model

**Training example = one hybrid.** Its target is its average z over all the Envs it was grown in,
before the test year.

```python
hy = train.groupby("Hybrid_canon").z.agg(["mean", "size"])
```

`size` (the number of Envs) says how much to trust that average.

**Model: kernel ridge on DNA similarity** (the current best family):

1. Similarity between hybrids i and j: `K = exp(-d_ij / median_d)`, where `d` is the squared
   distance between their SNP rows. `median_d` comes from training hybrids only, once per fold.
2. Fit: `KernelRidge(alpha=lam, kernel="precomputed").fit(K_train, y_train)`. Larger `lam` means
   more cautious predictions.
3. Possible extension: mix several similarity kernels (Gaussian, additive, dominance,
   shared-parent) and weight hybrids by `n`. Keep it only if the bench score rises.

## 6. Step 5: predict

- A test hybrid's prediction is its similarity to the training hybrids, multiplied by the fitted
  weights.
- A test hybrid with no DNA gets 0, meaning average.
- To convert to Mg/ha: `Yield = training mean yield + z × median within-Env SD`, clipped to 1–25.
  This doesn't change the score (only the ranking within each Env matters), but the file must
  look realistic.

## 7. Step 6: grade

**Bench (to add): 8 folds, mostly unseen hybrids, like 2026.**

| Type | Test year | Train on | Extra |
|---|---|---|---|
| Natural | 2018, 2020, 2022, 2024 | all earlier years | these years already have about 90% new hybrids |
| Masked | 2019, 2021, 2023, 2025 | all earlier years | hide 75% of the test hybrids (seed 42) from **every** training year |

- **Score:** the within-Env Pearson r for each Env, averaged over Envs, then averaged over the
  8 folds. This is **OVERALL**.
- Don't test on 2023 or 2025 without masking: 99.9% of their hybrids were already seen the
  year before, so the score rewards memorising. **Make decisions on OVERALL.**
- **Known results** (prototype, OVERALL): parent-average baseline 0.191; DNA ridge about 0.19;
  Gaussian kernel (`lam=0.3`) **0.246**.

## 8. Step 7: decide, then log

1. Change **one thing** (a feature, a setting or a model).
2. Rerun the bench.
3. Keep the change only if OVERALL goes up.
4. Append a row to `results/experiment_log.csv`, even if the change failed.

Pick settings such as `lam` from the bench, never from the EvalAI leaderboard.

## 9. Step 8: add the farm (G×E), once the farm files are in

`02_mathematical_model_GXE/` already holds the statistical G×E analysis (variance split, stability,
AMMI). Its report, `results/02_gxe_report.md`, estimates how much G×E could add. The G×E
**prediction** model described below goes into the same folder.

The goal is to explain why a hybrid's rank changes from farm to farm. Each step below is kept
only if OVERALL goes up.

1. **Farm features**, one row per Env:
   - weather by days after planting (early / flowering / grain fill): heat units, days above
     30 °C and 35 °C, rain, dry spells, VPD;
   - soil, latitude and longitude, irrigation, planting date;
   - the EC file compressed to about 15 numbers.

   Use only weather variables and dates that also exist in the 2026 files: weather ends Nov 9,
   solar radiation ends Sept 6, PAR/DNI end Aug 30.
2. **Flowering timing:** predict each hybrid's days to silking from its DNA, then look up the
   weather around its own flowering date at each farm.
3. **Models:**
   - LightGBM on the DNA score, about 100 DNA summary numbers, farm features and flowering
     features;
   - a DNA × farm kernel;
   - a small neural ranker.
4. **Ensemble:** z-score each model's predictions within each Env, then average them with equal
   weights.

## 10. Step 9: final model and submission

1. Retrain on all of 2014–2025 with the chosen settings.
2. Predict every row of the template.
3. Convert to Mg/ha.
4. Write `outputs/submissions/sub_<model>.csv` and check it (all template rows, no NA).
5. The team agrees before anything goes to EvalAI. There are 5 submissions in total.

## 11. Leakage rules (do not break)

- Train only on years before the test year.
- In masked folds, hidden hybrids are removed from **all** training years.
- Every mean, SD, SNP filter, PCA, scaler and median distance is computed inside the fold, from
  training data.
- Never use test-year yields or traits, and never use outside 2026 weather.
- External data must have been public before 2026-02-01. Log it in `DATA_PROVENANCE.md`.
