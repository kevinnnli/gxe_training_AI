# Step 6: G×E models

This folder has two parts:
- **Part A: the prediction models M1–M4** that make the 2026 scores (spec `STEPS_6_7_8_SPEC.md`);
- **Part B: the statistical G×E analysis** (how big G×E is, stability, AMMI), further down.

## Part A: prediction models

Every model is one function, `fit_predict(train_df, test_df, ctx) -> one score per test row`. It is
judged on the step-4 bench and kept only if it beats the current best (gain > 0, `p_better` ≥ 0.90).
Models predict a **within-field score**, never Mg/ha; that conversion happens at the very end.

| File | Model | Idea |
|---|---|---|
| `m1_gauss.py` | M1 Gaussian DNA | Hybrids with similar DNA yield alike. Same score in every field: pure G |
| `m2_lgbm.py` | M2 LightGBM | Trees on all step-5 features, so "this DNA" × "this farm's weather" can interact (G×E) |
| `m3_ranker.py` | M3 PyTorch ranker | Learns a DNA profile and a farm profile; trained directly on the within-field Pearson |
| `m4_reaction_norm.py` | M4 reaction norm | Ridge on DNA-kernel features × farm PCs: the classic statistical G×E model, compressed |
| `mcommon.py` | shared | inner validation, seed averaging, feature-table access, `predict_2026()` |
| `registry.py` | shared | `results/06_models.json`: the chosen run of each model, for step 8 |

Rules every model follows:
- **Inner validation:** settings (number of trees, epochs, the small tuning grid, ridge alpha) are
  picked on the **latest even training year** of each fold (N2024 → 2022), scored by mean
  within-field r, then the model is refitted on all training years. The test year is never used.
- **Seeds:** M2 and M3 run 5 seeds (42–46); the prediction is the mean of the seeds' within-field
  z-scores. M1 and M4 are deterministic.
- **Outputs:** bench OOF → `outputs/bench/oof/<run>.parquet`; 2026 → `outputs/preds_2026/<run>.parquet`
  (`row_id, Env, Hybrid_canon, score`, every template row, no NaN).

Run order: `m1_gauss.py` → `m2_lgbm.py --ablation --twin --flw-only` → `m3_ranker.py --variants`
→ (`m4_reaction_norm.py`, needs the farm features) → step 7/8.

### Results on the real data (features: DNA + novelty; farm files not in yet)

| Run | BENCH | 2026-weighted | new farms | Notes |
|---|---|---|---|---|
| M1 Gaussian DNA, λ 0.3 | 0.2426 | 0.2773 | 0.2927 | λ 0.1 (0.2401) and 1.0 (0.2370) both lose. Old 75%-hidden folds: 0.2464 (prototype reproduced) |
| M2 LightGBM, DNA + novelty | 0.2452 | 0.2845 | 0.2953 | +0.0023 vs M1, p 0.83: not significant alone. Novelty features kept (removing them costs 0.0034, p 0.99) |
| M3 ranker, no MSE term | 0.2447 | 0.2856 | 0.3064 | beats the base M3 with MSE (0.2428) with p 1.00 |
| M4 | — | — | — | needs the farm features |

The DNA score dominates M2 (43% of the gain; top 30 in `results/06_m2_importance.csv`). The
models are only partly alike (per-field correlation 0.86–0.92), which is why blending helps
(step 8: M2 + M3 = 0.2519, plus shrinkage 0.2544). Spec M1 variants (b)/(c), a teammate's
multi-kernel model, are not built: this project builds its own models. Twin weights (M2), the
k / x_rel variants (M3), the `flw_*` check and M4 wait for the farm files.

## Part B: statistical G×E analysis

**Input:** `data/processed/yield_clean.parquet` and `env_trial_info.parquet` from step 2a. The within-field
z-score target comes from `common/targets.py` (the same `z` that step 3 chose).

**Run:** `python 06_mathematical_model_GXE/run_gxe_analysis.py` (about 20 s)

## The model

    Y_ij = μ + G_i + E_j + (GE)_ij + ε_ij

| Term | Meaning |
|---|---|
| `G_i` | how good hybrid *i* is on average |
| `E_j` | how good field *j* is (doesn't affect the score, which ranks hybrids inside each field) |
| `(GE)_ij` | how much hybrid *i* beats or misses its average in field *j* |
| `ε_ij` | plot noise, measured from replicate plots |

Most analysis uses the within-field z-score, because that's the scale the competition scores.

## Files

| File | Role |
|---|---|
| `gxe_stats.py` | All the statistics as plain functions (DataFrame in, results out). No file reading, so the same code can run inside a validation fold. |
| `run_gxe_analysis.py` | Runs everything on 2014–2025 and writes the outputs below. |

## Methods used, and why

| Proposal item | Method here | Notes |
|---|---|---|
| Overall genotype performance | Additive fit, then shrinkage (`mean_perf`) | Hybrids seen in few fields are pulled toward average, so luck can't top the ranking |
| Environmental effects | Field effect `E_j`, yield SD, **representativeness** | Representativeness = how much a field ranks hybrids like all the others |
| Size of G×E | ANOVA-style variance split per year | The data is too sparse across years (6.7% filled) to pool reliably |
| Consistency / stability | G×E spread `ge_sd`, Wricke ecovalence, Finlay–Wilkinson slope | Slope above 1: gains most on good fields. Below 1: holds up on poor fields |
| Stability-adjusted ranking | `S = mean_perf − λ·ge_sd`, for λ = 0, 0.5, 1 | λ = 0 is for submissions. λ > 0 is for reporting. A consistently poor hybrid still ranks low |
| Uncertainty | `perf_se`, the standard error of the shrunk mean | Larger for hybrids seen in few fields |
| Adaptation (AMMI) | AMMI per year with missing cells filled by EM-SVD; biplots | Classic AMMI needs a full table, so it runs on each year's well-filled part |
| GGE biplot | not built | Shows the same information as the AMMI biplots, so it adds nothing here |
| PCA, factor-analytic model | next stages | They need DNA and weather features (step 5) to predict new hybrids at new fields |

## Results on 2014–2025 (`results/06_gxe_report.md`)

- **Within-field variance:** about 27% genotype, 13% G×E and 60% plot noise (per-year medians).
- **Best possible r:**
  - a perfect genotype-only model would reach about **0.52**;
  - adding perfect G×E would raise that to about **0.63**.
  - For comparison, the 2024 winner scored 0.45.
- **G×E is a learnable pattern, not pure noise:** G×E in hidden cells is predicted with r ≈ 0.17
  from a 2-axis AMMI pattern. It's weak but real. Nearby fields cluster in the biplots (for
  example, the Texas fields group together and the Midwest fields group together).
- **Weird fields:** a few fields rank hybrids almost unlike all the others (representativeness
  ≤ 0). They include the small COH1 trials (22 hybrids), which also appear in 2026.

## Outputs

| File | Content |
|---|---|
| `results/06_variance_components.csv` | G / G×E / noise split per year (tracked) |
| `results/06_ammi_summary.csv` | AMMI fit, noise baseline and held-out test per year (tracked) |
| `results/06_gxe_report.md` | plain-English summary (tracked) |
| `outputs/06_gxe/hybrid_stability.csv` | 6,013 hybrids: performance, uncertainty, stability, ranks, profile |
| `outputs/06_gxe/env_effects.csv` | 321 fields: effect, spread, representativeness, planting date |
| `outputs/06_gxe/ammi_biplot_<year>.png`, `ammi_env_scores_<year>.csv` | which fields behave alike |

## Leakage note

This is analysis of past data only. When any of these numbers become inputs to a prediction
model, the functions in `gxe_stats.py` are re-run inside each validation fold on training
years only.

## Next, in this folder: the G×E prediction model

It's a factor-analytic model, `GE_ij ≈ λ_i · f_j`:
- the hybrid sensitivities `λ_i` are predicted from DNA (step 5a features);
- the field profiles `f_j` are predicted from weather and soil (step 5b features).

It's fitted on the baseline model's errors (the Gaussian DNA model) and kept only if the bench score (step 4)
goes up.
