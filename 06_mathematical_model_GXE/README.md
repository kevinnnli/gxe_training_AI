# Step 6: Mathematical G×E model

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
