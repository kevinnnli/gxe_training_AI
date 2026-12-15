# Step 5: Feature builders

**Input:** steps 2a–2c outputs. **Run:** `python 05_features/build.py` (`--force`, `--only M2021`).
**Output:** `data/processed/features/<fold>.parquet` for every bench fold plus `F2026` (trained on
2014–2025, applied to the template). Key `Env, Hybrid_canon, role` (train / test), then the features.
Tables are cached and rebuilt only when a builder version, the fold or an input file changes.

## The one rule: no peeking

Anything learned from yields is fitted on the fold's training rows only. On **training rows** a
yield-trained feature must not know that row's own yield, otherwise the step-6 model over-trusts it.
So training rows get **out-of-fold (OOF)** values: hybrids are split into 5 groups, and a row's
value comes from fits that never saw its group. Test rows use a fit on all training rows.
`tests/test_steps_3_4_5.py` checks this exactly: it shuffles one group's yields and verifies that
group's features do not move.

| File | Features | Yield-trained? |
|---|---|---|
| `dna_feats.py` (5a) | `dna_gauss` (DNA kernel model), `dna_pc1..100`, `het_rate`, `parent1/2_gca`, `parent_dna_mean1/2`, `tester`, `dna_trait_silk/height/moist` | gauss, gca, parent means, traits → OOF |
| `farm_feats.py` (5b) | per field: weather in 5 growth windows set by heat units (GDD), static (lat, lon, planting day, irrigation, soil…), `ec_svd1..15` | no |
| `flowering.py` (5c) | each hybrid's predicted flowering day on each farm (`pred_silk_dap`) and the weather around flowering (`flw_*`) and grain fill (`gfill_*`), plus `*_rel` = difference from the field average | flowering model → OOF |
| `novelty.py` (5d) | `sim_max`, `sim_top5` (DNA similarity to training hybrids), `parents_seen`, `is_seen` | no |
| `twins.py` (5e) | `env_novelty`; `features/twins/<fold>.parquet` = each test field's 20 most similar training fields; `twin_weight()` gives a weight per training row | no |

## Reports

- `results/05_feature_report.csv`: per fold rows, features, all-NaN columns, flowering checks
  (`heldout_r_gdd_to_silk`, `env_r_pred_silk_dap`), what was skipped and why.
- `results/05_oof_check.csv`: for each yield-trained feature, within-field r with yield on train
  rows vs test rows. A much higher train r would mean leakage. Real data: `dna_gauss` .336 / .274,
  `parent_dna_mean1` .290 / .226, GCA ≈ .16 / .15: no leak.

Farm, flowering and twins need the farm files (meta, soil, weather, EC); until those are cleaned
they are skipped and the report says so. `F2026` needs the submission template.

## Not done yet (needs step 6)

The spec keeps each builder only if the step-6 LightGBM model's BENCH goes up. That check runs
once step 6 exists.
