# Step 3: Target (what the models learn)

**Input:** `data/processed/yield_clean.parquet`, `env_trial_info.parquet` (step 2a).
**Run:** `python 03_target/targets.py` prints how many rows each variant keeps.

The score only cares about the **order of hybrids inside each field (Env)**, so models never learn
raw Mg/ha. They learn a within-field score:

| Kind | What it is |
|---|---|
| `z` (default) | (yield − field mean) / field SD |
| `rankit` | the hybrid's rank in the field, turned into a normal score (robust to outliers) |
| `z_adj` | `z` on `Yield_adj` (yield corrected for position in the field; needs `clean_yield.py --spatial`) |

Weighting: `none` (default) or `rep_r` (fields whose two replicates agree more count more).
Fields with fewer than 10 hybrids or no spread get `keep = False` (training only; they are still scored).

```python
from targets import make_target, hybrid_means, to_yield
tgt = make_target(train_df, kind="z", weighting="none", env_info=env_trial_info)
hy  = hybrid_means(train_df, tgt)            # one value per hybrid (what DNA models train on)
yld = to_yield(scores, env_ids, train_df)    # scores -> realistic Mg/ha for the submission file
```

**How `z` was chosen (bench, 2026-mix folds):** z 0.2426 · z_adj 0.2428 (gain 0.0000, p 0.52) ·
rankit 0.2416 · z + rep_r 0.2386. Nothing beat `z` under the step-4 rule, so `z`/`none` stays the
default (`DEFAULT_KIND`, `DEFAULT_WEIGHTING`). Re-run with `python 04_bench/run.py --target-study`.
