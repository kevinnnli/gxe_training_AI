# Step 7: Safety (shrink scores of unfamiliar hybrids)

**Input:** any model's or blend's bench OOF + the step-5 novelty features. **Run:**
`python 07_shrinkage/shrink.py --oof <name>` (step 8's `blend.py` calls it on the blend automatically).

A confident wrong prediction hurts within-field Pearson badly. For a hybrid that looks like nothing
in training, the score is unreliable, so it is pulled toward the field average:

    shrunk = lambda(h) × (score z-scored inside its field)
    lambda(h) = sigmoid(b0 + b1·sim_top5 + b2·parents_seen + b3·is_seen − b4·(1 − env_novelty))

- `lambda` is between 0 and 1, and rises with familiarity (`b1..b4 ≥ 0`).
- The b's are **fitted**, not hand-picked: they maximise the mean within-field r of the bench OOF
  predictions, with a small penalty that keeps `lambda ≈ 1` unless shrinking clearly helps.
- **Honest check:** the coefficients used on each fold are fitted on the *other* folds. The
  shrunk predictions must clear the step-4 rule against the plain z-scores, or shrinkage is off.
- `b4` (unusual farms, e.g. SDH2_2026) needs the twins features (farm files); benched separately.

```python
coefs = fit_shrinkage(oof_df, novelty_df)                        # {b0..b4, r_before, r_after}
shrunk = apply_shrinkage(scores, env_ids, novelty_df, coefs)
```
