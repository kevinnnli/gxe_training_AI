# Step 8: Ensemble and submission file

**Run:** `python 08_ensemble/blend.py`, then `python 08_ensemble/final.py` (needs the template).

Different models make different mistakes, so averaging them is the most reliable gain.

    each model -> z-score inside each field -> weighted average -> step-7 shrinkage -> Mg/ha

| File | What it does |
|---|---|
| `blend.py` | Diversity check (models correlated > 0.97 are duplicates: keep the better one). Starting from the best single model, a model joins only if it clears the step-4 rule alone or lifts the blend. **Equal weights** unless a coarse grid (steps of 0.25) beats them with `p_better ≥ 0.90`. Then fits and benches shrinkage on the blend. Writes `results/08_blend_choice.json`. |
| `final.py` | Retrains each blended model on all 2014–2025 rows (`predict_2026`), blends the template rows with the chosen weights, applies the shrinkage, converts to Mg/ha, puts the organisers' `Env` / `Hybrid` strings and row order back, writes `outputs/submissions/<name>.csv`, and checks it. |
| `check_submission.py` | Every template row once, original strings and order, no missing values, no flat field, yields 1–25 Mg/ha. (The team's own checker isn't in this repo; this covers the same rules.) |

Nothing is uploaded. The team agrees on each of the 5 submissions:

| # | What | Gate |
|---|---|---|
| 1 | best M1 alone: `final.py --name sub1_m1 --models m1_gauss_lam0.3` | beats no-DNA on the bench |
| 2 | blend M1 + M2 | clears the rule over #1 |
| 3 | blend M1 + M2 + M3 (+ shrinkage) | clears the rule over #2 |
| 4 | retrained full ensemble, equal weights | best bench so far |
| 5 | in reserve | |
