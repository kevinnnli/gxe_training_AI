# Step 4: Test bench (practice exams that look like 2026)

**Input:** `yield_clean.parquet`, `dna_std.parquet`, `template_keys.parquet` (for the new-location folds).
**Run:** `python 04_bench/run.py --model gauss_dna` (about 2 min on the real data).

## Model interface (every model in step 6 follows it)

```python
def fit_predict(train_df, test_df, ctx) -> np.ndarray   # one score per test_df row
```
`test_df` arrives **without** any yield or trait column, so a model cannot cheat. The bench keeps
the truth on the side.

## Folds (`folds.py`)

| Folds | Test | Train | Why |
|---|---|---|---|
| N2018 / N2020 / N2022 / N2024 | that year | earlier years | the plain "next year" exam |
| M2019 / M2021 / M2023 / M2025 | that year | earlier years, minus hidden hybrids and parents | mimics 2026's mix of new hybrids |
| NL2024_1.. | 2024 at ≤ 5 hidden locations each | earlier years at other locations | new farms (2026 has some) |
| L2019 .. L2025 | the old prototype's "75% hidden" folds | | to reproduce old numbers |

Every test row is labelled by how new its hybrid is: **seen** (hybrid trained on), **both**
(both parents seen), **one**, **none**. 2026 is 20 / 55 / 22 / 3 %.
The masked folds hide hybrids, then parents, to get close to that mix. **Data limit:** they reach
"seen" 20% but only 22–39% "both" (most past lines appear in just one hybrid, so hiding one
hybrid almost always leaves only one parent seen). The shortfall is written in each fold's `note`.

## Score (`score.py`)

- `BENCH` = mean over the 8 main folds of (mean within-field Pearson r): the competition metric.
- `score_2026w` = per-novelty r weighted by the 2026 mix. Also `r_seen/both/one/none`, `newloc_r`.
- `compare(new, old)`: paired bootstrap over (fold, field). A change is **kept** only if the gain
  is > 0 and `p_better` ≥ 0.90. Gains within ±0.0005 count as a tie.

## Log

Each run appends one row to `results/bench_log.csv` (date, who, git commit, params, every fold's r,
compare result, runtime). OOF predictions go to `outputs/bench/oof/<name>.parquet` (not in git).

## Reference numbers (real data)

| Run | BENCH | 2026w | seen / both / one | newloc |
|---|---|---|---|---|
| Gaussian DNA, legacy 75%-hidden folds | **0.2464** (prototype: 0.24–0.25, reproduced fold by fold) | | | |
| Gaussian DNA, main 2026-mix folds | 0.2426 | 0.2773 | .374 / .285 / .170 | 0.2927 |
