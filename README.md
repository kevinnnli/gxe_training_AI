# G2F 2026 Maize G×E: yield prediction

We predict how well each maize hybrid will yield at each 2026 field. The competition scores the
**ranking of hybrids inside each field** (Pearson r, averaged over fields).

The code is the recipe. The data stays on each computer in `data/raw/`, never on GitHub. Running
the steps in order trains the models and produces the predictions.

## Step 0: put the data on your computer (before anything else)

The data is **not** on GitHub. Download the organisers' files
([`data/raw/README.md`](data/raw/README.md) has the link and the file list), then hand them to
the pipeline:

```bash
python run_pipeline.py --from <your download folder>
```

This copies the files into `data/raw/`, takes an inventory, then runs every step in order.

## Pipeline: folders run in this order

| # | Folder | What it does | Status |
|---|---|---|---|
| 0 | [`00_raw_data/`](00_raw_data/) | Import the raw files, inventory them (found / missing, rows, Envs, mismatches) | ✅ built, tested |
| 1 | [`01_loaders/`](01_loaders/) | One reader per file type: parse, standardise names and keys, never drop. Key-matching report | ✅ built, tested |
| 2 | [`02_cleaners/`](02_cleaners/) | 2a yields → one row per (field, hybrid) · 2b DNA → clean SNP matrix · 2c farm → meta, soil, daily weather, EC, one table per field | ✅ built, tested (2c on fake files: **needs the farm files**) |
| 3 | [`03_target/`](03_target/) | What the models learn: yield turned into a within-field score (z, rankit, z_adj; optional field weights) | ✅ built, tested (z chosen on the bench) |
| 4 | [`04_bench/`](04_bench/) | Practice exams that mimic 2026 (natural, masked, new-location folds), scoring, "is it really better?" rule, run log | ✅ built, tested |
| 5 | [`05_features/`](05_features/) | Feature tables per fold + `F2026`: DNA, farm windows, flowering timing, novelty, farm twins | ✅ built, tested (farm / flowering / twins on fake files: **need the farm files**) |
| 6 | [`06_mathematical_model_GXE/`](06_mathematical_model_GXE/) | Prediction models M1 Gaussian DNA, M2 LightGBM, M3 PyTorch ranker, M4 reaction norm (needs farm files); plus the statistical G×E analysis | ✅ built, tested |
| 7 | [`07_shrinkage/`](07_shrinkage/) | Safety: pull the scores of very unfamiliar hybrids toward the field average (fitted, kept only if the bench agrees) | ✅ built, tested |
| 8 | [`08_ensemble/`](08_ensemble/) | Blend the models (per-field z-scores, equal weights unless proven otherwise), then the submission file + checker | ✅ built, tested; submission **needs template** |

Shared helpers used by every step are in `common/`:

- `keys.py`: hybrid / field name rules;
- `raw_files.py`: the list of organisers' files;
- `paths.py`: output file names;
- `targets.py`: the basic within-field z-score (step 3 builds on it);
- `kernels.py`: the Gaussian DNA kernel model and the inner out-of-fold split;
- `novelty.py`: seen / both / one / none labels for test rows;
- `report.py`: writes `docs/data_report.md`.

The full recipe is in [`docs/training_instructions.md`](docs/training_instructions.md).
[`docs/data_report.md`](docs/data_report.md) is written by steps 0–2 and records every dropped row
and every filled value.

## Setup (once per computer)

Python 3.12 or newer.

```bash
git clone https://github.com/kevinnnli/gxe_training_AI.git
cd gxe_training_AI
python -m venv .venv
.venv\Scripts\activate           # Windows
# source .venv/bin/activate      # macOS / Linux
pip install -r requirements.txt
```

Then do **Step 0** above to load the data.

## Run

Everything, in order (0 → 1 → 2a → 2b → 2c → 3). It stops at the first step that fails:

```bash
python run_pipeline.py --from <your download folder>
```

| Option | Effect |
|---|---|
| (no `--from`) | the data is already in `data/raw/` |
| `--only 2b` | run one step |
| `--until 2c` | stop after the data steps |
| `--warn-only` | carry on while the 2026 template is still missing |
| `--spatial` / `--robust` | step 2a options (see `02_cleaners/README.md`) |

Every step can also be run on its own, e.g. `python 02_cleaners/clean_dna.py`.

Check that the code works (automated tests on small fake data; real-data checks run when the
files are in `data/raw/`):

```bash
python -m pytest tests
```

## Data needed

| File | Used by | Have it? |
|---|---|---|
| `1_Training_Trait_Data_2014_2025.csv` | 2a onward | ✅ |
| `5_Genotype_Data_All_2014_2027_hybrids_2kSites_numeric.txt` | 2b onward | ✅ |
| `1_Submission_Template_2026.csv` | 2a (template keys), submission | ❌ |
| Training + 2026 meta / soil / weather (seasons + full year) / EC | 2c onward | ❌ |

## Rules

- Train only on years before the year being tested. Everything fitted (means, scalers, filters)
  is fitted inside each test fold.
- Never use 2026 yields or outside 2026 weather. External data only if public before
  2026-02-01.
- No large language model as the predictor. Fixed seeds, pinned packages.
- There are 5 EvalAI submissions in total. The team agrees on each one.
