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
python 00_data_loader/load_data.py --from <your download folder>
```

This copies the files into `data/raw/`, checks them and tells you which steps can run.

## Pipeline: folders run in this order

| # | Folder | What it does | Status |
|---|---|---|---|
| 0 | [`00_data_loader/`](00_data_loader/) | Import the raw files, check them, report what can run | ✅ built, tested |
| 1 | [`01_cleaner/`](01_cleaner/) | Raw plots → one clean row per (field, hybrid) | ✅ built, tested |
| 2 | [`02_mathematical_model_GXE/`](02_mathematical_model_GXE/) | Statistical G×E: how big G×E is, stability, AMMI. Later also the G×E prediction model | ✅ analysis built, tested |
| 3 | `03_dna/` | DNA file → numbers per hybrid | planned |
| 4 | `04_bench/` | 8 practice exams that mimic 2026, plus scoring | planned |
| 5 | `05_baseline_model/` | DNA-similarity model: one score per hybrid | planned |
| 6 | `06_farm_features/` | Weather, soil, EC → numbers per field | planned, **needs farm files** |
| 7 | G×E prediction, in `02_mathematical_model_GXE/` | Baseline + G×E correction per field | planned |
| 8 | `08_ranking_report/` | Per-field ranks, stability scores, explanations | planned |
| 9 | `09_submission/` | Retrain on all years → 2026 file | planned, **needs template** |

Shared helpers used by every step are in `common/` (data loading, file paths, hybrid name
rules, training target). The full recipe is in [`docs/training_instructions.md`](docs/training_instructions.md).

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

Everything, in order (step 0 → 1 → 2 → ...). It stops at the first step that fails:

```bash
python run_pipeline.py --from <your download folder>
```

Drop `--from` if the data is already in `data/raw/`. Add `--only 1` to run a single step.
Every step can also be run on its own, e.g. `python 01_cleaner/clean.py`.

Check that the code works (automated tests on small fake data):

```bash
python -m pytest tests
```

## Data needed

| File | Used by | Have it? |
|---|---|---|
| `1_Training_Trait_Data_2014_2025.csv` | steps 1–2 onward | ✅ |
| `5_Genotype_Data_All_2014_2027_hybrids_2kSites_numeric.txt` | step 3 onward | ✅ |
| `1_Submission_Template_2026.csv` | step 9 | ❌ |
| Training + 2026 meta / soil / weather / EC | step 6 onward | ❌ |

## Rules

- Train only on years before the year being tested. Everything fitted (means, scalers, filters)
  is fitted inside each test fold.
- Never use 2026 yields or outside 2026 weather. External data only if public before
  2026-02-01.
- No large language model as the predictor. Fixed seeds, pinned packages.
- There are 5 EvalAI submissions in total. The team agrees on each one.
