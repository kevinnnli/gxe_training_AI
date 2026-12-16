# Step 0: put the data here

This folder holds the organisers' data files. **Git ignores everything in it except this
README**, so the files stay on your computer and never go to GitHub (they're too large, and
they belong to the organisers).

Do this once on every computer that runs the pipeline.

## 1. Download

Get the files from the organisers' Google Drive folder:
https://drive.google.com/drive/folders/1IQ3zoxBuuSP9KBYbH5dxicEjovyDtpsu

## 2. Copy them here

Easiest: let step 0 do it. It copies the right files from your download folder and checks them:

```bash
python 00_raw_data/manifest.py --from <your download folder>
```

Or copy them by hand. Keep the original file names. Sub-folders such as `Training_Data/` and `Testing_Data/` are
fine: the code searches by name.

| File | Used by step | Needed? |
|---|---|---|
| `1_Training_Trait_Data_2014_2025.csv` | 2a yields onward | **required** |
| `5_Genotype_Data_All_2014_2027_hybrids_2kSites_numeric.txt` | 2b DNA onward | **required** |
| `1_Submission_Template_2026.csv` | 2a (template keys), submission | **required** |
| `2_Training_Meta_Data_2014_2025.csv` | 2c farm | required for G×E |
| `3_Training_Soil_Data_2015_2025.csv` | 2c farm | required for G×E |
| `4_Training_Weather_Data_2014_2025_seasons_only.csv` and `_full_year.csv` | 2c farm | required for G×E |
| `6_Training_EC_Data_2014_2025.csv` | 2c farm | required for G×E |
| `2_Testing_Meta_Data_2026.csv` | 2c farm (2026 planting dates) | required for G×E |
| `3_Testing_Soil_Data_2026.csv` | 2c farm | required for G×E |
| `4_Testing_Weather_Data_2026_seasons_only.csv` and `_full_year.csv` | 2c farm | required for G×E |
| `6_Testing_EC_Data_2026.csv` | 2c farm | required for G×E |
| `5_Genotype_..._2kSites.vcf`, `_400kSites.vcf.gz` (438 MB) | not used yet | optional |

Example layout:

```
data/raw/
├── README.md                      (this file)
├── Training_Data/
│   ├── 1_Training_Trait_Data_2014_2025.csv
│   ├── 5_Genotype_Data_All_2014_2027_hybrids_2kSites_numeric.txt
│   └── ...
└── Testing_Data/
    ├── 1_Submission_Template_2026.csv
    └── ...
```

## 3. Never edit these files

Every change (cleaning, filtering) happens in code, so every computer gets the same result.
Processed data is written to `data/processed/`, which Git also ignores.

## 4. Then run the pipeline

```bash
python run_pipeline.py
```

Step 0 lists every file it finds here and what it recognised it as, so a mis-named file shows
up straight away.
