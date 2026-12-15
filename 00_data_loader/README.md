# Step 0: Data loader

The code in this repo says **what to do**. The data has to come from us. This step is where we
hand it over, before the cleaner runs.

**Run:**

```bash
python 00_data_loader/load_data.py --from <folder where you downloaded the files>
```

If the files are already in `data/raw/`, drop the `--from`.

## What it does

1. **Import:** looks through your download folder, including sub-folders, and copies every
   file the pipeline knows into `data/raw/`, keeping the names. Anything else, such as photos
   or zips, is ignored. Add `--link` to link to the files instead of copying them, which saves
   disk space.
2. **Check:** finds each expected file, reads it and confirms the columns the code relies on
   are there. For the DNA file, it confirms the values are 0 / 0.5 / 1.
3. **Report:** prints which pipeline steps can run with what you have, and what's missing.

Example, with only the yield and DNA files present:

```
Data files:
  [OK ] 1_Training_Trait_Data_2014_2025.csv          203,185 rows, 321 Envs, 26 columns
  [OK ] 5_Genotype_..._2kSites_numeric.txt           6,263 hybrids x 2,425 SNPs, 3.2% missing
  [-- ] *Submission_Template_2026*.csv               missing
  ...
Pipeline steps:
  [yes] 1 cleaner
  [yes] 2 G×E analysis
  [no ] 6-7 farm features + G×E prediction     needs: train_meta, train_soil, ...
  [no ] 9 submission                           needs: template
```

The script exits with an error if the yield file is missing or broken, because nothing can run
without it.

## Where the loading code lives

`common/data.py` lists every raw file the pipeline knows about (name pattern, required columns,
which step uses it), and holds the functions that read them (`load_trait`, `load_genotypes`, ...).
Every later step loads data through these functions, so all steps read the files the same way.
To support a new file, add it to `RAW_FILES` there.

Data never goes to GitHub: Git ignores `data/raw/`. See `data/raw/README.md` for the download
link and the full file list.
