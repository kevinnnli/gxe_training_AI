# Step 0: raw data

The code says **what to do**. The data has to come from us, and this step is where we hand it
over. It never edits a raw file.

```bash
python 00_raw_data/manifest.py --from <folder where you downloaded the files>
```

Drop `--from` if the files are already in `data/raw/`. Add `--link` to link to the files
instead of copying them.

## What it does

1. **Import** (with `--from`): copies every organisers' file it recognises into `data/raw/`,
   keeping the names. Anything else is ignored.
2. **List** every file under `data/raw/`, including sub-folders, and what it was recognised as.
   A file shown as `NOT RECOGNISED` has a name the patterns miss.
3. **Inventory** each of the 15 expected files: found or missing, size, rows, columns, unique
   Envs and hybrids. Counts that differ from the organisers' README print as `MISMATCH`.
   These are warnings, not failures.
4. **Writes** `data/processed/manifest.json` and the "Raw file inventory" section of
   `docs/data_report.md`.

It **stops with an error** if the trait file, the numeric DNA file or the submission template
is missing. Add `--warn-only` to carry on while you're still collecting files.

The file list (name patterns and expected counts) is in `common/raw_files.py`. To support a new
file, add it there.
