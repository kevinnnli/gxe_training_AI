# Data report

Written automatically by the step 0-2 scripts. Each section is replaced when its script runs again. Counts only: no data rows.

<!-- section: Raw file inventory -->
## Raw file inventory

| file | found | name | MB | rows | cols | Envs | hybrids | mismatch |
|---|---|---|---|---|---|---|---|---|
| trait | yes | 1_Training_Trait_Data_2014_2025.csv | 37.27 | 203,185 | 26 | 321 | 6,203 |  |
| train_meta | MISSING |  |  |  |  |  |  |  |
| train_soil | MISSING |  |  |  |  |  |  |  |
| train_weather_full | MISSING |  |  |  |  |  |  |  |
| train_weather_seasons | MISSING |  |  |  |  |  |  |  |
| dna_numeric | yes | 5_Genotype_Data_All_2014_2027_hybrids_2kSites_numeric.txt | 43.39 | 6,277 | 2,425 |  | 6,277 |  |
| dna_vcf_2k | MISSING |  |  |  |  |  |  |  |
| dna_vcf_400k | MISSING |  |  |  |  |  |  |  |
| train_ec | MISSING |  |  |  |  |  |  |  |
| template | MISSING |  |  |  |  |  |  |  |
| test_meta | MISSING |  |  |  |  |  |  |  |
| test_soil | MISSING |  |  |  |  |  |  |  |
| test_weather_full | MISSING |  |  |  |  |  |  |  |
| test_weather_seasons | MISSING |  |  |  |  |  |  |  |
| test_ec | MISSING |  |  |  |  |  |  |  |
<!-- end: Raw file inventory -->

<!-- section: Key matching (step 1) -->
## Key matching (step 1)

### Loader notes

- none

Trait: 203,185 rows, 192,974 with yield, yield mean 9.75 Mg/ha. Hybrid names with more than one '/': 0.

### Envs missing from the farm files

| split | file | missing Envs | list |
|---|---|---|---|
| train | meta | file not found |  |
| train | soil | file not found |  |
| train | weather | file not found |  |
| train | ec | file not found |  |

### DNA coverage

- Trait rows (with yield) whose hybrid has DNA: 98.4% (3,021 rows without)

### 2026 template vs training

- Template not found yet

### Safe column names (original -> snake_case)

_(all names already safe)_
<!-- end: Key matching (step 1) -->

<!-- section: Yield cleaning (step 2a) -->
## Yield cleaning (step 2a)

Plot filters, in order:

| step | reason | dropped | remaining |
|---|---|---|---|
| 0 loaded | plots in the trait file | 0 | 203,185 |
| 1 missing | missing Env, Hybrid or Yield_Mg_ha | 10,211 | 192,974 |
| 2 yield <= 0 | Yield_Mg_ha <= 0 | 0 | 192,974 |
| 3 failed stand | Stand_Count_plants == 0 (NA kept) | 0 | 192,974 |
| 4a local checks | name contains LOCAL and CHECK | 0 | 192,974 |
| 4b commercial checks | hybrid with every trait NA in every plot | 0 | 192,974 |
| 6 outliers | > 3 SD from the Env mean | 1,446 | 191,528 |

- Outlier rule used: 3 SD. 3 SD rule: 1,446 plots; robust rule: 754 plots.
- Local checks dropped: 0 names (checks with no yield were already removed by filter 1).
- Commercial checks (every trait NA) dropped: 0 names (checks with no yield were already removed by filter 1).
- Lodged plots are kept on purpose.

Result: `yield_clean.parquet` 128,051 rows (Env x hybrid), 321 Envs, 6,013 hybrids; mean 9.77 Mg/ha; 40% of rows have 2+ plots. Includes `Yield_adj` (hybrid + shrunk replicate/block effects).

`env_trial_info.parquet`: 321 Envs. Flagged small (<10 hybrids): 0; flagged constant: 0; replicate agreement r median 0.44 (computable in 316 Envs); planting date from plot medians, missing in 0 Envs.

`template_keys.parquet`: not written (template not found).
<!-- end: Yield cleaning (step 2a) -->

<!-- section: DNA cleaning (step 2b) -->
## DNA cleaning (step 2b)

Loaded 6,277 hybrids x 2,425 SNPs, 3.2% missing. 

- Canonical names: 14 rows collided with an earlier row (first kept); 14 had identical genotypes, 0 differed. Examples: LH195/LH216 / LH216/LH195 (agree on 100.0% of SNPs); LH244/LH287 / LH287/LH244 (agree on 100.0% of SNPs); LH244/MO17 / MO17/LH244 (agree on 100.0% of SNPs); LH244/PH24E / PH24E/LH244 (agree on 100.0% of SNPs); LH244/PHBE2 / PHBE2/LH244 (agree on 100.0% of SNPs).
- SNP QC (in order): missing > 20%: 123; MAF < 0.01: 0; std < 1e-3: 0.
- Hybrids with > 20% missing SNPs (flagged, kept): 63 (worst: MO44_PHW65_0128/PHT69 39%, LH195/MO44_PHW65_0128 39%, MO44_PHW65_0471/PHT69 36%, LH195/MO44_PHW65_0471 36%, MO44_PHW65_0343/PHT69 34%).
- Missing values filled with the SNP mean: 176,494.
- Result: `dna_raw01.parquet` and `dna_std.parquet`, 6,263 hybrids x 2,302 SNPs.

Coverage:
- yield_clean rows with DNA: 98.5% (1,857 rows without, 117 hybrids)
- Most common trait hybrids WITHOUT DNA (rows): DK87916W/TX110 (54), COMMERCIAL3 (47), COMMERCIAL5 (47), COMMERCIAL6 (47), LH195/PHN37 (46), COMMERCIAL1 (46), COMMERCIAL4 (46), COMMERCIAL2 (45), LH195/MO44_PHW65_0011 (39), LH195/MO44_PHW65_0110 (39), DK3IIH6/OS420 (33), LH198/PHN37 (25), DK3IIH6/GEMN-0264 (25), PHN37/PHW52 (22), MO44_PHW65_0110/PHT69 (22), GEMS-0227_PHB47_0020/PHP02 (22), GEMS-0061_FBLL_0001/PHP02 (22), GEMS-0219_FBLL_0001/PHP02 (21), GEMS-0227_PHB47_0005/PHP02 (21), GEMS-0227_PHBW8_0014/PHP02 (21)
- template_keys.parquet not found: template coverage not checked
<!-- end: DNA cleaning (step 2b) -->

<!-- section: Farm cleaning (step 2c) -->
## Farm cleaning (step 2c)

SKIPPED: no farm files (meta, soil, weather, EC) in data/raw yet. Add them and run this step again.
<!-- end: Farm cleaning (step 2c) -->
