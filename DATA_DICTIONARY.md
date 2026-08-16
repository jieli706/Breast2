# Data dictionary

This repository includes five aggregated CSV files under `out/tables/`. Column names are case-sensitive. Blank cells indicate that a field does not apply to that row.

## Survival summaries

### `tbl_11_tcga_bplasma_by_subtype.csv`

Subtype-stratified Cox proportional-hazards results for the TCGA-BRCA B/plasma compartment.

| Column | Meaning |
|---|---|
| `analysis` | Analysis identifier. |
| `stratum` | PAM50 subgroup. |
| `n` | Number of samples. |
| `events` | Number of observed events. |
| `HR` | Hazard ratio per standardized B/plasma proportion. |
| `CI_low`, `CI_high` | Lower and upper 95% confidence limits. |
| `p`, `q` | Nominal and multiplicity-adjusted values. |
| `note` | Optional analysis note. |

### `tbl_11_tcga_bplasma_KM.csv`

Kaplan-Meier summary for TCGA-BRCA B/plasma tertiles.

| Column | Meaning |
|---|---|
| `analysis` | Analysis identifier. |
| `logrank_p` | Overall log-rank value. |
| `n` | Sample count for the overall analysis or group. |
| `group` | Low, middle, or high tertile. |
| `events` | Events within the group. |
| `surv_5yr` | Estimated five-year survival. |
| `comparison` | Optional pairwise comparison label. |

### `tbl_11_metabric_bplasma_stratified.csv`

METABRIC B/plasma Cox models stratified by ER status and PAM50 class.

| Column | Meaning |
|---|---|
| `analysis` | Analysis identifier. |
| `strat` | Stratification scheme. |
| `stratum` | Group within the scheme. |
| `n`, `events` | Sample and event counts. |
| `HR`, `CI_low`, `CI_high` | Hazard ratio and 95% confidence limits. |
| `p`, `q` | Nominal and multiplicity-adjusted values. |
| `note` | Optional analysis note. |

## Subtype and immune summaries

### `tbl_12_compartment_by_subtype.csv`

Cross-cohort compartment differences between immune-active and luminal subtype groupings.

| Column | Meaning |
|---|---|
| `cohort` | TCGA-BRCA or METABRIC. |
| `compartment` | Deconvolved compartment. |
| `kruskal_H` | Kruskal-Wallis statistic. |
| `p`, `q` | Nominal and multiplicity-adjusted values. |
| `mean_hot_BasalHer2` | Mean proportion in Basal/HER2-enriched samples. |
| `mean_cold_LumA` | Mean proportion in LumA samples. |
| `hot_minus_cold` | Difference between the two means. |

### `tbl_12_immune_hotcold_classification.csv`

Summary of immune-active versus luminal subtype classification.

| Column | Meaning |
|---|---|
| `cohort` | TCGA-BRCA or METABRIC. |
| `task` | Classification contrast. |
| `n`, `n_hot`, `n_cold` | Total and class-specific sample counts. |
| `compartment_AUC` | Multivariable AUC using compartment proportions. |
| `best_single_compartment` | Best individual compartment. |
| `best_single_AUC` | AUC of the best individual compartment. |

`out/tables/table_manifest.csv` records each file's relative path, byte size, data-row count, and SHA-256 checksum.
