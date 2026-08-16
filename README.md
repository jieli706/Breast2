# crDRP-Bench

Code and compact summary outputs for multi-cohort tumor-microenvironment deconvolution and controlled comparison of compartment-aware versus bulk cancer drug-response prediction.

The project covers breast and pan-cancer cell lines together with TCGA-BRCA and METABRIC tumors. It includes data-acquisition helpers, deconvolution workflows, bulk baselines, the factorized-additive crDRP model, a self-attention Transformer comparison, purity-titration analyses, and survival/subtype analyses.

![Pipeline overview](assets/pipeline_overview.png)

## Included content

- `scripts/`: core Python, R, and shell workflows;
- `src/`: shared I/O and plotting utilities;
- `out/tables/`: five compact, real analysis summaries with checksums;
- `assets/`: two lightweight PNG overviews;
- `data/`: input-location conventions and redistribution policy;
- `tools/verify_repository.py`: local integrity checks;
- `requirements.txt`, `ENVIRONMENT.md`, and `DATA_SOURCES.md`: environment and source information.

Large provider datasets and derived matrices are intentionally not bundled. Obtain source data from the providers listed in [`DATA_SOURCES.md`](DATA_SOURCES.md), then place them under the paths documented in [`data/README.md`](data/README.md).

## Quick start

Python 3.10 and R 4.5.2 were used for the reference analysis.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

Run the lightweight repository checks with:

```bash
python tools/verify_repository.py
```

or use `run_validation.sh` / `run_validation.ps1`.

## Analysis map

| Phase | Main scripts |
|---|---|
| Data acquisition and cohort assembly | `01_download_data.sh`, `02_build_breast_table.py`, `04a_download_bulk.sh` |
| Single-cell reference | `03a_build_atlas_wu.py` |
| BayesPrism and MuSiC deconvolution | `04b_prep_for_bayesprism.py`, `04c_bayesprism.R`, `04c_post_extract.R`, `04d_assemble_proportions.py`, `04e_metabric_music.R` |
| Cell-line and posterior-expression processing | `06b_deconvolve_celllines.R`, `06d_extract_pancancer_Z.R`, `09b_extract_tcga_Z.R` |
| Drug features and bulk baselines | `05_drug_embeddings.py`, `06_train_baseline.py` |
| crDRP modeling | `06c_assemble_crdrp_tensors.py`, `06e_shared_Z_featurize.py`, `07_crdrp_model.py`, `07a_pretrain_pancancer.py`, `07b_finetune_breast.py`, `07d_leakfree_pretrain.py`, `07e_crdrp_bulk_allregimes.py` |
| Transformer comparison | `08_transformer_model.py`, `08b_transformer_benchmark.py` |
| Purity and deconvolution sensitivity | `07c_purity_titration.py`, `08_pancancer_purity.py`, `09e_nnls_full.py`, `trackA1_*`, `trackA2_*` |
| Survival and subtype analyses | `09a_new_analyses.py`, `11_survival_deepen.py`, `12_subtype_immune_stratification.py` |

See [`scripts/README.md`](scripts/README.md) for execution conventions.

## Compact outputs

The committed CSV files in [`out/tables/`](out/tables/) contain aggregated survival and subtype results only. Their columns are documented in [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md), and `table_manifest.csv` records row counts, sizes, and SHA-256 values.

![Benchmark summary](assets/benchmark_summary.png)

## Data and credential policy

Do not commit provider-restricted raw data, access tokens, signed URLs, private bucket names, model checkpoints, or local caches. Optional S3 upload helpers remain disabled unless `CRDRP_S3_URI` and external credentials are configured by the user.

## Citation and license

Software citation metadata are available in [`CITATION.cff`](CITATION.cff). No license file is included; add an appropriate license before redistributing or modifying the code.
