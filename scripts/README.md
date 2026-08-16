# Analysis scripts

Run scripts from the repository root unless a script documents another invocation. Python and R files infer the project root from their location and write generated outputs below `data/processed/` or `out/`.

## Pipeline groups

| Group | Scripts | Purpose |
|---|---|---|
| Acquisition | `01_download_data.sh`, `04a_download_bulk.sh` | Retrieve public inputs and reference files. |
| Cohort assembly | `02_build_breast_table.py` | Harmonize breast cell lines, drug response, and model metadata. |
| Single-cell reference | `03a_build_atlas_wu.py` | Process the Wu et al. atlas and build the eight-state signature. |
| Bulk deconvolution | `04b_prep_for_bayesprism.py`, `04c_bayesprism.R`, `04c_post_extract.R`, `04d_assemble_proportions.py`, `04e_metabric_music.R` | Prepare inputs, run BayesPrism or MuSiC, and assemble proportions. |
| Cell-line processing | `06b_deconvolve_celllines.R`, `06d_extract_pancancer_Z.R`, `09b_extract_tcga_Z.R` | Produce cell-line and posterior-expression features. |
| Baselines | `05_drug_embeddings.py`, `06_train_baseline.py` | Build drug features and train bulk-expression baselines. |
| crDRP | `06c_assemble_crdrp_tensors.py`, `06e_shared_Z_featurize.py`, `07_crdrp_model.py`, `07a_pretrain_pancancer.py`, `07b_finetune_breast.py`, `07d_leakfree_pretrain.py`, `07e_crdrp_bulk_allregimes.py` | Assemble features, pretrain, fine-tune, and compare full versus bulk variants. |
| Transformer | `08_transformer_model.py`, `08b_transformer_benchmark.py` | Run the self-attention comparison on matched splits. |
| Purity sensitivity | `07c_purity_titration.py`, `08_pancancer_purity.py`, `09e_nnls_full.py`, `trackA1_gen.py`, `trackA1_bayesprism.R`, `trackA1_full_pi.py` | Generate mixtures and evaluate purity recovery. |
| External response comparison | `trackA2_drug_overlap.py`, `trackA2_prism_benchmark.py` | Harmonize overlapping drugs and evaluate PRISM response. |
| Downstream analyses | `09a_new_analyses.py`, `11_survival_deepen.py`, `12_subtype_immune_stratification.py` | Run composition, survival, subtype, and immune-class analyses. |

## Input and output conventions

- Provider files belong under `data/raw/` and are ignored by Git.
- Generated matrices and predictions belong under `data/processed/`.
- Models, logs, and large intermediates belong under `out/` and are ignored where appropriate.
- The five committed summary tables are under `out/tables/`.

Some scripts call the shared `s3_upload` helper after writing a local result. Uploading is disabled unless the user sets `CRDRP_S3_URI` and configures credentials outside this repository. Local analysis does not require S3.

Single-cell processing, Bayesian deconvolution, model training, and purity benchmarks can require substantial memory and compute time. Inspect each script's constants and command-line options before launching a full run.
