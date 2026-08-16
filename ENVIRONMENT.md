# Computational environment

The reference environment uses Python 3.10 and R 4.5.2.

## Python

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

Pinned packages include scanpy 1.11.5, anndata 0.11.4, scvi-tools 1.3.3, infercnvpy 0.6.1, RDKit 2026.3.2, scikit-learn 1.7.2, XGBoost 3.2.0, PyTorch 2.12.0, lifelines 0.30.0, and statsmodels 0.14.6. Other Python dependencies are listed in `requirements.txt`.

## R

Use R 4.5.2 with:

- BayesPrism 2.2.3
- MuSiC 1.0.0
- Matrix
- data.table
- SingleCellExperiment
- Biobase
- arrow

For exact reruns, record `python -m pip freeze` and `Rscript -e "sessionInfo()"` on the compute environment used for the analysis.

## External resources

- GENCODE release 44
- ChEMBL release 37
- DepMap Public 26Q1
- Harmonized GDSC 25Q2
- PRISM Repurposing Secondary Screen 19Q4

See [`DATA_SOURCES.md`](DATA_SOURCES.md) for access locations.
