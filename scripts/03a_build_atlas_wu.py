#!/usr/bin/env python3
"""
03a_build_atlas_wu.py
=====================
Step 3a of crDRP: build an 8-compartment signature matrix from the Wu 2021
breast cancer atlas (Nat Genet 2021, doi 10.1038/s41588-021-00911-1).

Data source
-----------
GEO GSE176078 is the canonical home, but NCBI:443 is firewall-blocked from
this HPC node. We pull the equivalent CELLxGENE-curated h5ad instead:
  collection 'A single-cell and spatially resolved atlas of human breast cancers'
             (dea97145-f712-431c-a223-6b5f565f362a)
  master dataset (100,064 cells, 0.84 GB)
             url: https://datasets.cellxgene.cziscience.com/0e3974a1-9488-4987-9767-21d4e389fac7.h5ad
CELLxGENE preserves raw counts in `.raw.X`, so we run our own QC / Scrublet /
log-norm / HVG / scVI / leiden from raw, ignoring the cellxgene-curated
normalized `.X`. The authors' cell_type labels are kept in `.obs` as a sanity
check against our independent leiden annotation.

Pipeline phases (each writes its own checkpoint h5ad; idempotent)
  P1  download   → data/raw/scrna/wu2021/wu2021_cellxgene.h5ad
  P2  qc         → data/processed/scrna/wu2021_qc.h5ad
  P3  normhvg    → data/processed/scrna/wu2021_normhvg.h5ad
  P4  scvi       → data/processed/scrna/wu2021_scvi.h5ad   (incl. leiden + UMAP)
  P5  diagnose   → emits cluster-marker table + proposed annotation CSV; stops.
  P6  annotate   → only runs when --annotation <csv> is given. Applies the
                   user-confirmed compartment mapping, runs infercnvpy for
                   malignant/normal split, writes final products + figures.

Final products (P6 only)
  data/processed/scrna/wu2021_annotated.h5ad
  data/processed/signature_matrix_wu.parquet
  data/processed/compartment_markers_wu.csv
  data/processed/fig2_cell_metadata.parquet
  data/processed/fig2_marker_summary.csv
  out/figures/fig_s2_atlas_wu.{pdf,png}
  out/figures/fig_s2b_malignant_cnv.{pdf,png}
  out/tables/tbl_s2_atlas_summary.csv

Reproducibility
  seed = 7 (numpy, random, torch, scanpy)
  scVI: n_latent=30, batch_key=sample_id, max_epochs=400, GPU L40S.
"""
from __future__ import annotations

import argparse
import logging
import os
import random
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT / "src"))
from io_utils import s3_upload, save_fig, save_table  # noqa: E402
from nature_style import NPG_PALETTE, setup_nature_style  # noqa: E402

SEED = 7
random.seed(SEED); np.random.seed(SEED)

RAW_DIR = PROJ_ROOT / "data" / "raw" / "scrna" / "wu2021"
PROC_DIR = PROJ_ROOT / "data" / "processed" / "scrna"
PROC_DIR_FLAT = PROJ_ROOT / "data" / "processed"
LOGS_DIR = PROJ_ROOT / "out" / "logs"

CELLXGENE_URL = (
    "https://datasets.cellxgene.cziscience.com/"
    "0e3974a1-9488-4987-9767-21d4e389fac7.h5ad"
)
H5AD_RAW   = RAW_DIR / "wu2021_cellxgene.h5ad"
H5AD_QC    = PROC_DIR / "wu2021_qc.h5ad"
H5AD_NHVG  = PROC_DIR / "wu2021_normhvg.h5ad"
H5AD_SCVI  = PROC_DIR / "wu2021_scvi.h5ad"
H5AD_FINAL = PROC_DIR / "wu2021_annotated.h5ad"
PROPOSED_ANNO = PROC_DIR / "wu2021_cluster_annotation_proposed.csv"
CLUSTER_MARKERS = PROC_DIR / "wu2021_cluster_top_markers.csv"

# Canonical compartment markers (epithelial split happens later via CNV).
COMPARTMENT_MARKERS: dict[str, list[str]] = {
    "epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19"],
    "CAF":         ["FAP", "PDGFRA", "PDGFRB", "COL1A1", "DCN"],
    "endothelial": ["PECAM1", "VWF", "CLDN5"],
    "T_cell":      ["CD3D", "CD3E", "CD8A", "CD4"],
    "B_plasma":    ["CD79A", "MS4A1", "MZB1", "IGHG1"],
    "myeloid":     ["CD68", "CD163", "LYZ", "ITGAM"],
    "mast_other":  ["TPSAB1", "CPA3", "MS4A2"],
}
FINAL_COMPARTMENTS = [
    "malignant_epithelial", "normal_epithelial", "CAF", "endothelial",
    "T_cell", "B_plasma", "myeloid", "mast_other",
]

# ============================================================
# Logging
# ============================================================
def setup_logger(tag: str) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"03a_{tag}_{ts}.log"
    fmt = "%(asctime)s %(levelname)s %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt,
                        handlers=[logging.FileHandler(log_path),
                                  logging.StreamHandler(sys.stdout)])
    for noisy in ("matplotlib", "fontTools", "PIL", "numba", "scvi",
                  "lightning", "pytorch_lightning"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    class _Tee:
        def __init__(self, *s): self.streams = s
        def write(self, x):
            for st in self.streams: st.write(x)
        def flush(self):
            for st in self.streams: st.flush()
    sys.stdout = _Tee(sys.__stdout__, open(log_path, "a"))
    return log_path

log = logging.getLogger("crDRP.step3a")


# ============================================================
# Helpers
# ============================================================
def _curl_download(url: str, dest: Path) -> None:
    """Download via system curl (GPU node has plenty of bandwidth)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    cmd = ["curl", "-fSL", "--connect-timeout", "30", "--retry", "3",
           "--retry-delay", "5", "-A", "crDRP-fetch/1.0",
           "-o", str(part), url]
    log.info(f"  curl GET {url}")
    log.info(f"        -> {dest}")
    subprocess.run(cmd, check=True)
    part.rename(dest)
    log.info(f"  ok ({dest.stat().st_size / 1e6:.1f} MB)")


def _write_h5ad_atomic(adata, dest: Path) -> None:
    """Write to <dest>.part then atomic-rename, so a mid-write crash can't
    leave a half-written checkpoint that future idempotency checks accept."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if part.exists():
        part.unlink()
    adata.write_h5ad(part)
    part.replace(dest)


def _s3_proc(local: Path, name: Optional[str] = None) -> None:
    """Mirror a data/processed/* file to S3."""
    name = name or local.name
    s3_upload(local, s3_subpath=f"data/processed/scrna/{name}"
              if local.parent.name == "scrna"
              else f"data/processed/{name}")


# ============================================================
# P1) download
# ============================================================
def phase1_download(force: bool) -> "anndata.AnnData":
    log.info("=" * 60)
    log.info("P1 download Wu 2021 (CELLxGENE master h5ad, 100K cells)")
    log.info("=" * 60)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if H5AD_RAW.exists() and not force:
        log.info(f"  [skip] {H5AD_RAW} already present "
                 f"({H5AD_RAW.stat().st_size / 1e6:.1f} MB)")
    else:
        _curl_download(CELLXGENE_URL, H5AD_RAW)

    import anndata as ad
    adata = ad.read_h5ad(H5AD_RAW)
    log.info(f"  loaded shape: {adata.shape}  (cells × genes)")
    log.info(f"  obs columns ({len(adata.obs.columns)}): "
             f"{list(adata.obs.columns)[:25]}{'...' if len(adata.obs.columns) > 25 else ''}")
    log.info(f"  var columns: {list(adata.var.columns)}")
    log.info(f"  layers: {list(adata.layers.keys()) if adata.layers else '(none)'}")
    log.info(f"  has .raw: {adata.raw is not None}")
    if adata.raw is not None:
        log.info(f"  .raw.shape: {adata.raw.shape}  "
                 f"dtype={adata.raw.X.dtype}  "
                 f"sample[0,:10]={np.asarray(adata.raw.X[0, :10].todense()).ravel()[:10]}")
    # Distinguish patient / sample columns
    for col in adata.obs.columns:
        nunique = adata.obs[col].nunique(dropna=True)
        if nunique <= 30 and adata.obs[col].dtype.name in ("category", "object"):
            vals = adata.obs[col].value_counts().head(8).to_dict()
            log.info(f"    obs[{col!r}] ({nunique} unique): {vals}")
    return adata


# ============================================================
# P2) QC: reset to raw counts, filter, doublet detection
# ============================================================
def phase2_qc(adata_in, force: bool):
    import anndata as ad
    import scanpy as sc

    log.info("=" * 60)
    log.info("P2 QC (n_genes 200–7000, pct_mt < 20, doublet_score < 0.25)")
    log.info("=" * 60)
    if H5AD_QC.exists() and not force:
        log.info(f"  [skip] {H5AD_QC} already present")
        return sc.read_h5ad(H5AD_QC)

    # Reset to raw counts; CELLxGENE-deposited .raw.X is the original count matrix.
    if adata_in.raw is None:
        raise RuntimeError("expected .raw to be populated by CELLxGENE")
    raw = adata_in.raw
    X = raw.X.copy()
    # Use the raw var as the canonical var (matches column count of raw.X)
    var = raw.var.copy() if isinstance(raw.var, pd.DataFrame) else pd.DataFrame(index=raw.var_names)
    adata = ad.AnnData(X=X, obs=adata_in.obs.copy(), var=var)
    # Use a human-readable gene symbol when available; CELLxGENE stores symbol
    # in `feature_name` and Ensembl id in `index` (= feature_id).
    if "feature_name" in adata.var.columns:
        adata.var["ensembl_id"] = adata.var_names.astype(str)
        new_names = adata.var.pop("feature_name").astype(str)
        adata.var.index = new_names
        adata.var.index.name = None
        adata.var_names_make_unique()
    log.info(f"  reset to raw counts; shape={adata.shape}")

    # sample_id: prefer CELLxGENE-curated donor_id, then any 'sample'-ish column
    sample_col = None
    for cand in ("donor_id", "sample", "sample_id", "Patient", "patient", "orig.ident"):
        if cand in adata.obs.columns:
            sample_col = cand; break
    if sample_col is None:
        raise RuntimeError("could not find a sample/donor column in obs")
    adata.obs["sample_id"] = adata.obs[sample_col].astype("category")
    log.info(f"  sample column = {sample_col!r}  (n_samples={adata.obs['sample_id'].nunique()})")

    # Subtype: try to recover ER+/HER2+/TNBC. CELLxGENE Wu uses 'disease' (=breast cancer)
    # and may not have subtype directly. Check several columns.
    subtype_col = None
    for cand in ("subtype", "Subtype", "molecular_subtype", "cancer_subtype",
                 "disease_subtype", "celltype_subset"):
        if cand in adata.obs.columns:
            subtype_col = cand; break
    if subtype_col is None:
        # Wu sample IDs encode subtype loosely. Print first sample names so user can confirm.
        sample_examples = adata.obs["sample_id"].astype(str).unique()[:30]
        log.info(f"  no subtype column found; sample IDs (first 30): {list(sample_examples)}")
        adata.obs["subtype"] = "unknown"
    else:
        adata.obs["subtype"] = adata.obs[subtype_col].astype(str)
        log.info(f"  subtype column = {subtype_col!r}; counts: "
                 f"{adata.obs['subtype'].value_counts().to_dict()}")

    # MT % — match any var_name that starts with 'MT-' (mitochondrial gene symbols)
    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    log.info(f"  mitochondrial genes flagged: {adata.var['mt'].sum()}")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True,
                               percent_top=None, log1p=False)
    log.info(f"  pre-filter: {adata.n_obs} cells, "
             f"n_genes mean={adata.obs['n_genes_by_counts'].mean():.0f}, "
             f"pct_mt mean={adata.obs['pct_counts_mt'].mean():.2f}")

    # Scrublet per sample
    log.info("  running Scrublet per sample ...")
    sc.pp.scrublet(adata, batch_key="sample_id", random_state=SEED)
    log.info(f"  Scrublet done. doublet_score: mean={adata.obs['doublet_score'].mean():.3f}, "
             f"flagged={(adata.obs['predicted_doublet']).sum()} (default 0.5 threshold)")

    # Apply filters
    pre = adata.n_obs
    keep = ((adata.obs["n_genes_by_counts"] > 200) &
            (adata.obs["n_genes_by_counts"] < 7000) &
            (adata.obs["pct_counts_mt"] < 20) &
            (adata.obs["doublet_score"] < 0.25))
    adata = adata[keep].copy()
    log.info(f"  post-filter: {adata.n_obs} cells  (dropped {pre - adata.n_obs}, "
             f"{100 * (pre - adata.n_obs) / pre:.1f}%)")
    log.info(f"    by sample (top 10):\n"
             f"{adata.obs['sample_id'].value_counts().head(10).to_string()}")

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    _write_h5ad_atomic(adata, H5AD_QC)
    log.info(f"  wrote {H5AD_QC}")
    _s3_proc(H5AD_QC)
    return adata


# ============================================================
# P3) Normalize, log1p, save .raw, HVG seurat_v3 top 3000
# ============================================================
def phase3_normhvg(adata, force: bool):
    import scanpy as sc

    log.info("=" * 60)
    log.info("P3 normalize_total + log1p + HVG (seurat_v3, top 3000)")
    log.info("=" * 60)
    if H5AD_NHVG.exists() and not force:
        log.info(f"  [skip] {H5AD_NHVG}")
        return sc.read_h5ad(H5AD_NHVG)

    # Drop genes detected in < 50 cells before HVG — leaves loess well-conditioned.
    pre_genes = adata.n_vars
    sc.pp.filter_genes(adata, min_cells=50)
    log.info(f"  filter_genes(min_cells=50): {pre_genes} -> {adata.n_vars}")

    # Stash RAW counts now (scVI needs them later via layers['counts']);
    # after this, adata.X may be normalized in place by the seurat fallback.
    adata.layers["counts"] = adata.X.copy()

    # seurat_v3 needs RAW counts BEFORE normalization (per scanpy docs).
    # Per-batch loess in some batches gets ill-conditioned on Wu's small batches;
    # try seurat_v3 first, fall back to seurat_v3_paper, then seurat (post-norm).
    flavor_used = None
    for flav in ("seurat_v3", "seurat_v3_paper"):
        try:
            sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor=flav,
                                        batch_key="sample_id")
            flavor_used = flav
            break
        except ValueError as e:
            log.warning(f"  HVG flavor={flav} failed: {e}; trying next")
            adata.var.drop(columns=[c for c in adata.var.columns
                                    if c.startswith("highly_variable") or
                                       c in ("means", "variances", "variances_norm",
                                             "highly_variable_nbatches",
                                             "highly_variable_intersection")],
                           errors="ignore", inplace=True)

    if flavor_used is None:
        log.warning("  both seurat_v3 flavors failed; "
                    "normalizing first, then running flavor='seurat'")
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor="seurat",
                                    batch_key="sample_id")
        flavor_used = "seurat_post_norm"
    else:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    log.info(f"  HVG flavor={flavor_used}: {adata.var['highly_variable'].sum()} "
             f"genes (of {adata.n_vars}) marked highly variable")
    adata.raw = adata  # log-normed copy in .raw (for plotting later)

    _write_h5ad_atomic(adata, H5AD_NHVG)
    log.info(f"  wrote {H5AD_NHVG}")
    _s3_proc(H5AD_NHVG)
    return adata


# ============================================================
# P4) scVI + leiden + UMAP
# ============================================================
def phase4_scvi(adata, force: bool, max_epochs: int = 400):
    import scanpy as sc
    import scvi
    import torch

    log.info("=" * 60)
    log.info(f"P4 scVI (n_latent=30, batch=sample_id, max_epochs={max_epochs}, GPU)")
    log.info("=" * 60)
    if H5AD_SCVI.exists() and not force:
        log.info(f"  [skip] {H5AD_SCVI}")
        return sc.read_h5ad(H5AD_SCVI)

    scvi.settings.seed = SEED

    # Use only HVG for scVI
    adata_hvg = adata[:, adata.var["highly_variable"]].copy()
    log.info(f"  scVI input: {adata_hvg.shape}")

    scvi.model.SCVI.setup_anndata(adata_hvg, layer="counts", batch_key="sample_id")
    model = scvi.model.SCVI(adata_hvg, n_latent=30)
    log.info(f"  device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    model.train(max_epochs=max_epochs,
                accelerator="gpu" if torch.cuda.is_available() else "cpu",
                early_stopping=True,
                check_val_every_n_epoch=10,
                enable_progress_bar=False)
    log.info(f"  scVI training complete. history (final): "
             f"elbo_train={float(model.history['elbo_train'].iloc[-1]):.1f}, "
             f"elbo_val={float(model.history['elbo_validation'].iloc[-1]):.1f}")

    latent = model.get_latent_representation()
    adata.obsm["X_scVI"] = latent
    log.info(f"  X_scVI shape: {latent.shape}")

    sc.pp.neighbors(adata, use_rep="X_scVI", n_neighbors=20, random_state=SEED)
    sc.tl.leiden(adata, resolution=1.0, random_state=SEED, flavor="igraph",
                 n_iterations=2, directed=False)
    log.info(f"  leiden clusters: {adata.obs['leiden'].nunique()}; "
             f"sizes: {adata.obs['leiden'].value_counts().head(15).to_dict()}")
    sc.tl.umap(adata, random_state=SEED)

    # Persist model to a sidecar (small) so we can re-derive latents later if needed
    model_dir = PROC_DIR / "wu2021_scvi_model"
    model.save(str(model_dir), overwrite=True)
    log.info(f"  scVI model saved to {model_dir}")

    _write_h5ad_atomic(adata, H5AD_SCVI)
    log.info(f"  wrote {H5AD_SCVI}")
    _s3_proc(H5AD_SCVI)
    return adata


# ============================================================
# P5) Marker diagnostics → propose cluster→compartment map; STOP.
# ============================================================
def phase5_diagnose(adata) -> pd.DataFrame:
    import scanpy as sc

    log.info("=" * 60)
    log.info("P5 marker diagnostic + propose cluster→compartment")
    log.info("=" * 60)

    # rank_genes_groups on log-norm data (adata.X is log-norm; adata.raw.X is identical here)
    sc.tl.rank_genes_groups(adata, groupby="leiden", method="wilcoxon",
                            use_raw=False, pts=True)
    n_top = 25
    top_records = []
    for cl in adata.obs["leiden"].cat.categories:
        r = adata.uns["rank_genes_groups"]
        names = r["names"][cl][:n_top]
        scores = r["scores"][cl][:n_top]
        pvals = r["pvals_adj"][cl][:n_top]
        for rank, (n, s, p) in enumerate(zip(names, scores, pvals), start=1):
            top_records.append({"leiden": cl, "rank": rank, "gene": n,
                                "score": float(s), "pval_adj": float(p)})
    tops = pd.DataFrame(top_records)
    tops.to_csv(CLUSTER_MARKERS, index=False)
    log.info(f"  wrote per-cluster top markers: {CLUSTER_MARKERS}")
    _s3_proc(CLUSTER_MARKERS)

    # Score each cluster against canonical compartment markers
    # Use mean log-norm expression of marker genes per cluster
    Xdf = sc.get.obs_df(adata, keys=sum(COMPARTMENT_MARKERS.values(), []), use_raw=False)
    Xdf["leiden"] = adata.obs["leiden"].values
    cluster_means = Xdf.groupby("leiden").mean(numeric_only=True)
    scores = pd.DataFrame(index=cluster_means.index, columns=list(COMPARTMENT_MARKERS),
                          dtype=float)
    for comp, mks in COMPARTMENT_MARKERS.items():
        avail = [g for g in mks if g in cluster_means.columns]
        if not avail:
            scores[comp] = 0.0
            log.warning(f"  no marker genes found for {comp}; setting score=0")
        else:
            scores[comp] = cluster_means[avail].mean(axis=1)
    # Per-cluster size
    sizes = adata.obs["leiden"].value_counts().reindex(scores.index).astype(int)

    # Top-1 + top-2 to flag ambiguity (sort by VALUES, keep labels coherent)
    score_arr = scores.to_numpy()                       # (n_clusters, n_comps)
    comp_labels = list(scores.columns)
    order = np.argsort(-score_arr, axis=1)              # descending
    top1_idx = order[:, 0]
    top2_idx = order[:, 1]
    rows = np.arange(score_arr.shape[0])
    top1_val = score_arr[rows, top1_idx]
    top2_val = score_arr[rows, top2_idx]
    ratio = np.where(top2_val > 0, top1_val / top2_val, np.inf)
    proposed = pd.DataFrame({
        "leiden": scores.index,
        "n_cells": sizes.values,
        "proposed_compartment": [comp_labels[i] for i in top1_idx],
        "top1_score": top1_val,
        "top2_compartment": [comp_labels[i] for i in top2_idx],
        "top2_score": top2_val,
        "ambiguity_ratio_top1_over_top2": ratio,
        "flag_review": ratio < 1.5,
    })

    # Concatenate the actual per-comp scores
    proposed = proposed.merge(
        scores.add_prefix("score_").reset_index().rename(columns={"index": "leiden"}),
        on="leiden", how="left")

    # If author celltype labels are available, surface them per cluster
    author_col = None
    for cand in ("celltype_major", "celltype_minor", "celltype_subset",
                 "author_cell_type", "cell_type"):
        if cand in adata.obs.columns:
            author_col = cand; break
    if author_col:
        crosstab = (pd.crosstab(adata.obs["leiden"], adata.obs[author_col])
                      .apply(lambda r: r.idxmax(), axis=1))
        proposed["author_top_label_in_cluster"] = proposed["leiden"].map(crosstab).values
        log.info(f"  author label column = {author_col!r}; "
                 f"author top labels merged into proposed table")

    proposed.to_csv(PROPOSED_ANNO, index=False)
    log.info(f"  wrote proposed cluster annotation: {PROPOSED_ANNO}")
    _s3_proc(PROPOSED_ANNO)

    # Pretty-print to log
    cols_to_show = ["leiden", "n_cells", "proposed_compartment", "top1_score",
                    "top2_compartment", "top2_score",
                    "ambiguity_ratio_top1_over_top2", "flag_review"]
    if "author_top_label_in_cluster" in proposed.columns:
        cols_to_show.append("author_top_label_in_cluster")
    log.info("PROPOSED cluster → compartment (review and adjust):")
    log.info("\n" + proposed[cols_to_show].to_string(index=False))

    log.info("Pipeline paused here. To proceed:")
    log.info(f"  1. Edit {PROPOSED_ANNO} (or write a new CSV with the SAME columns)")
    log.info(f"     keep at minimum: leiden, final_compartment")
    log.info(f"     where final_compartment ∈ {set(FINAL_COMPARTMENTS) - {'malignant_epithelial','normal_epithelial'}} | {{'epithelial'}}")
    log.info("     (epithelial is split into malignant/normal automatically by P6 inferCNV)")
    log.info(f"  2. Re-run: python {Path(__file__).name} --annotation <your_edited.csv>")
    return proposed


# ============================================================
# Cluster -> compartment map (user-confirmed 2026-05-28)
# ============================================================
# Epithelial clusters all become provisional "epithelial"; P6 inferCNV then
# splits them into malignant_epithelial / normal_epithelial per patient.
CLUSTER_MAP: dict[str, str] = {
    # epithelial (incl. cl14 myoepithelial which we treat as epithelial)
    **{c: "epithelial" for c in ["1","2","3","6","7","8","14","28","29","30","31"]},
    # CAF (cl10 may be reclassified later via CNV — handled in P6)
    "9":  "CAF", "10": "CAF",
    # PVL — new 8th non-epithelial compartment
    "13": "PVL",
    # endothelial
    "0":  "endothelial", "15": "endothelial",
    # T_NK (cl20 = NK by markers, kept together with T)
    **{c: "T_NK" for c in ["17","18","19","20","21","22"]},
    # B_plasma
    "11": "B_plasma", "12": "B_plasma", "16": "B_plasma",
    # myeloid (cl24 dropped per user; cl27 = pDC moved from B_plasma to myeloid)
    "23": "myeloid", "25": "myeloid", "26": "myeloid", "27": "myeloid",
    # DROP — tiny / low-Q clusters excluded from all downstream products
    "4":  "DROP", "5":  "DROP", "24": "DROP",
}
REFERENCE_COMPARTMENTS = ("T_NK", "myeloid", "B_plasma")
FINAL_COMPARTMENTS_8 = [
    "malignant_epithelial", "normal_epithelial",
    "CAF", "PVL", "endothelial", "T_NK", "B_plasma", "myeloid",
]
GENCODE_GTF_URL = ("https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/"
                   "release_44/gencode.v44.basic.annotation.gtf.gz")
GENCODE_GTF_LOCAL = PROJ_ROOT / "data" / "raw" / "gencode" / "gencode.v44.basic.annotation.gtf.gz"


def _ensure_gencode_gtf() -> Path:
    if GENCODE_GTF_LOCAL.exists():
        log.info(f"  [skip] GENCODE GTF present: {GENCODE_GTF_LOCAL} "
                 f"({GENCODE_GTF_LOCAL.stat().st_size/1e6:.1f} MB)")
    else:
        _curl_download(GENCODE_GTF_URL, GENCODE_GTF_LOCAL)
    return GENCODE_GTF_LOCAL


# ============================================================
# P6) annotate + per-patient inferCNV + cl10 adjudication
# ============================================================
def phase6_finalize(force: bool):
    import anndata as ad
    import scanpy as sc
    import infercnvpy as cnv
    import matplotlib.pyplot as plt

    log.info("=" * 60)
    log.info("P6 finalize: apply compartment map, per-patient inferCNV, cl10 verdict")
    log.info("=" * 60)

    adata = sc.read_h5ad(H5AD_SCVI)
    log.info(f"  loaded {H5AD_SCVI.name}: {adata.shape}")

    # ---- apply compartment map ----
    adata.obs["leiden"] = adata.obs["leiden"].astype(str)
    adata.obs["compartment"] = adata.obs["leiden"].map(CLUSTER_MAP).fillna("UNMAPPED")
    n_drop = int((adata.obs["compartment"] == "DROP").sum())
    n_unmap = int((adata.obs["compartment"] == "UNMAPPED").sum())
    log.info(f"  DROP cells: {n_drop}; UNMAPPED: {n_unmap}")
    if n_unmap:
        log.warning("  some clusters are UNMAPPED — fix CLUSTER_MAP")
    adata = adata[adata.obs["compartment"] != "DROP"].copy()
    log.info(f"  after DROP: {adata.shape}")
    log.info("  compartment counts (pre-CNV split):\n"
             f"{adata.obs['compartment'].value_counts().to_string()}")

    # ---- gene chromosome positions ----
    log.info("  loading GENCODE v44 GTF for gene chromosomal positions ...")
    gtf = _ensure_gencode_gtf()
    cnv.io.genomic_position_from_gtf(str(gtf), adata,
                                     gtf_gene_id="gene_name", inplace=True)
    has_pos = adata.var["chromosome"].notna()
    log.info(f"  genes with chrom pos: {has_pos.sum()}/{adata.n_vars} "
             f"({100*has_pos.mean():.1f}%)")

    # ---- per-patient inferCNV ----
    adata.obs["cnv_score"] = np.nan
    adata.obs["cnv_cutoff"] = np.nan
    adata.obs["malignant_call"] = "non_epithelial"

    patients = sorted(adata.obs["sample_id"].astype(str).unique())
    log.info(f"  running inferCNV across {len(patients)} patients ...")

    skipped = []
    for i, pat in enumerate(patients, 1):
        sub = adata[adata.obs["sample_id"].astype(str) == pat].copy()
        n_ref = sub.obs["compartment"].isin(REFERENCE_COMPARTMENTS).sum()
        n_epi = (sub.obs["compartment"] == "epithelial").sum()
        if n_ref < 30 or n_epi < 5:
            log.warning(f"  [{i}/{len(patients)}] {pat}: n_ref={n_ref} "
                        f"n_epi={n_epi} — skip")
            skipped.append(pat); continue

        # Restrict reference_cat to those actually present (≥5 cells) in this patient
        avail_ref = [c for c in REFERENCE_COMPARTMENTS
                     if (sub.obs["compartment"] == c).sum() >= 5]
        if not avail_ref:
            log.warning(f"  [{i}/{len(patients)}] {pat}: no usable reference "
                        f"category — skip")
            skipped.append(pat); continue
        cnv.tl.infercnv(sub,
                        reference_key="compartment",
                        reference_cat=avail_ref,
                        window_size=100)
        # Per-cell CNV score = mean abs of windowed CNV signal across genome.
        Xcnv = sub.obsm["X_cnv"]
        if hasattr(Xcnv, "toarray"):
            arr = np.abs(Xcnv.toarray()).mean(axis=1)
        else:
            arr = np.abs(np.asarray(Xcnv)).mean(axis=1)
        sub.obs["cnv_score"] = arr.astype(float)

        ref_mask = sub.obs["compartment"].isin(REFERENCE_COMPARTMENTS)
        ref_scores = sub.obs.loc[ref_mask, "cnv_score"].values
        cutoff = float(ref_scores.mean() + 2 * ref_scores.std())

        adata.obs.loc[sub.obs_names, "cnv_score"]  = sub.obs["cnv_score"].values
        adata.obs.loc[sub.obs_names, "cnv_cutoff"] = cutoff

        epi = sub.obs["compartment"] == "epithelial"
        is_mal = (sub.obs["cnv_score"] > cutoff) & epi
        adata.obs.loc[sub.obs_names[is_mal], "malignant_call"] = "malignant"
        adata.obs.loc[sub.obs_names[epi & ~is_mal], "malignant_call"] = "normal"

        log.info(f"  [{i}/{len(patients)}] {pat}: n_ref={n_ref}, n_epi={n_epi}, "
                 f"cutoff={cutoff:.3f}, "
                 f"mal={int(is_mal.sum())}, "
                 f"norm={int((epi & ~is_mal).sum())}")

    log.info(f"  inferCNV done. Skipped patients ({len(skipped)}): {skipped}")

    # ---- cl10 adjudication ----
    log.info("  --- cl10 (was CAF, ambiguous): CNV verdict ---")
    cl10_mask = adata.obs["leiden"] == "10"
    cl10_cnv = adata.obs.loc[cl10_mask, "cnv_score"].dropna().values
    epi_mal_cnv = adata.obs.loc[
        adata.obs["malignant_call"] == "malignant", "cnv_score"].dropna().values
    epi_norm_cnv = adata.obs.loc[
        adata.obs["malignant_call"] == "normal", "cnv_score"].dropna().values
    ref_cnv = adata.obs.loc[
        adata.obs["compartment"].isin(REFERENCE_COMPARTMENTS),
        "cnv_score"].dropna().values
    log.info(f"  cl10 CNV: n={len(cl10_cnv)}, mean={cl10_cnv.mean():.3f}, "
             f"median={np.median(cl10_cnv):.3f}, std={cl10_cnv.std():.3f}")
    log.info(f"  epi malignant: mean={epi_mal_cnv.mean():.3f} (n={len(epi_mal_cnv)})")
    log.info(f"  epi normal:    mean={epi_norm_cnv.mean():.3f} (n={len(epi_norm_cnv)})")
    log.info(f"  ref immune:    mean={ref_cnv.mean():.3f} (n={len(ref_cnv)})")
    d_to_mal = abs(cl10_cnv.mean() - epi_mal_cnv.mean())
    d_to_ref = abs(cl10_cnv.mean() - ref_cnv.mean())
    if d_to_mal < d_to_ref:
        verdict = "EMT_like_malignant_epithelial"
        log.info(f"  VERDICT: cl10 closer to malignant epithelial "
                 f"(|d|={d_to_mal:.3f}) than to immune ref (|d|={d_to_ref:.3f}) "
                 f"→ relabel cl10 cells as malignant_epithelial")
        adata.obs.loc[cl10_mask, "compartment"] = "epithelial"
        adata.obs.loc[cl10_mask, "malignant_call"] = "malignant"
    else:
        verdict = "true_CAF"
        log.info(f"  VERDICT: cl10 closer to immune ref (|d|={d_to_ref:.3f}) "
                 f"than to malignant (|d|={d_to_mal:.3f}) → keep cl10 as CAF")

    # Final compartment column with 8 levels
    final = adata.obs["compartment"].astype(object).copy()
    epi = adata.obs["compartment"] == "epithelial"
    final.loc[epi & (adata.obs["malignant_call"] == "malignant")] = "malignant_epithelial"
    final.loc[epi & (adata.obs["malignant_call"] == "normal")] = "normal_epithelial"
    adata.obs["compartment_final"] = pd.Categorical(final,
                                                    categories=FINAL_COMPARTMENTS_8)
    log.info("  compartment_final counts:\n"
             f"{adata.obs['compartment_final'].value_counts().to_string()}")

    # ---- compartment markers (rank_genes_groups on final 8 classes) ----
    log.info("  ranking genes per compartment_final ...")
    sc.tl.rank_genes_groups(adata, groupby="compartment_final",
                            method="wilcoxon", use_raw=False, pts=True)
    marker_rows = []
    for comp in adata.obs["compartment_final"].cat.categories:
        n = 50
        names = adata.uns["rank_genes_groups"]["names"][comp][:n]
        scores = adata.uns["rank_genes_groups"]["scores"][comp][:n]
        lfc = adata.uns["rank_genes_groups"]["logfoldchanges"][comp][:n]
        padj = adata.uns["rank_genes_groups"]["pvals_adj"][comp][:n]
        for r, (g, s, l, p) in enumerate(zip(names, scores, lfc, padj), start=1):
            marker_rows.append({"compartment": comp, "rank": r, "gene": g,
                                "score": float(s), "logfc": float(l),
                                "pval_adj": float(p)})
    markers_df = pd.DataFrame(marker_rows)
    markers_path = PROC_DIR_FLAT / "compartment_markers_wu.csv"
    markers_df.to_csv(markers_path, index=False)
    log.info(f"  wrote {markers_path}")
    s3_upload(markers_path, s3_subpath=f"data/processed/{markers_path.name}")

    # ---- signature matrix (gene × compartment_final, log-norm mean) ----
    log.info("  building signature matrix (mean log-norm by compartment_final)")
    Xdense = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    sig = pd.DataFrame(index=adata.var_names.copy(),
                       columns=FINAL_COMPARTMENTS_8, dtype=float)
    for comp in FINAL_COMPARTMENTS_8:
        mask = (adata.obs["compartment_final"] == comp).values
        if mask.sum() == 0:
            sig[comp] = 0.0
        else:
            sig[comp] = Xdense[mask].mean(axis=0)
    sig.index.name = "gene"
    sig_path = PROC_DIR_FLAT / "signature_matrix_wu.parquet"
    sig.to_parquet(sig_path, index=True)
    log.info(f"  wrote signature matrix: {sig_path}  shape {sig.shape}")
    s3_upload(sig_path, s3_subpath=f"data/processed/{sig_path.name}")

    # ---- compact plotting inputs -----------------------------------------
    # These tables reproduce the final atlas panels without requiring the
    # much larger annotated h5ad object.
    umap = np.asarray(adata.obsm["X_umap"])
    cnv_score = (
        pd.to_numeric(adata.obs["cnv_score"], errors="coerce")
        if "cnv_score" in adata.obs
        else pd.Series(np.nan, index=adata.obs_names)
    )
    malignant_call = (
        adata.obs["malignant_call"].astype(str)
        if "malignant_call" in adata.obs
        else pd.Series("NA", index=adata.obs_names)
    )
    fig2_cells = pd.DataFrame({
        "umap1": umap[:, 0],
        "umap2": umap[:, 1],
        "compartment": adata.obs["compartment_final"].astype(str).values,
        "sample_id": adata.obs["sample_id"].astype(str).values,
        "cnv_score": cnv_score.values,
        "malignant_call": malignant_call.values,
    }, index=adata.obs_names)
    fig2_cells.index.name = "cell_id"
    fig2_cells_path = PROC_DIR_FLAT / "fig2_cell_metadata.parquet"
    fig2_cells.to_parquet(fig2_cells_path, index=True)
    log.info(f"  wrote Figure 2 cell metadata: {fig2_cells_path}")
    s3_upload(fig2_cells_path, s3_subpath=f"data/processed/{fig2_cells_path.name}")

    fig2_marker_genes = [
        "EPCAM", "KRT8", "KRT5", "KRT14", "DCN", "COL1A1", "ACTA2", "MYL9",
        "PECAM1", "VWF", "CD3D", "NKG7", "MS4A1", "MZB1", "CD68", "LYZ",
    ]
    gene_to_index = {str(gene): idx for idx, gene in enumerate(adata.var_names)}
    marker_rows = []
    final_compartment = adata.obs["compartment_final"].astype(str).values
    for comp in FINAL_COMPARTMENTS_8:
        mask = final_compartment == comp
        for gene in fig2_marker_genes:
            if gene not in gene_to_index or not mask.any():
                continue
            values = Xdense[mask, gene_to_index[gene]]
            marker_rows.append({
                "compartment": comp,
                "gene": gene,
                "mean_expression": float(np.mean(values)),
                "fraction_expressed": float(np.mean(values > 0)),
            })
    fig2_markers = pd.DataFrame(marker_rows)
    fig2_markers_path = PROC_DIR_FLAT / "fig2_marker_summary.csv"
    fig2_markers.to_csv(fig2_markers_path, index=False)
    log.info(f"  wrote Figure 2 marker summary: {fig2_markers_path}")
    s3_upload(fig2_markers_path, s3_subpath=f"data/processed/{fig2_markers_path.name}")

    # ---- final annotated h5ad ----
    _write_h5ad_atomic(adata, H5AD_FINAL)
    log.info(f"  wrote {H5AD_FINAL}")
    _s3_proc(H5AD_FINAL)

    # ---- tbl_s2 cohort summary ----
    rows = []
    for comp in FINAL_COMPARTMENTS_8:
        mask = adata.obs["compartment_final"] == comp
        rows.append({
            "compartment": comp,
            "n_cells": int(mask.sum()),
            "n_patients": int(adata.obs.loc[mask, "sample_id"].astype(str).nunique()),
            "frac_of_total": float(mask.mean()),
        })
    tbl = pd.DataFrame(rows)
    tbl.loc[len(tbl)] = {"compartment": "TOTAL",
                        "n_cells": int(len(adata)),
                        "n_patients": int(adata.obs["sample_id"].astype(str).nunique()),
                        "frac_of_total": 1.0}
    save_table(tbl, "tbl_s2_atlas_summary", subdir="tables",
               formats=("csv",), index=False)

    # ---- figures ----
    setup_nature_style()
    _draw_fig_s2(adata)
    _draw_fig_s2b(adata, cl10_mask)
    log.info("P6 + P7 done.")
    return adata, verdict


def _draw_fig_s2(adata):
    import matplotlib.pyplot as plt
    import scanpy as sc
    palette = {comp: NPG_PALETTE[i % len(NPG_PALETTE)]
               for i, comp in enumerate(FINAL_COMPARTMENTS_8)}
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 7.0))

    # (a) UMAP by compartment_final
    ax = axes[0, 0]
    umap = adata.obsm["X_umap"]
    for comp in FINAL_COMPARTMENTS_8:
        m = (adata.obs["compartment_final"] == comp).values
        if not m.any(): continue
        ax.scatter(umap[m, 0], umap[m, 1], s=0.6, alpha=0.5,
                   color=palette[comp], label=comp, rasterized=True,
                   edgecolors="none")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
    ax.set_title("a  Compartment", loc="left", fontweight="bold")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5),
              fontsize=6, markerscale=4, ncol=1)

    # (b) UMAP by sample
    ax = axes[0, 1]
    samples = adata.obs["sample_id"].astype(str).unique()
    np.random.seed(SEED)
    sample_colors = {s: plt.cm.tab20(i / max(1, len(samples) - 1))
                     for i, s in enumerate(sorted(samples))}
    for s in sorted(samples):
        m = (adata.obs["sample_id"].astype(str) == s).values
        ax.scatter(umap[m, 0], umap[m, 1], s=0.4, alpha=0.4,
                   color=sample_colors[s], rasterized=True, edgecolors="none")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
    ax.set_title(f"b  Sample (n={len(samples)})", loc="left", fontweight="bold")

    # (c) Dotplot of representative markers
    ax = axes[1, 0]
    rep_markers = {
        "malignant_epithelial": ["EPCAM", "KRT18"],
        "normal_epithelial":    ["KRT15", "KRT5"],
        "CAF":                  ["DCN", "COL1A1"],
        "PVL":                  ["ACTA2", "MYL9"],
        "endothelial":          ["PECAM1", "VWF"],
        "T_NK":                 ["CD3D", "NKG7"],
        "B_plasma":             ["MS4A1", "MZB1"],
        "myeloid":              ["CD68", "LYZ"],
    }
    flat_markers = [g for genes in rep_markers.values() for g in genes
                    if g in adata.var_names]
    # compute % cells expressing and mean expression per compartment x gene
    pct = pd.DataFrame(index=FINAL_COMPARTMENTS_8, columns=flat_markers, dtype=float)
    mean = pd.DataFrame(index=FINAL_COMPARTMENTS_8, columns=flat_markers, dtype=float)
    Xdense = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    gene_idx = {g: i for i, g in enumerate(adata.var_names)}
    for comp in FINAL_COMPARTMENTS_8:
        m = (adata.obs["compartment_final"] == comp).values
        if not m.any():
            pct.loc[comp] = 0.0; mean.loc[comp] = 0.0; continue
        sub = Xdense[m]
        for g in flat_markers:
            v = sub[:, gene_idx[g]]
            pct.loc[comp, g] = float((v > 0).mean())
            mean.loc[comp, g] = float(v.mean())
    # normalize mean per gene (column) to [0,1] for visual comparability
    mean_norm = (mean - mean.min(axis=0)) / (mean.max(axis=0) - mean.min(axis=0) + 1e-9)
    for j, g in enumerate(flat_markers):
        for i, comp in enumerate(FINAL_COMPARTMENTS_8):
            ax.scatter(j, i, s=20 + 200 * float(pct.loc[comp, g]),
                       c=[mean_norm.loc[comp, g]], cmap="viridis",
                       vmin=0, vmax=1, edgecolors="black", linewidths=0.3)
    ax.set_xticks(range(len(flat_markers)))
    ax.set_xticklabels(flat_markers, rotation=60, ha="right", fontsize=6)
    ax.set_yticks(range(len(FINAL_COMPARTMENTS_8)))
    ax.set_yticklabels(FINAL_COMPARTMENTS_8, fontsize=6)
    ax.set_title("c  Marker dotplot (size=%cells; color=mean(log-norm), per-gene)",
                 loc="left", fontweight="bold", fontsize=7)

    # (d) Compartment cell counts
    ax = axes[1, 1]
    counts = adata.obs["compartment_final"].value_counts().reindex(FINAL_COMPARTMENTS_8)
    ax.barh(range(len(counts))[::-1], counts.values,
            color=[palette[c] for c in counts.index])
    ax.set_yticks(range(len(counts))[::-1])
    ax.set_yticklabels(counts.index, fontsize=6)
    ax.set_xlabel("Cells")
    for i, v in enumerate(counts.values):
        ax.text(v + 200, len(counts) - 1 - i, str(int(v)),
                va="center", fontsize=6)
    ax.set_title("d  Compartment sizes", loc="left", fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig_s2_atlas_wu", subdir="figures",
             formats=("pdf", "png"), close=True)


def _draw_fig_s2b(adata, cl10_mask):
    import matplotlib.pyplot as plt
    palette = {"malignant": NPG_PALETTE[0],
               "normal":    NPG_PALETTE[1],
               "non_epithelial": "#bbbbbb"}
    patients = sorted(adata.obs["sample_id"].astype(str).unique())
    # one row of violins, per patient
    fig, ax = plt.subplots(figsize=(min(14, 0.45 * len(patients) + 2), 4.0))
    xs, cnv_lists, colors = [], [], []
    for i, pat in enumerate(patients):
        m = adata.obs["sample_id"].astype(str) == pat
        scores_mal = adata.obs.loc[m & (adata.obs["malignant_call"] == "malignant"),
                                   "cnv_score"].dropna().values
        scores_norm = adata.obs.loc[m & (adata.obs["malignant_call"] == "normal"),
                                    "cnv_score"].dropna().values
        if len(scores_mal):
            ax.scatter([i - 0.18] * len(scores_mal), scores_mal,
                       s=2, alpha=0.3, color=palette["malignant"],
                       rasterized=True, edgecolors="none")
        if len(scores_norm):
            ax.scatter([i + 0.18] * len(scores_norm), scores_norm,
                       s=2, alpha=0.3, color=palette["normal"],
                       rasterized=True, edgecolors="none")
        # patient cutoff line
        cutoff = adata.obs.loc[m, "cnv_cutoff"].dropna().unique()
        if len(cutoff):
            ax.plot([i - 0.4, i + 0.4], [cutoff[0]] * 2,
                    color="black", linewidth=0.5)
    # cl10 annotation: place at right
    cl10_vals = adata.obs.loc[cl10_mask, "cnv_score"].dropna().values
    if len(cl10_vals):
        ax.scatter([len(patients) + 0.5] * len(cl10_vals), cl10_vals,
                   s=3, alpha=0.5, color="#000000",
                   rasterized=True, edgecolors="none", label=f"cl10 (n={len(cl10_vals)})")
        ax.axhline(cl10_vals.mean(), xmin=0.94, color="black",
                   linewidth=0.6, linestyle="--")
    ax.set_xticks(list(range(len(patients))) + [len(patients) + 0.5])
    ax.set_xticklabels(patients + ["cl10"], rotation=70, ha="right", fontsize=6)
    ax.set_ylabel("CNV score")
    ax.set_title("Per-patient inferCNV scores (red=malignant, blue=normal; line=cutoff)",
                 loc="left", fontweight="bold", fontsize=8)
    # legend
    from matplotlib.lines import Line2D
    leg = [Line2D([0], [0], marker="o", color="w", markerfacecolor=palette["malignant"],
                  markersize=6, label="malignant epi"),
           Line2D([0], [0], marker="o", color="w", markerfacecolor=palette["normal"],
                  markersize=6, label="normal epi"),
           Line2D([0], [0], color="black", linewidth=0.7, label="per-patient cutoff")]
    ax.legend(handles=leg, loc="upper right", fontsize=6)
    fig.tight_layout()
    save_fig(fig, "fig_s2b_malignant_cnv", subdir="figures",
             formats=("pdf", "png"), close=True)


# ============================================================
# Main
# ============================================================
def main(args):
    if args.finalize or args.annotation:
        setup_logger("finalize")
        log.info(f"crDRP step 3a finalize (P6+P7); seed={SEED}; force={args.force}")
        phase6_finalize(force=args.force)
        return

    setup_logger("diagnose")
    log.info(f"crDRP step 3a (build phase, will stop at marker diagnostic); "
             f"seed={SEED}; force={args.force}; max_epochs={args.max_epochs}")
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR_FLAT.mkdir(parents=True, exist_ok=True)

    raw_adata = phase1_download(force=args.force)
    qc        = phase2_qc(raw_adata, force=args.force)
    del raw_adata
    nhvg      = phase3_normhvg(qc, force=args.force)
    del qc
    scvi_ad   = phase4_scvi(nhvg, force=args.force, max_epochs=args.max_epochs)
    del nhvg
    phase5_diagnose(scvi_ad)
    log.info("Done. Review the proposed annotation CSV and re-run with --annotation.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true",
                   help="Rebuild a phase even if its checkpoint exists.")
    p.add_argument("--max-epochs", type=int, default=400,
                   help="scVI max epochs (default 400, may stop early).")
    p.add_argument("--annotation", default=None,
                   help="(reserved) path to a CSV override of CLUSTER_MAP. "
                        "Implies --finalize.")
    p.add_argument("--finalize", action="store_true",
                   help="Skip P1-P5 (use cached scvi.h5ad) and run P6+P7: "
                        "apply CLUSTER_MAP, per-patient inferCNV, signature, figs.")
    main(p.parse_args())
