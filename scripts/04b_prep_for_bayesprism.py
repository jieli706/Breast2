#!/usr/bin/env python3
"""
04b_prep_for_bayesprism.py
==========================
Prepare inputs for BayesPrism (Step 4c).

What this writes (under data/processed/bayesprism_input/):
  sc_counts.mtx.gz      — sparse cell × gene integer counts (Matrix Market)
  sc_features.tsv       — gene symbols (col i of mtx = sc_features[i])
  sc_barcodes.tsv       — cell IDs (row i of mtx = sc_barcodes[i])
  sc_labels.csv         — cell_id, cell.type (7), cell.state (8), sample_id
  tcga_counts.tsv.gz    — gene × sample integer counts; header = TCGA barcodes
  tcga_samples.tsv      — kept TCGA sample IDs (primary tumor only)
  tcga_genes.tsv        — gene symbols (= sc_features; intersection enforced)
  prep_qc.json          — counts, intersection sizes, downsample stats

Key choices (with rationale):
- Reference scRNA: from `wu2021_annotated.h5ad` (Step 3a output). We take
  `layers["counts"]` (integer-valued float32), cast to int32.
- Two label vectors:
    cell.type   (7) — 'epithelial' merges malignant + normal; CAF / PVL /
                      endothelial / T_NK / B_plasma / myeloid kept.
    cell.state  (8) — 'malignant_epithelial' + 'normal_epithelial' as the
                      sub-states of 'epithelial'; the other six match cell.type.
  BayesPrism's two-pass model then estimates compartment proportions with
  the granular cell.state level and uses cell.type for outlier handling.
- Downsample per cell.state to MAX_PER_STATE (default 2000) so BayesPrism
  fits in <2 hours. Random subsample with seed 7.
- TCGA matrix: Xena's `TCGA-BRCA.star_counts.tsv.gz` is log2(count+1)
  transformed (Xena convention); we un-log, round, clip to [0, ∞), cast int.
- ENSG → symbol via GENCODE v44 (already cached for Step 3a inferCNV).
- Sample filter: TCGA barcode segment 4 must start with "01" (primary
  solid tumor; "01A" / "01B" both pass).

Idempotent: skips if all outputs exist; --force to rebuild.
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import random
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT / "src"))
from io_utils import s3_upload  # noqa: E402

SEED = 7
random.seed(SEED); np.random.seed(SEED)

WU_H5AD = PROJ_ROOT / "data" / "processed" / "scrna" / "wu2021_annotated.h5ad"
TCGA_COUNTS = PROJ_ROOT / "data" / "raw" / "bulk" / "tcga" / "TCGA-BRCA.star_counts.tsv.gz"
GENCODE_GTF = PROJ_ROOT / "data" / "raw" / "gencode" / "gencode.v44.basic.annotation.gtf.gz"

OUT_DIR = PROJ_ROOT / "data" / "processed" / "bayesprism_input"
LOG_DIR = PROJ_ROOT / "out" / "logs"

OUTS = {
    "sc_counts":    OUT_DIR / "sc_counts.mtx.gz",
    "sc_features":  OUT_DIR / "sc_features.tsv",
    "sc_barcodes":  OUT_DIR / "sc_barcodes.tsv",
    "sc_labels":    OUT_DIR / "sc_labels.csv",
    "tcga_counts":  OUT_DIR / "tcga_counts.tsv.gz",
    "tcga_samples": OUT_DIR / "tcga_samples.tsv",
    "tcga_genes":   OUT_DIR / "tcga_genes.tsv",
    "prep_qc":      OUT_DIR / "prep_qc.json",
}
MAX_PER_STATE = 2000  # cells per cell.state (downsample for tractability)

CELL_STATE_TO_TYPE = {
    "malignant_epithelial": "epithelial",
    "normal_epithelial":    "epithelial",
    "CAF":         "CAF",
    "PVL":         "PVL",
    "endothelial": "endothelial",
    "T_NK":        "T_NK",
    "B_plasma":    "B_plasma",
    "myeloid":     "myeloid",
}

# ============================================================
def setup_logger() -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    p = LOG_DIR / f"04b_prep_for_bayesprism_{ts}.log"
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(p),
                                  logging.StreamHandler(sys.stdout)])
    for noisy in ("matplotlib", "fontTools", "PIL", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return p

log = logging.getLogger("crDRP.step4b")


# ============================================================
def parse_gencode_ensg2sym(gtf: Path) -> dict[str, str]:
    """Extract ENSG_no_version -> gene_symbol from a GENCODE GTF.gz."""
    log.info(f"  parsing {gtf} (lines)")
    g_id_re   = re.compile(r'gene_id "([^"]+)"')
    g_name_re = re.compile(r'gene_name "([^"]+)"')
    out: dict[str, str] = {}
    with gzip.open(gtf, "rt") as f:
        for line in f:
            if line.startswith("#"): continue
            cols = line.split("\t", 9)
            if len(cols) < 9 or cols[2] != "gene": continue
            m1 = g_id_re.search(cols[8])
            m2 = g_name_re.search(cols[8])
            if not (m1 and m2): continue
            out[m1.group(1).split(".")[0]] = m2.group(1)
    log.info(f"  parsed {len(out):,} ENSG→symbol mappings")
    return out


# ============================================================
def write_sc_reference(force: bool) -> dict:
    import anndata as ad
    log.info("=" * 60)
    log.info("Building sc reference for BayesPrism")
    log.info("=" * 60)

    if (not force) and all(OUTS[k].exists() for k in
                           ("sc_counts","sc_features","sc_barcodes","sc_labels")):
        log.info("  [skip] sc reference artifacts already present")
        # Still need to return the symbol list for intersection downstream
        feat = pd.read_csv(OUTS["sc_features"], header=None)[0].tolist()
        return {"sc_n_cells": int(pd.read_csv(OUTS["sc_barcodes"], header=None).shape[0]),
                "sc_n_genes": len(feat),
                "sc_features": feat,
                "sc_downsample_summary": "(skipped, used cached)"}

    log.info(f"  loading {WU_H5AD.name} ...")
    adata = ad.read_h5ad(WU_H5AD)
    log.info(f"  shape: {adata.shape}")

    if "compartment_final" not in adata.obs.columns:
        raise RuntimeError("compartment_final missing on adata.obs — re-run Step 3a")

    # Some epithelial cells belong to patients whose inferCNV pass was skipped
    # (no usable reference) — they have compartment_final = NaN. Drop them.
    n_pre = adata.n_obs
    valid = adata.obs["compartment_final"].notna()
    adata = adata[valid].copy()
    log.info(f"  dropped {n_pre - adata.n_obs} cells with NaN compartment_final "
             f"(epithelial from patients with no inferCNV reference)")

    # Build cell.state (= compartment_final) + cell.type (collapse epi)
    state = adata.obs["compartment_final"].astype(str)
    ctype = state.map(CELL_STATE_TO_TYPE)
    if ctype.isna().any():
        bad = ctype[ctype.isna()].unique()
        raise RuntimeError(f"unmapped compartment_final values: {bad}")
    log.info(f"  pre-downsample cell.state counts:\n{state.value_counts().to_string()}")

    # Downsample per state
    keep_idx = []
    rng = np.random.default_rng(SEED)
    summary = {}
    for s in sorted(state.unique()):
        idx = np.where(state.values == s)[0]
        if len(idx) > MAX_PER_STATE:
            keep = rng.choice(idx, size=MAX_PER_STATE, replace=False)
        else:
            keep = idx
        summary[s] = {"available": int(len(idx)), "kept": int(len(keep))}
        keep_idx.append(keep)
    keep_idx = np.sort(np.concatenate(keep_idx))
    log.info(f"  downsample to ≤{MAX_PER_STATE}/state: "
             f"{adata.n_obs} → {len(keep_idx)} cells")
    for s, d in summary.items():
        log.info(f"    {s:25s}  avail {d['available']:6d}  →  kept {d['kept']:6d}")

    adata = adata[keep_idx].copy()
    state = state.iloc[keep_idx].reset_index(drop=True)
    ctype = ctype.iloc[keep_idx].reset_index(drop=True)

    # Extract integer counts: layers["counts"] is float32 but integer-valued
    counts = adata.layers["counts"]
    if not sp.issparse(counts):
        counts = sp.csr_matrix(counts)
    counts = counts.astype(np.int32)
    log.info(f"  sparse cell×gene counts: shape={counts.shape}, "
             f"nnz={counts.nnz:,}, density={counts.nnz/(counts.shape[0]*counts.shape[1])*100:.2f}%")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Write mtx.gz (Matrix Market)
    mtx_path = OUTS["sc_counts"]
    tmp_path = mtx_path.with_suffix(".mtx")
    sio.mmwrite(str(tmp_path), counts, field="integer")
    with open(tmp_path, "rb") as f_in, gzip.open(mtx_path, "wb", compresslevel=6) as f_out:
        for chunk in iter(lambda: f_in.read(8 * 1024 * 1024), b""):
            f_out.write(chunk)
    tmp_path.unlink()
    log.info(f"  wrote {mtx_path}  ({mtx_path.stat().st_size/1e6:.1f} MB)")

    # features (genes) and barcodes (cell IDs)
    pd.Series(adata.var_names.tolist()).to_csv(OUTS["sc_features"], header=False, index=False)
    pd.Series(adata.obs_names.tolist()).to_csv(OUTS["sc_barcodes"], header=False, index=False)

    # labels
    labels = pd.DataFrame({
        "cell_id":   adata.obs_names.values,
        "cell.type": ctype.values,
        "cell.state": state.values,
        "sample_id": adata.obs["sample_id"].astype(str).values,
    })
    labels.to_csv(OUTS["sc_labels"], index=False)
    log.info(f"  wrote {OUTS['sc_labels']}  ({len(labels)} rows)")

    for key in ("sc_counts","sc_features","sc_barcodes","sc_labels"):
        s3_upload(OUTS[key], s3_subpath=f"data/processed/bayesprism_input/{OUTS[key].name}")

    return {
        "sc_n_cells": int(counts.shape[0]),
        "sc_n_genes": int(counts.shape[1]),
        "sc_features": adata.var_names.tolist(),
        "sc_downsample_summary": summary,
    }


# ============================================================
def write_tcga_matrix(sc_features: list[str], force: bool) -> dict:
    log.info("=" * 60)
    log.info("Building TCGA-BRCA bulk matrix (primary tumor only, integer counts)")
    log.info("=" * 60)

    if (not force) and all(OUTS[k].exists() for k in
                           ("tcga_counts","tcga_samples","tcga_genes")):
        log.info("  [skip] TCGA matrix artifacts already present")
        with open(OUTS["tcga_samples"]) as f: n_s = sum(1 for _ in f)
        with open(OUTS["tcga_genes"])   as f: n_g = sum(1 for _ in f)
        return {"tcga_n_genes_kept": n_g, "tcga_n_samples_kept": n_s}

    log.info(f"  loading {TCGA_COUNTS.name}")
    df = pd.read_csv(TCGA_COUNTS, sep="\t", index_col=0)
    log.info(f"  raw matrix shape: {df.shape}  (rows=ENSG, cols=sample)")
    log.info(f"  values: log2(count+1)-transformed (Xena convention) — "
             f"un-logging now")

    # un-log2(x+1) → round → int
    arr = df.values.astype(np.float64)
    arr = np.expm1(arr * np.log(2.0))   # 2^x - 1
    np.clip(arr, 0, None, out=arr)
    arr = np.rint(arr).astype(np.int32)
    log.info(f"  range after un-log: min={arr.min()}, "
             f"median={int(np.median(arr))}, max={arr.max()}, sum={arr.sum()}")
    df = pd.DataFrame(arr, index=df.index, columns=df.columns)

    # Strip ENSG version
    df.index = df.index.astype(str).str.replace(r"\.\d+$", "", regex=True)
    log.info(f"  unique ENSG after version strip: {df.index.nunique():,}")

    # Sample filter: TCGA-XX-XXXX-01A...  -> 4th '-' segment starts with "01"
    sample_types = pd.Series(df.columns).str.split("-").str[3].str[:2]
    keep_samples = df.columns[sample_types == "01"]
    log.info(f"  primary-tumor samples (type '01'): "
             f"{len(keep_samples):,} / {df.shape[1]}")
    log.info(f"  dropped non-primary sample types: "
             f"{dict(sample_types.value_counts().drop('01', errors='ignore'))}")
    df = df[keep_samples]

    # Map ENSG → symbol via GENCODE
    log.info("  loading GENCODE v44 for ENSG → symbol map ...")
    ensg2sym = parse_gencode_ensg2sym(GENCODE_GTF)

    sym = df.index.map(ensg2sym)
    log.info(f"  ENSGs with no symbol in GENCODE: "
             f"{sym.isna().sum()} / {len(sym)}")
    df = df.loc[sym.notna()].copy()
    df.index = sym[sym.notna()].values

    # Some symbols may have multiple ENSGs → sum across rows
    n_pre = len(df)
    df = df.groupby(df.index).sum()
    log.info(f"  collapsed duplicate symbols (sum): {n_pre} ENSGs → {len(df)} symbols")

    # Intersect with sc reference symbols
    sc_set = set(sc_features)
    inter = sorted(set(df.index) & sc_set)
    log.info(f"  gene intersection (TCGA ∩ sc): {len(inter):,}")
    df = df.loc[inter]

    # Write outputs
    df.to_csv(OUTS["tcga_counts"], sep="\t", compression="gzip")
    pd.Series(df.columns.tolist()).to_csv(OUTS["tcga_samples"], header=False, index=False)
    pd.Series(df.index.tolist()).to_csv(OUTS["tcga_genes"], header=False, index=False)
    log.info(f"  wrote {OUTS['tcga_counts']}  "
             f"({OUTS['tcga_counts'].stat().st_size/1e6:.1f} MB)  "
             f"shape={df.shape}")

    for key in ("tcga_counts","tcga_samples","tcga_genes"):
        s3_upload(OUTS[key], s3_subpath=f"data/processed/bayesprism_input/{OUTS[key].name}")

    return {"tcga_n_genes_kept": int(df.shape[0]),
            "tcga_n_samples_kept": int(df.shape[1])}


# ============================================================
def main(force: bool):
    setup_logger()
    log.info(f"crDRP Step 4b prep; seed={SEED}; force={force}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if (not force) and all(p.exists() for p in OUTS.values()):
        log.info("All BayesPrism input artifacts already present; nothing to do.")
        return

    sc_info = write_sc_reference(force=force)
    tcga_info = write_tcga_matrix(sc_features=sc_info["sc_features"], force=force)

    qc = {**{k: v for k, v in sc_info.items() if k != "sc_features"}, **tcga_info,
          "max_per_state": MAX_PER_STATE, "seed": SEED}
    with open(OUTS["prep_qc"], "w") as f: json.dump(qc, f, indent=2, default=str)
    log.info(f"  wrote {OUTS['prep_qc']}")
    s3_upload(OUTS["prep_qc"], s3_subpath=f"data/processed/bayesprism_input/{OUTS['prep_qc'].name}")
    log.info("=" * 60)
    log.info(f"  sc cells (after downsample): {qc['sc_n_cells']:,}")
    log.info(f"  sc genes:                    {qc['sc_n_genes']:,}")
    log.info(f"  TCGA samples (primary):      {qc['tcga_n_samples_kept']:,}")
    log.info(f"  Genes intersected (TCGA∩sc): {qc['tcga_n_genes_kept']:,}")
    log.info("Done — outputs ready for 04c BayesPrism.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true",
                   help="Rebuild even if outputs exist.")
    main(p.parse_args().force)
