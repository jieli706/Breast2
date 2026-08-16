#!/usr/bin/env python3
"""
06c_assemble_crdrp_tensors.py
=============================
Step 6.5b: assemble crDRP training tensors. NO modelling — just align and
persist the per-(cell,drug)-pair inputs and report structure.

Per training sample = (cell line, drug) pair:
  y       : AUC (primary), log2_ic50 (secondary, may be NaN)
  cell π  : 8-d compartment proportion (BayesPrism, from 06b breast)
  cell Z  : per-compartment expression (Method A — BayesPrism get.exp Z.tilde).
            8 compartments × n_genes per cell line. Stored as a
            (n_cell, 8, n_gene_pca) tensor after per-compartment PCA.
  cell bulk: bulk-expression PCA (for crDRP-bulk ablation)
  drug    : morgan2048_mordred embedding → PCA 128-d

Method A vs B (reported): BayesPrism `get.exp` yields per-sample per-compartment
expression, so we use **A** (sample-specific compartment expression), not the
global signature matrix (B). B is still derivable from signature_matrix_wu if an
ablation wants it.

Outputs (data/processed/crdrp_tensors/):
  index.parquet              (row per pair: ModelID, drug_dpc, drug_name, auc, log2_ic50, fold-able keys)
  cell_pi.npy                (n_cell × 8)            + cell_ids.txt, compartment_names.txt
  cell_Z.npy                 (n_cell × 8 × Zdim)     per-compartment PCA expression
  cell_bulk_pca.npy          (n_cell × bulkdim)
  drug_feat.npy              (n_drug × 128)          + drug_ids.txt
  pair_cell_idx.npy          (n_pair,)  row index into cell_* arrays
  pair_drug_idx.npy          (n_pair,)  row index into drug_feat
  meta.json                  (dims, provenance, PCA explained var)
"""
from __future__ import annotations
import json, logging, sys
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
from io_utils import s3_upload  # noqa: E402

SEED = 7; np.random.seed(SEED)
PROC = PROJ / "data" / "processed"
PROP = PROC / "proportions"
OUT  = PROC / "crdrp_tensors"
LOGS = PROJ / "out" / "logs"
COMPARTMENTS = ["malignant_epithelial","normal_epithelial","CAF","PVL",
                "endothelial","T_NK","B_plasma","myeloid"]
N_DRUG_PCA = 128
N_BULK_PCA = 40       # capped by 45-cell cohort
N_Z_PCA = 50          # per-compartment expression PCA dim

def setup_logger():
    LOGS.mkdir(parents=True, exist_ok=True)
    p = LOGS / f"06c_assemble_tensors_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(p), logging.StreamHandler(sys.stdout)])
log = logging.getLogger("crDRP.step6c")


def main():
    setup_logger()
    OUT.mkdir(parents=True, exist_ok=True)
    log.info(f"Step 6.5b assemble crDRP tensors; seed={SEED}")

    # ---- response ----
    resp = pd.read_parquet(PROC / "breast_response_long.parquet").dropna(subset=["auc"])
    log.info(f"  response pairs (auc nonnull): {len(resp)} "
             f"({resp.ModelID.nunique()} cells × {resp.drug_dpc.nunique()} drugs)")

    # ---- cell proportions (8-state) ----
    pi = pd.read_csv(PROP / "cellline_breast_proportions_8state.csv").set_index("sample")
    pi = pi[COMPARTMENTS]
    log.info(f"  cell proportions: {pi.shape} ; cells {pi.index.nunique()}")

    # ---- per-compartment expression Z (Method A) ----
    Zmats = {}
    for comp in COMPARTMENTS:
        zp = PROP / f"cellline_breast_Z_{comp}.tsv.gz"
        if not zp.exists():
            log.warning(f"  [Z missing] {zp.name} — Method A unavailable for {comp}")
            continue
        z = pd.read_csv(zp, sep="\t").set_index("sample")
        Zmats[comp] = z
    log.info(f"  Z compartments loaded: {len(Zmats)}/{len(COMPARTMENTS)}")
    method = "A_per_sample_Z" if len(Zmats) == len(COMPARTMENTS) else "B_global_signature"
    log.info(f"  Z method: {method}")

    # ---- bulk expression (for ablation) ----
    bulk = pd.read_parquet(PROC / "breast_expression.parquet")

    # ---- drug embeddings → PCA 128 ----
    emb = pd.read_parquet(PROC / "drug_embeddings.parquet")
    gdsc = emb[emb["drug_id"].str.startswith("DPC")].copy()
    X = np.stack(gdsc["embedding"].values).astype(np.float64)
    sc0 = StandardScaler().fit(X)
    ndp = min(N_DRUG_PCA, X.shape[0]-1)
    dpca = PCA(n_components=ndp, random_state=SEED).fit(sc0.transform(X))
    Zd = StandardScaler().fit_transform(dpca.transform(sc0.transform(X)))
    drug_feat = {d: Zd[i] for i, d in enumerate(gdsc["drug_id"].values)}
    drug_evr = float(dpca.explained_variance_ratio_.sum())
    log.info(f"  drug PCA: {ndp}-d, explained var {drug_evr:.3f} (on {len(gdsc)} GDSC drugs)")

    # ---- intersection ----
    cells = sorted(set(resp.ModelID) & set(pi.index) & set(bulk.index)
                   & (set.intersection(*[set(z.index) for z in Zmats.values()]) if Zmats else set(pi.index)))
    drugs = sorted(set(resp.drug_dpc) & set(drug_feat))
    log.info(f"  usable cells: {len(cells)} ; usable drugs: {len(drugs)}")
    pairs = resp[resp.ModelID.isin(cells) & resp.drug_dpc.isin(drugs)].reset_index(drop=True)
    log.info(f"  FINAL usable pairs: {len(pairs)} "
             f"({pairs.ModelID.nunique()} cells × {pairs.drug_dpc.nunique()} drugs)")
    log.info(f"  (dropped {len(resp)-len(pairs)} pairs lacking drug embedding; "
             f"{resp.drug_dpc.nunique()-len(drugs)} drugs had no SMILES/embedding)")

    cell_idx = {c: i for i, c in enumerate(cells)}
    drug_idx = {d: i for i, d in enumerate(drugs)}

    # ---- cell π array ----
    cell_pi = pi.loc[cells].to_numpy(dtype=np.float32)          # n_cell × 8

    # ---- cell Z array (per-compartment PCA) ----
    if Zmats:
        # shared gene set across compartments = columns of any Z (same genes)
        genes = Zmats[COMPARTMENTS[0]].columns
        Zdim = min(N_Z_PCA, len(cells)-1)
        cell_Z = np.zeros((len(cells), len(COMPARTMENTS), Zdim), dtype=np.float32)
        z_evr = {}
        for ci, comp in enumerate(COMPARTMENTS):
            zc = Zmats[comp].loc[cells, genes].to_numpy(dtype=np.float64)
            zc = np.log1p(zc)  # Z.tilde is expression-scale; log for stability
            sc = StandardScaler().fit(zc)
            p = PCA(n_components=Zdim, random_state=SEED).fit(sc.transform(zc))
            cell_Z[:, ci, :] = p.transform(sc.transform(zc)).astype(np.float32)
            z_evr[comp] = float(p.explained_variance_ratio_.sum())
        log.info(f"  cell Z: {cell_Z.shape} (n_cell × 8 × {Zdim}); "
                 f"per-comp PCA evr mean {np.mean(list(z_evr.values())):.3f}")
    else:
        cell_Z = None; Zdim = 0; z_evr = {}

    # ---- bulk PCA ----
    bvar = bulk.loc[cells].var(axis=0).sort_values(ascending=False).head(2000).index
    bx = bulk.loc[cells, bvar].to_numpy(dtype=np.float64)
    nbp = min(N_BULK_PCA, len(cells)-1)
    bpca = PCA(n_components=nbp, random_state=SEED).fit(bx)
    cell_bulk = StandardScaler().fit_transform(bpca.transform(bx)).astype(np.float32)
    bulk_evr = float(bpca.explained_variance_ratio_.sum())
    log.info(f"  cell bulk PCA: {nbp}-d, explained var {bulk_evr:.3f}")

    # ---- drug array ----
    drug_arr = np.stack([drug_feat[d] for d in drugs]).astype(np.float32)

    # ---- pair index arrays ----
    pair_cell = pairs.ModelID.map(cell_idx).to_numpy(np.int32)
    pair_drug = pairs.drug_dpc.map(drug_idx).to_numpy(np.int32)

    # ---- save ----
    np.save(OUT/"cell_pi.npy", cell_pi)
    if cell_Z is not None: np.save(OUT/"cell_Z.npy", cell_Z)
    np.save(OUT/"cell_bulk_pca.npy", cell_bulk)
    np.save(OUT/"drug_feat.npy", drug_arr)
    np.save(OUT/"pair_cell_idx.npy", pair_cell)
    np.save(OUT/"pair_drug_idx.npy", pair_drug)
    (OUT/"cell_ids.txt").write_text("\n".join(cells))
    (OUT/"drug_ids.txt").write_text("\n".join(drugs))
    (OUT/"compartment_names.txt").write_text("\n".join(COMPARTMENTS))
    idx = pairs[["ModelID","drug_dpc","drug_name","auc","log2_ic50"]].copy()
    idx["cell_row"] = pair_cell; idx["drug_row"] = pair_drug
    idx.to_parquet(OUT/"index.parquet", index=False)

    meta = {
        "n_pairs": int(len(pairs)),
        "n_cells": len(cells), "n_drugs": len(drugs),
        "pi_dim": cell_pi.shape[1],
        "Z_method": method, "Z_dim_per_compartment": int(Zdim),
        "Z_shape": list(cell_Z.shape) if cell_Z is not None else None,
        "Z_pca_evr_per_compartment": z_evr,
        "bulk_pca_dim": int(nbp), "bulk_pca_evr": bulk_evr,
        "drug_pca_dim": int(ndp), "drug_pca_evr": drug_evr,
        "compartments": COMPARTMENTS,
        "y_primary": "auc", "y_secondary": "log2_ic50",
        "n_pairs_with_ic50": int(idx["log2_ic50"].notna().sum()),
        "seed": SEED,
        "note": "drug coverage limited to 117/275 GDSC drugs with SMILES→embedding",
    }
    (OUT/"meta.json").write_text(json.dumps(meta, indent=2))
    log.info(f"  wrote tensors to {OUT}")
    for f in OUT.glob("*"):
        s3_upload(f, s3_subpath=f"data/processed/crdrp_tensors/{f.name}")

    log.info("=" * 60)
    log.info("TENSOR STRUCTURE")
    for k, v in meta.items():
        if k != "Z_pca_evr_per_compartment": log.info(f"  {k}: {v}")
    log.info("Done.")


if __name__ == "__main__":
    main()
