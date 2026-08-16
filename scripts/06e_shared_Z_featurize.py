#!/usr/bin/env python3
"""
06e_shared_Z_featurize.py
=========================
Build a SHARED per-compartment Z PCA basis so pan-cancer (pretrain) and breast
(finetune) Z̃ live in the same feature space — required for crDRP weight sharing.

- Fit per-compartment PCA on pan-cancer Z̃ (1719 cells; robust), Dz=64.
- Project pan-cancer AND breast Z̃ into that basis (common gene set).
- Write pan-cancer pretrain tensors (proportions π, Z, drug feat, pairs).
- Re-featurize breast cell_Z (45×8×44 → 45×8×64) in the shared basis; rewrite
  data/processed/crdrp_tensors/cell_Z.npy + meta.

Outputs:
  data/processed/crdrp_tensors_pancancer/  (pi, Z, drug_feat, pair idx, index, meta)
  data/processed/crdrp_tensors/cell_Z.npy  (overwritten, shared-basis, Dz=64)
  data/processed/crdrp_tensors/z_pca_basis.npz (shared PCA per compartment, for reuse)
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
from io_utils import s3_upload  # noqa

SEED = 7; np.random.seed(SEED)
PROC = PROJ / "data" / "processed"
PROP = PROC / "proportions"
TEN_B = PROC / "crdrp_tensors"
TEN_P = PROC / "crdrp_tensors_pancancer"
LOGS = PROJ / "out" / "logs"
COMP = ["malignant_epithelial","normal_epithelial","CAF","PVL",
        "endothelial","T_NK","B_plasma","myeloid"]
DZ = 64

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(LOGS / f"06e_shared_Z_{datetime.now():%Y%m%d_%H%M%S}.log"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("crDRP.step6e")


def load_Z(cohort, comp):
    z = pd.read_csv(PROP / f"cellline_{cohort}_Z_{comp}.tsv.gz", sep="\t").set_index("sample")
    return z


def main():
    TEN_P.mkdir(parents=True, exist_ok=True)
    log.info(f"shared Z featurize; Dz={DZ}; seed={SEED}")

    # common gene set across cohorts (breast 15320, pancancer 15317)
    gb = load_Z("breast", COMP[0]).columns
    gp = load_Z("pancancer", COMP[0]).columns
    genes = sorted(set(gb) & set(gp))
    log.info(f"  common Z genes (breast ∩ pancancer): {len(genes)}")

    # ---- fit per-compartment PCA on pan-cancer, project both ----
    pca_store = {}
    pan_Z_list, br_Z_list = [], []
    pan_cells = load_Z("pancancer", COMP[0]).index.tolist()
    br_cells = load_Z("breast", COMP[0]).index.tolist()
    z_evr = {}
    for comp in COMP:
        zp = np.log1p(load_Z("pancancer", comp).loc[pan_cells, genes].to_numpy(np.float64))
        zb = np.log1p(load_Z("breast", comp).loc[br_cells, genes].to_numpy(np.float64))
        sc = StandardScaler().fit(zp)
        pca = PCA(n_components=DZ, random_state=SEED).fit(sc.transform(zp))
        post = StandardScaler().fit(pca.transform(sc.transform(zp)))  # standardize PCs on pancancer
        pan_Z_list.append(post.transform(pca.transform(sc.transform(zp))).astype(np.float32))
        br_Z_list.append(post.transform(pca.transform(sc.transform(zb))).astype(np.float32))
        z_evr[comp] = float(pca.explained_variance_ratio_.sum())
        pca_store[f"{comp}_mean"] = sc.mean_; pca_store[f"{comp}_scale"] = sc.scale_
        pca_store[f"{comp}_comp"] = pca.components_; pca_store[f"{comp}_pmean"] = post.mean_
        pca_store[f"{comp}_pscale"] = post.scale_
    pan_Z = np.stack(pan_Z_list, axis=1)   # (n_pan, 8, DZ)
    br_Z = np.stack(br_Z_list, axis=1)     # (45, 8, DZ)
    log.info(f"  pan Z {pan_Z.shape}, breast Z {br_Z.shape}; per-comp evr mean {np.mean(list(z_evr.values())):.3f}")
    np.savez_compressed(TEN_B / "z_pca_basis.npz", genes=np.array(genes), **pca_store)

    # ---- pan-cancer proportions ----
    pi_pan = pd.read_csv(PROP / "cellline_pancancer_proportions_8state.csv").set_index("sample")[COMP]
    pi_pan = pi_pan.loc[pan_cells]

    # ---- drug features: reuse breast tensor drug basis (same 117 GDSC drugs) ----
    drug_feat = np.load(TEN_B / "drug_feat.npy")
    drug_ids = (TEN_B / "drug_ids.txt").read_text().splitlines()
    drug_idx = {d: i for i, d in enumerate(drug_ids)}
    log.info(f"  drug feat (reused): {drug_feat.shape}, {len(drug_ids)} drugs")

    # ---- pan-cancer response pairs ----
    resp = pd.read_parquet(PROC / "pancancer_response_long.parquet").dropna(subset=["auc"])
    cell_idx = {c: i for i, c in enumerate(pan_cells)}
    resp = resp[resp.ModelID.isin(cell_idx) & resp.drug_dpc.isin(drug_idx)].reset_index(drop=True)
    log.info(f"  pan-cancer pairs (cell w/ Z̃ ∩ drug w/ embedding): {len(resp)} "
             f"({resp.ModelID.nunique()} cells × {resp.drug_dpc.nunique()} drugs)")

    pair_cell = resp.ModelID.map(cell_idx).to_numpy(np.int32)
    pair_drug = resp.drug_dpc.map(drug_idx).to_numpy(np.int32)

    np.save(TEN_P / "cell_pi.npy", pi_pan.to_numpy(np.float32))
    np.save(TEN_P / "cell_Z.npy", pan_Z)
    np.save(TEN_P / "drug_feat.npy", drug_feat)
    np.save(TEN_P / "pair_cell_idx.npy", pair_cell)
    np.save(TEN_P / "pair_drug_idx.npy", pair_drug)
    (TEN_P / "cell_ids.txt").write_text("\n".join(pan_cells))
    (TEN_P / "drug_ids.txt").write_text("\n".join(drug_ids))
    resp[["ModelID","drug_dpc","auc","log2_ic50"]].assign(
        cell_row=pair_cell, drug_row=pair_drug).to_parquet(TEN_P / "index.parquet", index=False)

    # ---- re-featurize breast cell_Z in shared basis ----
    np.save(TEN_B / "cell_Z.npy", br_Z)
    bm = json.loads((TEN_B / "meta.json").read_text())
    bm["Z_dim_per_compartment"] = DZ; bm["Z_shape"] = list(br_Z.shape)
    bm["Z_basis"] = "shared_pancancer_PCA_Dz64"; bm["Z_pca_evr_per_compartment"] = z_evr
    (TEN_B / "meta.json").write_text(json.dumps(bm, indent=2))

    meta = {"n_pairs": int(len(resp)), "n_cells": len(pan_cells), "n_drugs": len(drug_ids),
            "pi_dim": 8, "Z_dim_per_compartment": DZ, "Z_shape": list(pan_Z.shape),
            "drug_dim": int(drug_feat.shape[1]), "Z_basis": "shared_pancancer_PCA_Dz64",
            "Z_pca_evr_per_compartment": z_evr, "common_genes": len(genes), "seed": SEED}
    (TEN_P / "meta.json").write_text(json.dumps(meta, indent=2))

    for f in list(TEN_P.glob("*")) + [TEN_B / "cell_Z.npy", TEN_B / "z_pca_basis.npz", TEN_B / "meta.json"]:
        sub = "crdrp_tensors_pancancer" if f.parent.name.endswith("pancancer") else "crdrp_tensors"
        s3_upload(f, s3_subpath=f"data/processed/{sub}/{f.name}")

    log.info("=" * 60)
    log.info(f"  pan-cancer pretrain tensor: {len(resp)} pairs, "
             f"{len(pan_cells)} cells × {len(drug_ids)} drugs")
    log.info(f"  Z shared basis Dz={DZ}, evr mean {np.mean(list(z_evr.values())):.3f}")
    log.info(f"  breast cell_Z re-featurized → {br_Z.shape}")
    log.info("Done.")


if __name__ == "__main__":
    main()
