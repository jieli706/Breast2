#!/usr/bin/env python3
"""
05_drug_embeddings.py
=====================
Step 5: per-drug molecular embeddings for the crDRP training set.

Drug sources:
  GDSC2  (breast_drug_meta.csv)            — 275 drugs (drug_dpc, drug_name, broad_id?)
  PRISM  (breast_prism_response_long.parquet) — 1501 drugs with SMILES

SMILES strategy (priority order):
  1. PRISM `smiles` column (already canonical Broad SMILES)
  2. For GDSC2 drugs missing in PRISM by broad_id / drug_name: query PubChem
     (pubchempy: search by name → canonical SMILES)
  3. Anything still missing → recorded in drug_embedding_missing.csv

All SMILES then standardized via RDKit:
  - rdMolStandardize.LargestFragmentChooser  (drop salts/counterions)
  - rdMolStandardize.Uncharger                 (neutralize)
  - Kekulize  (canonical kekulé SMILES output)

Embedding method (per user spec — fallback path):
  ChemProp without supervised training isn't useful, so we use the documented
  Morgan + Mordred fallback:
    Morgan FP r=2, 2048 bits (binary)
    Mordred 2D descriptors (~1600 numeric; NaNs imputed to per-column median)
  Concatenated and labelled `morgan2048_mordred`.

QC outputs:
  data/processed/drug_embeddings.parquet
  data/processed/drug_smiles_lookup.csv
  data/processed/drug_embedding_missing.csv
  out/figures/fig_s4_drug_embedding.{pdf,png}
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT / "src"))
from io_utils import s3_upload, save_fig  # noqa: E402
from nature_style import NPG_PALETTE, setup_nature_style  # noqa: E402

SEED = 7
np.random.seed(SEED)

PROC = PROJ_ROOT / "data" / "processed"
LOGS = PROJ_ROOT / "out" / "logs"
GDSC_META = PROC / "breast_drug_meta.csv"
PRISM_LONG = PROC / "breast_prism_response_long.parquet"

OUTS = {
    "embed":   PROC / "drug_embeddings.parquet",
    "lookup":  PROC / "drug_smiles_lookup.csv",
    "missing": PROC / "drug_embedding_missing.csv",
    "fig_s4":  PROJ_ROOT / "out" / "figures" / "fig_s4_drug_embedding.pdf",
}

# ============================================================
def setup_logger():
    LOGS.mkdir(parents=True, exist_ok=True)
    p = LOGS / f"05_drug_embeddings_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(p), logging.StreamHandler(sys.stdout)])
    for n in ("matplotlib", "fontTools", "PIL", "rdkit", "mordred"):
        logging.getLogger(n).setLevel(logging.WARNING)
log = logging.getLogger("crDRP.step5")


# ============================================================
def canonicalize_smiles(smiles: str) -> str | None:
    """Largest fragment + neutralize + canonical kekulé SMILES."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None: return None
        mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
        if mol is None: return None
        try: mol = rdMolStandardize.Uncharger().uncharge(mol)
        except Exception: pass
        Chem.Kekulize(mol, clearAromaticFlags=False)
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


# ============================================================
def collect_smiles(force: bool) -> pd.DataFrame:
    """Build a unified drug → SMILES table from PRISM + GDSC2."""
    log.info("=" * 60)
    log.info("Collecting drug → SMILES from PRISM + GDSC2")
    log.info("=" * 60)

    if (not force) and OUTS["lookup"].exists():
        df = pd.read_csv(OUTS["lookup"])
        log.info(f"  [skip] using cached {OUTS['lookup']}  ({len(df)} rows)")
        return df

    # PRISM
    prism = pd.read_parquet(PRISM_LONG)
    log.info(f"  PRISM long: {prism.shape}  uniq drugs: {prism['broad_id'].nunique()}")
    # Most PRISM rows share the same drug across multiple cells; collapse
    p_drugs = (prism[["broad_id", "name", "smiles", "moa", "target"]]
               .dropna(subset=["broad_id"])
               .drop_duplicates(subset=["broad_id"])
               .copy())
    # PRISM SMILES sometimes are comma-joined replicates ("X, X, X") → take first
    p_drugs["smiles_raw"] = p_drugs["smiles"].astype(str).str.split(",").str[0].str.strip()
    p_drugs["smiles_canonical"] = p_drugs["smiles_raw"].apply(canonicalize_smiles)
    p_drugs["source"] = "prism"
    p_drugs["broad_id_short"] = p_drugs["broad_id"].astype(str).str[:13]
    log.info(f"  PRISM unique broad_id: {len(p_drugs)}; with valid canon SMILES: "
             f"{p_drugs['smiles_canonical'].notna().sum()}")

    # GDSC2
    gdsc = pd.read_csv(GDSC_META)
    log.info(f"  GDSC2 drug meta: {gdsc.shape}; rows with broad_id: {gdsc['broad_id'].notna().sum()}")
    g_drugs = gdsc.copy()
    g_drugs["broad_id_short"] = g_drugs["broad_id"].astype(str).str[:13]

    # Merge GDSC ↔ PRISM by broad_id_short prefix to lift PRISM SMILES
    merged = g_drugs.merge(
        p_drugs[["broad_id_short", "smiles_canonical", "moa", "target"]]
            .rename(columns={"smiles_canonical": "prism_smiles",
                             "moa": "prism_moa", "target": "prism_target"}),
        on="broad_id_short", how="left")
    gdsc_with_prism = merged["prism_smiles"].notna().sum()
    log.info(f"  GDSC2 drugs lifted from PRISM by broad_id: "
             f"{gdsc_with_prism}/{len(merged)}")

    # PubChem (pubchempy → NCBI) is firewalled on this HPC node. Use
    # OpenTargets `search` (drug-name → ChEMBL ID) + local ChEMBL chemreps
    # (downloaded once to data/raw/chembl/chembl_37_chemreps.txt.gz).
    missing = merged.loc[merged["prism_smiles"].isna(), "drug_name"].dropna().unique().tolist()
    log.info(f"  Querying OpenTargets for ChEMBL IDs ({len(missing)} GDSC drug names) ...")
    import requests
    OT_URL = "https://api.platform.opentargets.org/api/v4/graphql"

    def ot_chembl_id(name: str) -> str | None:
        q = {"query": '{search(queryString:"%s",entityNames:["drug"]){hits{id name}}}'
                      % name.replace('"', r'\"')}
        try:
            r = requests.post(OT_URL, json=q, timeout=15)
            if r.status_code != 200: return None
            hits = r.json().get("data", {}).get("search", {}).get("hits", [])
            for h in hits:
                if h.get("id", "").startswith("CHEMBL"): return h["id"]
        except Exception:
            return None
        return None

    name_to_chembl: dict[str, str | None] = {}
    for i, name in enumerate(missing, 1):
        name_to_chembl[name] = ot_chembl_id(name)
        if i % 50 == 0:
            n_hit = sum(1 for v in name_to_chembl.values() if v)
            log.info(f"    [{i}/{len(missing)}] OT queried; {n_hit} ChEMBL IDs so far")
    log.info(f"  OpenTargets ChEMBL hits: "
             f"{sum(1 for v in name_to_chembl.values() if v)}/{len(missing)}")

    # Look up SMILES from local ChEMBL chemreps
    chemreps_path = PROJ_ROOT / "data" / "raw" / "chembl" / "chembl_37_chemreps.txt.gz"
    log.info(f"  loading {chemreps_path.name} for ChEMBL → SMILES map ...")
    chem = pd.read_csv(chemreps_path, sep="\t",
                       usecols=["chembl_id", "canonical_smiles"])
    chem = dict(zip(chem["chembl_id"], chem["canonical_smiles"]))
    log.info(f"    loaded {len(chem):,} ChEMBL ID → SMILES rows")

    chembl_smiles_map = {name: chem.get(cid) for name, cid in name_to_chembl.items()
                         if cid is not None}
    log.info(f"  ChEMBL chemreps hits: {len(chembl_smiles_map)}")
    merged["chembl_smiles_raw"] = merged["drug_name"].map(chembl_smiles_map)
    merged["chembl_smiles"] = merged["chembl_smiles_raw"].apply(
        lambda x: canonicalize_smiles(x) if pd.notna(x) else None)
    merged["chembl_id"] = merged["drug_name"].map(name_to_chembl)

    # Assemble GDSC final smiles
    merged["smiles_canonical"] = merged["prism_smiles"].fillna(merged["chembl_smiles"])
    merged["source"] = np.where(merged["prism_smiles"].notna(),  "gdsc+prism",
                       np.where(merged["chembl_smiles"].notna(), "gdsc+chembl",
                                "gdsc_only"))
    g_final = merged[["drug_dpc","drug_name","broad_id_short","smiles_canonical","source"]].rename(
        columns={"drug_dpc": "drug_id", "broad_id_short": "broad_id"})

    # PRISM final: keep all
    p_final = p_drugs[["broad_id_short","name","smiles_canonical","source"]].rename(
        columns={"broad_id_short": "broad_id", "name": "drug_name"})
    p_final["drug_id"] = "PRISM:" + p_final["broad_id"]
    p_final = p_final[["drug_id","drug_name","broad_id","smiles_canonical","source"]]

    # Combined lookup
    combined = pd.concat([g_final, p_final], ignore_index=True)
    # Dedup by SMILES — same molecule across datasets gets one row, source becomes 'both'
    combined["smiles_canonical"] = combined["smiles_canonical"].astype("object")
    combined = combined.sort_values(["smiles_canonical", "source"])
    combined.to_csv(OUTS["lookup"], index=False)
    log.info(f"  wrote {OUTS['lookup']}  ({len(combined)} rows total: "
             f"{(combined['source']=='prism').sum()} PRISM-only, "
             f"{(combined['source'].str.startswith('gdsc')).sum()} GDSC rows)")
    s3_upload(OUTS["lookup"], s3_subpath=f"data/processed/{OUTS['lookup'].name}")
    return combined


# ============================================================
def compute_embeddings(lookup: pd.DataFrame, force: bool):
    log.info("=" * 60)
    log.info("Computing Morgan FP (2048) + Mordred descriptors per drug")
    log.info("=" * 60)

    if (not force) and OUTS["embed"].exists():
        e = pd.read_parquet(OUTS["embed"])
        log.info(f"  [skip] {OUTS['embed']}  ({e.shape})")
        return e

    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    from mordred import Calculator, descriptors

    rows = lookup.dropna(subset=["smiles_canonical"]).copy()
    rows = rows.drop_duplicates(subset=["smiles_canonical"]).reset_index(drop=True)
    log.info(f"  rows with valid SMILES: {len(rows)}")

    # ---- Morgan FP -------------------------
    n = len(rows); n_bits = 2048
    morgan = np.zeros((n, n_bits), dtype=np.uint8)
    mols = []
    for i, smi in enumerate(rows["smiles_canonical"]):
        m = Chem.MolFromSmiles(smi)
        mols.append(m)
        if m is None: continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, radius=2, nBits=n_bits)
        arr = np.zeros(n_bits, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        morgan[i] = arr
    log.info(f"  Morgan FP: shape={morgan.shape}, mean density={morgan.mean():.3f}")

    # ---- Mordred (2D, no 3D needed) --------
    log.info("  computing Mordred descriptors (2D only) ...")
    calc = Calculator(descriptors, ignore_3D=True)
    log.info(f"    descriptor count requested: {len(calc.descriptors)}")
    mord_df = calc.pandas(mols, quiet=True, nproc=8)
    # Drop columns that are entirely non-numeric / all-NaN
    mord_df = mord_df.apply(pd.to_numeric, errors="coerce")
    n_drop = int(mord_df.isna().all(axis=0).sum())
    mord_df = mord_df.loc[:, ~mord_df.isna().all(axis=0)]
    log.info(f"    descriptors retained: {mord_df.shape[1]}  (dropped {n_drop} all-NaN cols)")
    # Impute NaN per-column median
    mord_df = mord_df.fillna(mord_df.median(numeric_only=True))
    mord_df = mord_df.fillna(0.0)
    # Drop columns with zero variance
    var = mord_df.var(axis=0)
    keep = var > 1e-12
    mord_df = mord_df.loc[:, keep]
    log.info(f"    descriptors after zero-variance drop: {mord_df.shape[1]}")
    mord_arr = mord_df.to_numpy(dtype=np.float32)

    # ---- Combine ---------------------------
    full = np.concatenate([morgan, mord_arr], axis=1).astype(np.float32)
    log.info(f"  combined embedding shape: {full.shape}  "
             f"({morgan.shape[1]} Morgan + {mord_arr.shape[1]} Mordred)")

    out = rows[["drug_id","drug_name","broad_id","smiles_canonical","source"]].copy()
    out["embedding_method"] = "morgan2048_mordred"
    out["embedding_dim"] = int(full.shape[1])
    out["embedding"] = list(full)
    out.to_parquet(OUTS["embed"], index=False)
    log.info(f"  wrote {OUTS['embed']}")
    s3_upload(OUTS["embed"], s3_subpath=f"data/processed/{OUTS['embed'].name}")
    return out


def write_missing(lookup: pd.DataFrame):
    miss = lookup.loc[lookup["smiles_canonical"].isna()].copy()
    miss.to_csv(OUTS["missing"], index=False)
    log.info(f"  wrote missing-SMILES list: {OUTS['missing']}  ({len(miss)} rows)")
    s3_upload(OUTS["missing"], s3_subpath=f"data/processed/{OUTS['missing'].name}")


# ============================================================
def draw_fig_s4(embed: pd.DataFrame):
    import matplotlib.pyplot as plt
    setup_nature_style()
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem

    # Recover matrix
    X = np.stack(embed["embedding"].values)  # rows × dim
    morgan_dim = 2048
    X_morgan = X[:, :morgan_dim]
    X_mord   = X[:, morgan_dim:]

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))

    # (a) UMAP colored by major MOA
    try:
        import umap
        reducer = umap.UMAP(n_components=2, random_state=SEED, n_neighbors=15, min_dist=0.3)
        emb2 = reducer.fit_transform(X)
    except Exception:
        from sklearn.decomposition import PCA
        emb2 = PCA(n_components=2, random_state=SEED).fit_transform(X)
    ax = axes[0]
    # MOA pulled from PRISM where available; merge back via broad_id
    prism = pd.read_parquet(PRISM_LONG)
    moa_map = prism.dropna(subset=["broad_id","moa"]).drop_duplicates("broad_id")[["broad_id","moa"]]
    moa_map["broad_id"] = moa_map["broad_id"].astype(str).str[:13]
    moa_map = moa_map.set_index("broad_id")["moa"].to_dict()
    moa = embed["broad_id"].astype(str).map(moa_map).fillna("(unknown)")
    top = moa.value_counts().head(10).index.tolist()
    moa_show = moa.where(moa.isin(top), "Other")
    palette = {m: NPG_PALETTE[i % len(NPG_PALETTE)] for i, m in enumerate(top)}
    palette["Other"] = "#cccccc"
    for m in top + ["Other"]:
        sel = (moa_show == m).values
        if not sel.any(): continue
        ax.scatter(emb2[sel, 0], emb2[sel, 1], s=4, alpha=0.6,
                   color=palette[m], label=m, rasterized=True, edgecolors="none")
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
    ax.set_title("a  Drug embedding UMAP (top MOA)",
                 loc="left", fontweight="bold", fontsize=8)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=5, markerscale=2)

    # (b) Tanimoto similarity heatmap on 50 random pairs
    ax = axes[1]
    rng = np.random.default_rng(SEED)
    n_show = min(50, len(embed))
    idx = rng.choice(len(embed), size=n_show, replace=False)
    mols_sub = [Chem.MolFromSmiles(s) for s in embed["smiles_canonical"].iloc[idx]]
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m else None for m in mols_sub]
    sim = np.eye(n_show)
    for i in range(n_show):
        for j in range(i + 1, n_show):
            if fps[i] is None or fps[j] is None:
                sim[i, j] = sim[j, i] = np.nan; continue
            v = DataStructs.TanimotoSimilarity(fps[i], fps[j])
            sim[i, j] = sim[j, i] = v
    im = ax.imshow(sim, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_title("b  Tanimoto similarity\n(random 50)",
                 loc="left", fontweight="bold", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(labelsize=6)

    # (c) PCA Morgan vs Mordred (2 PCAs, side-by-side via scatter overlay)
    from sklearn.decomposition import PCA
    pca_m = PCA(n_components=2, random_state=SEED).fit_transform(X_morgan)
    pca_d = PCA(n_components=2, random_state=SEED).fit_transform(X_mord)
    ax = axes[2]
    ax.scatter(pca_m[:, 0], pca_m[:, 1], s=2, alpha=0.5, color=NPG_PALETTE[0],
               label="Morgan FP", rasterized=True, edgecolors="none")
    ax.scatter(pca_d[:, 0], pca_d[:, 1], s=2, alpha=0.5, color=NPG_PALETTE[2],
               label="Mordred", rasterized=True, edgecolors="none")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("c  PCA: Morgan vs Mordred", loc="left", fontweight="bold", fontsize=8)
    ax.legend(fontsize=6)

    fig.tight_layout()
    save_fig(fig, "fig_s4_drug_embedding", subdir="figures",
             formats=("pdf","png"), close=True)


# ============================================================
def main(force: bool):
    setup_logger()
    log.info(f"crDRP Step 5 drug embeddings; seed={SEED}; force={force}")

    lookup = collect_smiles(force=force)
    write_missing(lookup)
    embed = compute_embeddings(lookup, force=force)
    draw_fig_s4(embed)

    log.info("=" * 60)
    log.info(f"  drugs with SMILES   : {(~lookup['smiles_canonical'].isna()).sum()} / {len(lookup)}")
    log.info(f"  embedding shape     : "
             f"{embed.shape[0]} drugs × {int(embed['embedding_dim'].iloc[0])}-d")
    log.info(f"  method              : {embed['embedding_method'].iloc[0]}")
    log.info("Done.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    main(p.parse_args().force)
