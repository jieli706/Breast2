#!/usr/bin/env python3
"""
04d_assemble_proportions.py
===========================
Step 4d: assemble final compartment-proportion tables + QC figure.

TCGA: take BayesPrism 8-state proportions (from 04c) and JOIN to:
      - GDC clinical (age, stage, ER/PR/HER2)
      - GDC survival (OS, OS.time)
      - Pan-Cancer Atlas PAM50 (from TCGASubtype.20170308)
METABRIC: no BayesPrism (microarray, not raw counts) → use the Wu 8-compartment
          signature matrix and run NNLS deconvolution per sample, then JOIN to
          cBioPortal clinical (PAM50, IntClust, OS).

Outputs:
  data/processed/proportions/tcga_proportions.parquet
  data/processed/proportions/metabric_proportions.parquet
  out/figures/fig_s3_deconvolution.{pdf,png}
  out/tables/tbl_s3_deconv_summary.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT / "src"))
from io_utils import s3_upload, save_fig, save_table  # noqa: E402
from nature_style import NPG_PALETTE, setup_nature_style  # noqa: E402

SEED = 7
np.random.seed(SEED)

PROC = PROJ_ROOT / "data" / "processed"
RAW  = PROJ_ROOT / "data" / "raw" / "bulk"
LOGS = PROJ_ROOT / "out" / "logs"

INPUTS = {
    "tcga_state": PROC / "proportions" / "tcga_proportions_bayesprism.csv",
    "tcga_type":  PROC / "proportions" / "tcga_proportions_bayesprism_type.csv",
    "tcga_clin":  RAW / "tcga" / "TCGA-BRCA.clinical.tsv.gz",
    "tcga_surv":  RAW / "tcga" / "TCGA-BRCA.survival.tsv.gz",
    "tcga_subt":  RAW / "tcga" / "TCGASubtype.20170308.tsv.gz",
    "met_expr":   RAW / "metabric" / "data_mrna_illumina_microarray.txt",
    "met_pat":    RAW / "metabric" / "data_clinical_patient.txt",
    "met_samp":   RAW / "metabric" / "data_clinical_sample.txt",
    "sig":        PROC / "signature_matrix_wu.parquet",
}
OUTS = {
    "tcga_props":    PROC / "proportions" / "tcga_proportions.parquet",
    "metabric_props": PROC / "proportions" / "metabric_proportions.parquet",
    "fig_s3":         PROJ_ROOT / "out" / "figures" / "fig_s3_deconvolution.pdf",
    "tbl_s3":         PROJ_ROOT / "out" / "tables"  / "tbl_s3_deconv_summary.csv",
}
COMPARTMENT_ORDER = [
    "malignant_epithelial", "normal_epithelial",
    "CAF", "PVL", "endothelial", "T_NK", "B_plasma", "myeloid",
]

def setup_logger():
    LOGS.mkdir(parents=True, exist_ok=True)
    p = LOGS / f"04d_assemble_proportions_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(p), logging.StreamHandler(sys.stdout)])
    for n in ("matplotlib", "fontTools", "PIL"):
        logging.getLogger(n).setLevel(logging.WARNING)
log = logging.getLogger("crDRP.step4d")


# ============================================================
def assemble_tcga():
    log.info("=" * 60)
    log.info("Assembling TCGA proportions + clinical + survival + PAM50")
    log.info("=" * 60)

    state = pd.read_csv(INPUTS["tcga_state"])
    state = state.rename(columns={"sample": "sample_id"})
    log.info(f"  BayesPrism state proportions: {state.shape}")

    # Patient ID (TCGA-XX-XXXX) for joining survival
    state["patient_id"] = state["sample_id"].str.split("-").str[:3].str.join("-")
    # sampleID without vial letter (TCGA-XX-XXXX-01) for joining PAM50
    state["sample_short"] = state["sample_id"].str.replace(r"([0-9]{2})[A-Z]?$", r"\1", regex=True)

    # Survival
    surv = pd.read_csv(INPUTS["tcga_surv"], sep="\t")
    # Columns: sample, OS.time, OS, _PATIENT
    surv["sample_short"] = surv["sample"].str.replace(r"([0-9]{2})[A-Z]?$", r"\1", regex=True)
    log.info(f"  survival rows: {len(surv)}; joining on sample_short")
    out = state.merge(surv[["sample_short", "OS.time", "OS"]].rename(
        columns={"OS.time": "os_time_days", "OS": "os_event"}),
        on="sample_short", how="left")

    # Clinical (Xena GDC phenotype table, ~85 cols)
    clin = pd.read_csv(INPUTS["tcga_clin"], sep="\t", low_memory=False)
    clin_cols_map = {
        "sample":                         "sample_id",
        "age_at_index.demographic":       "age",
        "ajcc_pathologic_stage.diagnoses":"stage",
        "ajcc_pathologic_t.diagnoses":    "T",
        "ajcc_pathologic_n.diagnoses":    "N",
        "ajcc_pathologic_m.diagnoses":    "M",
        "primary_diagnosis.diagnoses":    "histology",
        "vital_status.demographic":       "vital",
    }
    avail = {k: v for k, v in clin_cols_map.items() if k in clin.columns}
    log.info(f"  clinical cols matched: {list(avail.values())}")
    clin_sub = clin[list(avail)].rename(columns=avail)
    out = out.merge(clin_sub, on="sample_id", how="left")

    # Pan-Cancer Atlas PAM50
    subt = pd.read_csv(INPUTS["tcga_subt"], sep="\t")
    log.info(f"  pancan subtype table: {subt.shape}  cols={list(subt.columns)[:6]}")
    # Filter BRCA rows: Subtype_Selected starts with "BRCA."
    brca_sub = subt[subt["Subtype_Selected"].str.startswith("BRCA.", na=False)].copy()
    brca_sub["pam50"] = brca_sub["Subtype_Selected"].str.replace("BRCA.", "", regex=False)
    # Note: their sampleID is "TCGA-XX-XXXX-01" (no vial letter) — matches our sample_short
    brca_sub = brca_sub.rename(columns={"sampleID": "sample_short"})
    log.info(f"  BRCA PAM50 rows: {len(brca_sub)}; values: "
             f"{brca_sub['pam50'].value_counts().to_dict()}")
    out = out.merge(brca_sub[["sample_short", "pam50"]],
                    on="sample_short", how="left")

    log.info(f"  TCGA join summary: {len(out)} samples; "
             f"with PAM50: {out['pam50'].notna().sum()}; "
             f"with survival: {out['os_time_days'].notna().sum()}; "
             f"with stage: {out.get('stage', pd.Series()).notna().sum() if 'stage' in out.columns else 0}")
    out["deconv_method"] = "BayesPrism"
    out.to_parquet(OUTS["tcga_props"], index=False)
    log.info(f"  wrote {OUTS['tcga_props']}  ({out.shape})")
    s3_upload(OUTS["tcga_props"], s3_subpath=f"data/processed/proportions/{OUTS['tcga_props'].name}")
    return out


# ============================================================
def deconvolve_metabric():
    log.info("=" * 60)
    log.info("METABRIC deconvolution via NNLS on Wu signature")
    log.info("=" * 60)

    # Signature: gene × 8 compartments, log-norm mean
    sig = pd.read_parquet(INPUTS["sig"])
    log.info(f"  signature matrix: {sig.shape}; cols: {list(sig.columns)}")

    # METABRIC microarray: Hugo_Symbol \t Entrez_Gene_Id \t sample columns
    log.info(f"  reading {INPUTS['met_expr']} (this is ~690 MB)")
    expr = pd.read_csv(INPUTS["met_expr"], sep="\t", low_memory=False)
    log.info(f"  raw shape: {expr.shape}; first cols: {list(expr.columns)[:5]}")
    # Index by Hugo_Symbol; drop Entrez column; collapse dup symbols by mean
    if "Hugo_Symbol" not in expr.columns:
        raise RuntimeError("Expected Hugo_Symbol column in METABRIC expression")
    expr = expr.drop(columns=[c for c in ("Entrez_Gene_Id",) if c in expr.columns])
    expr = expr.dropna(subset=["Hugo_Symbol"])
    expr["Hugo_Symbol"] = expr["Hugo_Symbol"].astype(str)
    expr = expr.groupby("Hugo_Symbol").mean(numeric_only=True)
    log.info(f"  after dedup by Hugo_Symbol: {expr.shape}")

    # Intersect with signature genes
    inter = sorted(set(expr.index) & set(sig.index))
    log.info(f"  gene intersection (METABRIC ∩ sig): {len(inter):,}")
    expr_sub = expr.loc[inter]
    sig_sub = sig.loc[inter]

    # METABRIC is log-quantile-normalized; for NNLS against log-norm signature
    # we just use values as-is (both are roughly log-scale, scipy nnls finds
    # nonneg coefficients of compartments). Per sample: solve x in
    #   sig_sub (gene × 8) @ x = expr_sub[sample] (gene,);  x >= 0
    # then normalize x to sum 1.
    # Some METABRIC samples have NaN per-gene (probes that failed QC). Fill
    # per-gene with row median across all samples (cheap, conservative).
    n_nan_pre = int(expr_sub.isna().sum().sum())
    if n_nan_pre:
        log.info(f"  expr has {n_nan_pre:,} NaN entries; filling per-gene median")
        expr_sub = expr_sub.apply(lambda r: r.fillna(r.median()), axis=1)
        # If a gene is all-NaN, fillna(0) as fallback
        expr_sub = expr_sub.fillna(0.0)

    A = sig_sub.to_numpy(dtype=np.float64)
    samples = expr_sub.columns.tolist()
    n_samples = len(samples)
    props = np.zeros((n_samples, A.shape[1]))
    log.info(f"  NNLS over {n_samples} samples × 8 compartments ...")
    for i, s in enumerate(samples):
        b = expr_sub[s].to_numpy(dtype=np.float64)
        if not np.isfinite(b).all():
            b = np.where(np.isfinite(b), b, 0.0)
        x, _ = nnls(A, b, maxiter=1000)
        if x.sum() > 0: x = x / x.sum()
        props[i] = x
        if (i + 1) % 500 == 0:
            log.info(f"    {i+1}/{n_samples} done")
    props_df = pd.DataFrame(props, index=samples, columns=sig_sub.columns)
    props_df.index.name = "sample_id"
    props_df = props_df[COMPARTMENT_ORDER]
    props_df = props_df.reset_index()
    log.info(f"  done. per-compartment mean proportion:")
    for c in COMPARTMENT_ORDER:
        log.info(f"    {c:25s} {props_df[c].mean():.3f}")

    # ---- METABRIC clinical join -------------
    pat = pd.read_csv(INPUTS["met_pat"], sep="\t", comment="#")
    samp = pd.read_csv(INPUTS["met_samp"], sep="\t", comment="#")
    log.info(f"  clinical_patient: {pat.shape}; clinical_sample: {samp.shape}")
    # METABRIC sample IDs in microarray match clinical_sample SAMPLE_ID
    pam_col = None
    for c in ("CLAUDIN_SUBTYPE", "PAM50_AND_CLAUDIN", "PAM50_SUBTYPE", "INTCLUST"):
        if c in samp.columns or c in pat.columns: pam_col = c; break
    log.info(f"  candidate METABRIC subtype col: {pam_col}")
    clin = samp.merge(pat, on="PATIENT_ID", how="left", suffixes=("", "_pat"))
    keep_clin = [c for c in ["SAMPLE_ID","PATIENT_ID","ER_STATUS","HER2_STATUS","PR_STATUS",
                             "GRADE","TUMOR_SIZE","TUMOR_STAGE","OS_MONTHS","OS_STATUS",
                             "AGE_AT_DIAGNOSIS","CLAUDIN_SUBTYPE","INTCLUST",
                             "CANCER_TYPE_DETAILED"] if c in clin.columns]
    clin = clin[keep_clin].rename(columns={"SAMPLE_ID": "sample_id"})
    if "CLAUDIN_SUBTYPE" in clin.columns:
        clin = clin.rename(columns={"CLAUDIN_SUBTYPE": "pam50"})

    out = props_df.merge(clin, on="sample_id", how="left")
    out["deconv_method"] = "NNLS"
    log.info(f"  METABRIC join: {len(out)} samples; with pam50: "
             f"{out['pam50'].notna().sum() if 'pam50' in out.columns else 0}")
    out.to_parquet(OUTS["metabric_props"], index=False)
    log.info(f"  wrote {OUTS['metabric_props']}  ({out.shape})")
    s3_upload(OUTS["metabric_props"],
              s3_subpath=f"data/processed/proportions/{OUTS['metabric_props'].name}")
    return out


# ============================================================
def draw_fig_s3(tcga: pd.DataFrame, metabric: pd.DataFrame):
    log.info("=" * 60)
    log.info("Drawing fig_s3 + tbl_s3")
    log.info("=" * 60)
    setup_nature_style()

    pam50_order  = ["LumA", "LumB", "Her2", "Basal", "Normal"]
    pam50_colors = {"LumA":  "#00A087", "LumB":  "#3C5488",
                    "Her2":  "#4DBBD5", "Basal": "#E64B35",
                    "Normal":"#B09C85"}
    palette_comp = {c: NPG_PALETTE[i % len(NPG_PALETTE)]
                    for i, c in enumerate(COMPARTMENT_ORDER)}

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.0))

    # (a) TCGA per-compartment boxplot by PAM50
    ax = axes[0, 0]
    sub = tcga.dropna(subset=["pam50"]).copy()
    sub["pam50"] = pd.Categorical(sub["pam50"], categories=pam50_order, ordered=True)
    sub = sub.dropna(subset=["pam50"])
    n_comp = len(COMPARTMENT_ORDER)
    gap = 0.15
    width = (1 - gap) / len(pam50_order)
    for j, comp in enumerate(COMPARTMENT_ORDER):
        for k, pam in enumerate(pam50_order):
            vals = sub.loc[sub["pam50"] == pam, comp].dropna().values
            if not len(vals): continue
            x = j + (k - (len(pam50_order) - 1) / 2) * width
            ax.boxplot(vals, positions=[x], widths=width * 0.85,
                       patch_artist=True,
                       boxprops=dict(facecolor=pam50_colors[pam], edgecolor="black",
                                     linewidth=0.4),
                       medianprops=dict(color="black", linewidth=0.6),
                       whiskerprops=dict(linewidth=0.4),
                       capprops=dict(linewidth=0.4),
                       flierprops=dict(marker=".", markersize=1.5,
                                       markerfacecolor="grey",
                                       markeredgecolor="none", alpha=0.4),
                       showfliers=True)
    ax.set_xticks(range(n_comp))
    ax.set_xticklabels(COMPARTMENT_ORDER, rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("Proportion")
    ax.set_title("a  TCGA (BayesPrism) — compartments × PAM50",
                 loc="left", fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=pam50_colors[p]) for p in pam50_order]
    ax.legend(handles, pam50_order, fontsize=6, ncol=5,
              loc="upper center", bbox_to_anchor=(0.5, -0.30), frameon=False)

    # (b) METABRIC per-compartment by PAM50/Claudin
    ax = axes[0, 1]
    if "pam50" in metabric.columns:
        m_pam_order = [p for p in ["LumA","LumB","Her2","Basal","Normal","claudin-low"]
                       if p in metabric["pam50"].dropna().unique().tolist()]
        sub = metabric.dropna(subset=["pam50"]).copy()
        sub["pam50"] = pd.Categorical(sub["pam50"], categories=m_pam_order, ordered=True)
        sub = sub.dropna(subset=["pam50"])
        width = (1 - gap) / max(1, len(m_pam_order))
        for j, comp in enumerate(COMPARTMENT_ORDER):
            for k, pam in enumerate(m_pam_order):
                vals = sub.loc[sub["pam50"] == pam, comp].dropna().values
                if not len(vals): continue
                col = pam50_colors.get(pam, "#888888")
                x = j + (k - (len(m_pam_order) - 1) / 2) * width
                ax.boxplot(vals, positions=[x], widths=width * 0.85,
                           patch_artist=True,
                           boxprops=dict(facecolor=col, edgecolor="black",
                                         linewidth=0.4),
                           medianprops=dict(color="black", linewidth=0.6),
                           whiskerprops=dict(linewidth=0.4),
                           capprops=dict(linewidth=0.4),
                           flierprops=dict(marker=".", markersize=1.5,
                                           markerfacecolor="grey",
                                           markeredgecolor="none", alpha=0.4),
                           showfliers=True)
        ax.set_xticks(range(n_comp))
        ax.set_xticklabels(COMPARTMENT_ORDER, rotation=45, ha="right", fontsize=6)
        ax.set_ylabel("Proportion (MuSiC)")
        ax.set_title("b  METABRIC (MuSiC) — compartments × subtype",
                     loc="left", fontweight="bold")
        handles = [plt.Rectangle((0, 0), 1, 1, color=pam50_colors.get(p, "#888888"))
                   for p in m_pam_order]
        ax.legend(handles, m_pam_order, fontsize=6, ncol=len(m_pam_order),
                  loc="upper center", bbox_to_anchor=(0.5, -0.30), frameon=False)

    # (c) malignant fraction vs PAM50 (TCGA + METABRIC overlay)
    ax = axes[1, 0]
    pieces = []
    for label, df in [("TCGA", tcga), ("METABRIC", metabric)]:
        if "pam50" not in df.columns: continue
        sub = df.dropna(subset=["pam50", "malignant_epithelial"]).copy()
        sub["pam50"] = sub["pam50"].astype(str)
        sub["dataset"] = label
        pieces.append(sub[["pam50", "malignant_epithelial", "dataset"]])
    long = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    pam_show = [p for p in (pam50_order + ["claudin-low"])
                if p in long["pam50"].unique().tolist()]
    ds_offsets = {"TCGA": -0.18, "METABRIC": +0.18}
    for i, pam in enumerate(pam_show):
        for ds in ("TCGA", "METABRIC"):
            v = long.loc[(long["pam50"] == pam) & (long["dataset"] == ds),
                         "malignant_epithelial"].values
            if not len(v): continue
            col = "#E64B35" if ds == "TCGA" else "#4DBBD5"
            ax.boxplot(v, positions=[i + ds_offsets[ds]], widths=0.3,
                       patch_artist=True,
                       boxprops=dict(facecolor=col, edgecolor="black", linewidth=0.4),
                       medianprops=dict(color="black", linewidth=0.6),
                       whiskerprops=dict(linewidth=0.4),
                       capprops=dict(linewidth=0.4),
                       flierprops=dict(marker=".", markersize=1.5,
                                       markerfacecolor="grey",
                                       markeredgecolor="none", alpha=0.4),
                       showfliers=True)
    ax.set_xticks(range(len(pam_show)))
    ax.set_xticklabels(pam_show, rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("Malignant epithelial proportion")
    ax.set_title("c  Malignant fraction vs PAM50",
                 loc="left", fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#E64B35", "#4DBBD5")]
    ax.legend(handles, ["TCGA (BayesPrism)", "METABRIC (MuSiC)"], fontsize=6,
              loc="upper right")

    # (d) malignant fraction distribution histogram
    ax = axes[1, 1]
    ax.hist(tcga["malignant_epithelial"].dropna().values, bins=40,
            color="#E64B35", alpha=0.6, label=f"TCGA (n={len(tcga)})",
            edgecolor="white", linewidth=0.4)
    if "malignant_epithelial" in metabric.columns:
        ax.hist(metabric["malignant_epithelial"].dropna().values, bins=40,
                color="#4DBBD5", alpha=0.6,
                label=f"METABRIC (n={len(metabric)})",
                edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Malignant epithelial proportion (tumor purity proxy)")
    ax.set_ylabel("Samples")
    ax.legend(fontsize=7)
    ax.set_title("d  Tumor purity distribution", loc="left", fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 1])
    save_fig(fig, "fig_s3_deconvolution", subdir="figures",
             formats=("pdf", "png"), close=True)


def write_tbl_s3(tcga: pd.DataFrame, metabric: pd.DataFrame):
    rows = []
    for label, df in [("TCGA", tcga), ("METABRIC", metabric)]:
        rows.append({"cohort": label, "key": "n_samples", "value": int(len(df))})
        rows.append({"cohort": label, "key": "with_pam50",
                     "value": int(df["pam50"].notna().sum()) if "pam50" in df.columns else 0})
        for c in COMPARTMENT_ORDER:
            if c not in df.columns: continue
            rows.append({"cohort": label, "key": f"mean_prop_{c}",
                         "value": float(df[c].mean())})
        if "pam50" in df.columns:
            for pam in df["pam50"].dropna().unique():
                rows.append({"cohort": label, "key": f"mean_mal_{pam}",
                             "value": float(df.loc[df["pam50"] == pam,
                                                   "malignant_epithelial"].mean())})
    save_table(pd.DataFrame(rows), "tbl_s3_deconv_summary",
               subdir="tables", formats=("csv",), index=False)


# ============================================================
def main(force: bool):
    setup_logger()
    log.info(f"crDRP Step 4d; seed={SEED}; force={force}")
    if (not force) and all(OUTS[k].exists() for k in
                           ("tcga_props","metabric_props","fig_s3","tbl_s3")):
        log.info("All outputs already exist; --force to rebuild. Exiting.")
        return
    tcga = assemble_tcga()
    metabric = deconvolve_metabric()
    draw_fig_s3(tcga, metabric)
    write_tbl_s3(tcga, metabric)
    log.info("Done.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    main(p.parse_args().force)
