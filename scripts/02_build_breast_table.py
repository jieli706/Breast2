#!/usr/bin/env python3
"""
02_build_breast_table.py
========================
Stage 2 of crDRP:
  A) Verify whether GDSC2Log2IC50Matrix.csv is log2 or ln of IC50 (uM).
  B) Build the breast main training set
       (response long, expression, sample/drug meta, gene_id_map).
  C) Build the PRISM held-out set for breast.
  D) Build the pan-cancer pretraining tables (response long + expression).
  E) Emit QC: fig_s1 (4-panel cohort overview) + tbl_s1 (cohort summary).

Idempotent: skips work whose output files already exist unless --force.
Logs to out/logs/02_build_breast_table_<TS>.log. Seed 7 throughout.
S3 mirroring goes through src/io_utils (figures/tables) and an explicit
s3_upload(..., s3_subpath="data/processed/<name>") for parquet products.
"""
from __future__ import annotations

import argparse
import logging
import os
import random
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT / "src"))
from io_utils import s3_upload, save_fig, save_table  # noqa: E402
from nature_style import NPG_PALETTE, setup_nature_style  # noqa: E402

SEED = 7
random.seed(SEED); np.random.seed(SEED)

RAW = PROJ_ROOT / "data" / "raw"
PROCESSED = PROJ_ROOT / "data" / "processed"
OUT_LOGS = PROJ_ROOT / "out" / "logs"

# ---- Final output paths (idempotency check uses these) -------------------
OUT_FILES = {
    "breast_response":    PROCESSED / "breast_response_long.parquet",
    "breast_expression":  PROCESSED / "breast_expression.parquet",
    "breast_sample_meta": PROCESSED / "breast_sample_meta.csv",
    "breast_drug_meta":   PROCESSED / "breast_drug_meta.csv",
    "gene_id_map":        PROCESSED / "gene_id_map.csv",
    "prism_response":     PROCESSED / "breast_prism_response_long.parquet",
    "pan_response":       PROCESSED / "pancancer_response_long.parquet",
    "pan_expression":     PROCESSED / "pancancer_expression.parquet",
    "fig_s1_pdf":         PROJ_ROOT / "out" / "figures" / "fig_s1_cohort_overview.pdf",
    "tbl_s1":             PROJ_ROOT / "out" / "tables"  / "tbl_s1_cohort_summary.csv",
}

# ============================================================
# Logging
# ============================================================
def setup_logger() -> Path:
    OUT_LOGS.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = OUT_LOGS / f"02_build_breast_table_{ts}.log"
    fmt = "%(asctime)s %(levelname)s %(message)s"
    logging.basicConfig(level=logging.INFO,
                        format=fmt,
                        handlers=[logging.FileHandler(log_path),
                                  logging.StreamHandler(sys.stdout)])
    for noisy in ("matplotlib", "fontTools", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # Also pipe `print()` (from io_utils) into the file
    class _Tee:
        def __init__(self, *streams): self.streams = streams
        def write(self, s):
            for st in self.streams: st.write(s)
        def flush(self):
            for st in self.streams: st.flush()
    sys.stdout = _Tee(sys.__stdout__, open(log_path, "a"))
    return log_path

log = logging.getLogger("crDRP.step2")


# ============================================================
# Helpers
# ============================================================
def _save_processed_parquet(df: pd.DataFrame, key: str, *, index: bool) -> Path:
    """Write a parquet to data/processed/ and mirror to S3."""
    p = OUT_FILES[key]
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=index)
    log.info(f"  wrote {p}  (shape {df.shape}, index={index})")
    s3_upload(p, s3_subpath=f"data/processed/{p.name}")
    return p


def _save_processed_csv(df: pd.DataFrame, key: str) -> Path:
    p = OUT_FILES[key]
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    log.info(f"  wrote {p}  (shape {df.shape})")
    s3_upload(p, s3_subpath=f"data/processed/{p.name}")
    return p


def parse_gene_col(c: str) -> tuple[str, Optional[str]]:
    """Parse 'TSPAN6 (7105)' -> ('TSPAN6', '7105'). Leading metadata cols return (c, None)."""
    m = re.match(r"^(\S+)\s*\((\d+)\)\s*$", c)
    if not m: return c, None
    return m.group(1), m.group(2)


# ============================================================
# A) Unit verification: is the matrix log2 or ln of IC50_uM ?
# ============================================================
def verify_ic50_units() -> dict:
    """Compare GDSC2Log2IC50Matrix.csv values against sanger-dose-response.csv
    log2.ic50 and ln(IC50_PUBLISHED) for shared (ModelID, drug_name) pairs.

    Returns a dict of test stats + the verdict string."""
    log.info("=" * 60)
    log.info("A) UNIT VERIFICATION — GDSC2Log2IC50 matrix scale")
    log.info("=" * 60)

    mat = pd.read_csv(RAW / "gdsc2" / "GDSC2Log2IC50Matrix.csv", index_col=0)
    mat_long = (mat.stack(future_stack=True)
                   .rename("mat_val").reset_index()
                   .rename(columns={"level_0": "ModelID", "level_1": "drug_dpc"}))
    mat_long = mat_long.dropna(subset=["mat_val"])

    rc = pd.read_csv(RAW / "gdsc2" / "GDSC2ResponseCurves.csv",
                     usecols=["CompoundID", "CompoundName"]).drop_duplicates()
    rc["drug_name_upper"] = rc["CompoundName"].str.upper().str.strip()
    dpc2name = dict(zip(rc["CompoundID"], rc["drug_name_upper"]))
    mat_long["drug_name_upper"] = mat_long["drug_dpc"].map(dpc2name)

    sdr = pd.read_csv(RAW / "gdsc2" / "sanger-dose-response.csv",
                      usecols=["DATASET", "ARXSPAN_ID", "DRUG_NAME",
                               "log2.ic50", "IC50_PUBLISHED"])
    sdr = sdr[sdr["DATASET"] == "GDSC2"].copy()
    sdr["drug_name_upper"] = sdr["DRUG_NAME"].str.upper().str.strip()
    sdr = sdr.rename(columns={"ARXSPAN_ID": "ModelID"})
    sdr_agg = (sdr.groupby(["ModelID", "drug_name_upper"], as_index=False)
                  .agg({"log2.ic50": "mean", "IC50_PUBLISHED": "mean"}))

    merged = mat_long.merge(sdr_agg, on=["ModelID", "drug_name_upper"], how="inner")
    merged = merged.dropna(subset=["mat_val", "log2.ic50", "IC50_PUBLISHED"])
    merged = merged[merged["IC50_PUBLISHED"] > 0]

    log.info(f"  shared (ModelID, drug) pairs with all three values: {len(merged):,}")

    # H1: matrix is ln(IC50_uM)  -> mat_val == ln(IC50_PUBLISHED)
    # H2: matrix is log2(IC50_uM) -> mat_val == log2(IC50_PUBLISHED)
    h1 = np.log(merged["IC50_PUBLISHED"].values)
    h2 = np.log2(merged["IC50_PUBLISHED"].values)
    v = merged["mat_val"].values
    sdr_log2 = merged["log2.ic50"].values

    def mae(a, b): return float(np.mean(np.abs(a - b)))
    def corr(a, b): return float(np.corrcoef(a, b)[0, 1])

    stats = {
        "n_pairs":                       int(len(merged)),
        "mae(mat vs ln_ic50_pub)":       mae(v, h1),
        "mae(mat vs log2_ic50_pub)":     mae(v, h2),
        "mae(mat vs sanger.log2.ic50)":  mae(v, sdr_log2),
        "corr(mat vs ln_ic50_pub)":      corr(v, h1),
        "corr(mat vs log2_ic50_pub)":    corr(v, h2),
        "corr(mat vs sanger.log2.ic50)": corr(v, sdr_log2),
        "ratio mat/ln_pub (median)":     float(np.median(v / h1)),
        "ratio mat/log2_pub (median)":   float(np.median(v / h2)),
    }
    for k, val in stats.items(): log.info(f"  {k:38s} = {val}")

    if stats["mae(mat vs ln_ic50_pub)"] < stats["mae(mat vs log2_ic50_pub)"]:
        verdict = "natural_log_uM"
        msg = ("matrix values ≈ ln(IC50_uM). Despite the filename 'Log2', "
               "the harmonized table follows Broad convention of natural log.")
    else:
        verdict = "log2_uM"
        msg = "matrix values ≈ log2(IC50_uM). Filename is literal."
    log.info(f"  VERDICT: {verdict} — {msg}")
    stats["verdict"] = verdict
    stats["verdict_note"] = msg
    return stats


# ============================================================
# Expression: filter to default entry per model, strip gene names
# ============================================================
def build_expression() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (expression_df with index=ModelID, gene_id_map_df).

    Drops duplicate symbols by keeping the one with higher mean expression."""
    log.info("=" * 60)
    log.info("Building expression matrix (pan-cancer base)")
    log.info("=" * 60)
    path = RAW / "depmap" / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    df = pd.read_csv(path, low_memory=False)
    log.info(f"  raw expression: {df.shape}")

    df = df[df["IsDefaultEntryForModel"] == "Yes"].copy()
    log.info(f"  after IsDefaultEntryForModel==Yes: {df.shape}")

    meta_cols = ["SequencingID", "ModelConditionID", "ModelID",
                 "IsDefaultEntryForMC", "IsDefaultEntryForModel"]
    extra_idx = [c for c in df.columns if c.startswith("Unnamed")]
    drop_cols = meta_cols + extra_idx
    gene_cols = [c for c in df.columns if c not in drop_cols]

    parsed = [parse_gene_col(c) for c in gene_cols]
    gene_map = pd.DataFrame(parsed, columns=["symbol", "entrez"])
    gene_map["original"] = gene_cols
    log.info(f"  total gene columns: {len(gene_cols)}")
    log.info(f"  columns with parseable Entrez: {(gene_map['entrez'].notna()).sum()}")

    # Build expression with new symbol headers
    expr = df.set_index("ModelID")[gene_cols].copy()
    expr.columns = gene_map["symbol"].values

    # Resolve duplicate symbols: keep column with highest mean
    dup_mask = expr.columns.duplicated(keep=False)
    if dup_mask.any():
        dup_syms = expr.columns[dup_mask].unique()
        log.info(f"  duplicate symbols ({len(dup_syms)}): keeping highest-mean column per symbol")
        means = expr.mean(axis=0)
        keep_idx = []
        for sym in expr.columns.unique():
            cols_for_sym = np.where(expr.columns == sym)[0]
            if len(cols_for_sym) == 1:
                keep_idx.append(cols_for_sym[0])
            else:
                best = cols_for_sym[np.argmax(means.values[cols_for_sym])]
                keep_idx.append(best)
                log.info(f"    dup {sym}: kept col idx {best} "
                         f"(means={means.values[cols_for_sym].round(3).tolist()})")
        keep_idx = sorted(keep_idx)
        expr = expr.iloc[:, keep_idx]
        # Re-derive the matching gene_id_map rows
        gene_map = gene_map.iloc[keep_idx].reset_index(drop=True)

    # Aggregate duplicate ModelID rows defensively (should be unique after IsDefault filter)
    if expr.index.duplicated().any():
        log.info(f"  found duplicate ModelIDs in index ({expr.index.duplicated().sum()}); averaging")
        expr = expr.groupby(level=0).mean()

    log.info(f"  final expression: {expr.shape}  (rows=ModelID, cols=gene symbols)")

    gene_id_map = gene_map[["symbol", "entrez"]].drop_duplicates("symbol").reset_index(drop=True)
    return expr, gene_id_map


# ============================================================
# Drug-name <-> BROAD_ID lookup (via sanger-dose-response)
# ============================================================
def build_drug_lookup() -> tuple[dict, dict]:
    """Return (dpc->drug_name, drug_name_upper->broad_id_13).

    broad_id is the 13-char prefix 'BRD-Kxxxxxxxx' for joinability to PRISM."""
    rc = pd.read_csv(RAW / "gdsc2" / "GDSC2ResponseCurves.csv",
                     usecols=["CompoundID", "CompoundName"]).drop_duplicates()
    dpc2name = dict(zip(rc["CompoundID"], rc["CompoundName"]))

    sdr = pd.read_csv(RAW / "gdsc2" / "sanger-dose-response.csv",
                      usecols=["DATASET", "DRUG_NAME", "BROAD_ID"])
    sdr = sdr[sdr["DATASET"] == "GDSC2"].dropna(subset=["DRUG_NAME"])
    sdr["drug_name_upper"] = sdr["DRUG_NAME"].str.upper().str.strip()
    sdr["broad13"] = sdr["BROAD_ID"].astype(str).str[:13].where(sdr["BROAD_ID"].notna(), None)
    name2broad = (sdr.dropna(subset=["broad13"])
                     .groupby("drug_name_upper")["broad13"].first().to_dict())
    return dpc2name, name2broad


# ============================================================
# B) GDSC2 long-format response (full universe; breast-filter applied downstream)
# ============================================================
def build_gdsc2_long(dpc2name: dict, name2broad: dict) -> pd.DataFrame:
    log.info("=" * 60)
    log.info("Building GDSC2 long-format response (pan-cancer)")
    log.info("=" * 60)
    ic50 = pd.read_csv(RAW / "gdsc2" / "GDSC2Log2IC50Matrix.csv", index_col=0)
    auc  = pd.read_csv(RAW / "gdsc2" / "GDSC2AUCMatrix.csv",      index_col=0)

    ic50_long = (ic50.stack(future_stack=True)
                     .rename("log2_ic50").reset_index()
                     .rename(columns={"level_0": "ModelID", "level_1": "drug_dpc"}))
    auc_long  = (auc.stack(future_stack=True)
                    .rename("auc").reset_index()
                    .rename(columns={"level_0": "ModelID", "level_1": "drug_dpc"}))
    long = auc_long.merge(ic50_long, on=["ModelID", "drug_dpc"], how="outer")
    long["drug_name"] = long["drug_dpc"].map(dpc2name)
    long["broad_id"] = long["drug_name"].str.upper().str.strip().map(name2broad)
    long["dataset"] = "GDSC2"
    long = long[["ModelID", "drug_dpc", "drug_name", "broad_id",
                 "auc", "log2_ic50", "dataset"]]
    log.info(f"  pancancer long rows (both AUC and IC50 may be NaN dropped later): {len(long):,}")
    log.info(f"  AUC non-null:    {long['auc'].notna().sum():,}")
    log.info(f"  log2_ic50 non-null: {long['log2_ic50'].notna().sum():,}")
    log.info(f"  broad_id mapped fraction: {long['broad_id'].notna().mean():.2%}")
    # AUC direction sanity: within a cell line, higher AUC should imply higher (less negative) log2_ic50.
    both = long.dropna(subset=["auc", "log2_ic50"])
    if len(both) > 1000:
        r = float(np.corrcoef(both["auc"], both["log2_ic50"])[0, 1])
        log.info(f"  AUC vs log2_ic50 Pearson (n={len(both):,}): {r:+.3f}  "
                 "(positive => higher AUC = more resistant; matches GDSC convention)")
    return long


# ============================================================
# B-3) Breast cohort assembly + drug filter
# ============================================================
def assemble_breast(model: pd.DataFrame,
                    expr: pd.DataFrame,
                    gdsc_long: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame,
                                                     pd.DataFrame, dict, pd.DataFrame]:
    log.info("=" * 60)
    log.info("Assembling breast main set")
    log.info("=" * 60)
    breast = model[model["OncotreeLineage"] == "Breast"].copy()
    breast["is_cancer"] = breast["OncotreePrimaryDisease"] != "Non-Cancerous"

    breast_ids_all   = set(breast["ModelID"])
    breast_ids_cancer = set(breast.loc[breast["is_cancer"], "ModelID"])
    expr_ids = set(expr.index)
    gdsc_ids = set(gdsc_long.loc[gdsc_long["auc"].notna(), "ModelID"])

    inter_expr  = breast_ids_cancer & expr_ids
    inter_gdsc  = breast_ids_cancer & gdsc_ids
    main_set    = breast_ids_cancer & expr_ids & gdsc_ids

    funnel = {
        "breast_all":                  len(breast_ids_all),
        "breast_cancer":               len(breast_ids_cancer),
        "breast_cancer_inter_expr":    len(inter_expr),
        "breast_cancer_inter_gdsc":    len(inter_gdsc),
        "breast_main_set":             len(main_set),
    }
    for k, v in funnel.items(): log.info(f"  {k:32s} = {v}")

    main_ids = sorted(main_set)
    sample_meta = (breast[breast["ModelID"].isin(main_ids)]
                   [["ModelID", "StrippedCellLineName", "OncotreeSubtype",
                     "is_cancer", "COSMICID", "SangerModelID"]]
                   .sort_values("ModelID").reset_index(drop=True))

    # Restrict response long to breast main set, drop fully-NaN rows
    resp = gdsc_long[gdsc_long["ModelID"].isin(main_ids)].copy()
    resp = resp.dropna(subset=["auc", "log2_ic50"], how="all")
    log.info(f"  breast response rows (≥1 of AUC/IC50 non-null): {len(resp):,}")

    # Drug-level counts on breast main set
    drug_counts = (resp.groupby("drug_dpc")
                       .agg(n_lines_auc=("auc", lambda s: s.notna().sum()),
                            n_lines_ic50=("log2_ic50", lambda s: s.notna().sum()))
                       .reset_index())
    name_map = resp[["drug_dpc", "drug_name", "broad_id"]].drop_duplicates("drug_dpc")
    drug_meta = drug_counts.merge(name_map, on="drug_dpc", how="left")
    drug_meta = drug_meta[["drug_dpc", "drug_name", "broad_id",
                           "n_lines_auc", "n_lines_ic50"]]

    # Threshold sweep
    thresholds = [10, 20, 30, 40]
    threshold_counts = {t: int((drug_meta["n_lines_auc"] >= t).sum())
                        for t in thresholds}
    log.info(f"  drugs retained by AUC n_lines threshold: {threshold_counts}")

    # Default keep: n_lines_auc >= 20
    keep_drugs = set(drug_meta.loc[drug_meta["n_lines_auc"] >= 20, "drug_dpc"])
    log.info(f"  default kept drugs (n_lines_auc >= 20): {len(keep_drugs)}")
    resp_filt = resp[resp["drug_dpc"].isin(keep_drugs)].copy()
    log.info(f"  breast response rows after drug filter: {len(resp_filt):,}")
    log.info(f"  unique cells × drugs after filter: "
             f"{resp_filt['ModelID'].nunique()} × {resp_filt['drug_dpc'].nunique()}")
    log.info(f"  AUC non-null pairs after filter: {resp_filt['auc'].notna().sum():,}")

    drug_meta_kept = drug_meta[drug_meta["drug_dpc"].isin(keep_drugs)].reset_index(drop=True)

    # Threshold summary df for plot/QC
    thresh_df = pd.DataFrame({"threshold": thresholds,
                              "drugs_retained": [threshold_counts[t] for t in thresholds]})

    funnel.update({
        f"drugs_n_lines_auc_ge_{t}": threshold_counts[t] for t in thresholds
    })
    funnel["breast_main_response_rows"] = int(len(resp_filt))
    funnel["breast_main_pairs_auc_nonnull"] = int(resp_filt["auc"].notna().sum())
    funnel["breast_main_pairs_ic50_nonnull"] = int(resp_filt["log2_ic50"].notna().sum())

    return resp_filt, sample_meta, drug_meta_kept, funnel, thresh_df


# ============================================================
# C) PRISM held-out for breast (depmap_id in main set's expression cohort)
# ============================================================
def build_prism_breast(breast_expr_ids: set) -> pd.DataFrame:
    log.info("=" * 60)
    log.info("Building PRISM held-out (breast)")
    log.info("=" * 60)
    p = RAW / "prism" / "secondary-screen-dose-response-curve-parameters.csv"
    df = pd.read_csv(p, usecols=["broad_id", "depmap_id", "auc", "ic50",
                                 "name", "moa", "target", "smiles"],
                     low_memory=False)
    df = df[df["depmap_id"].isin(breast_expr_ids)].copy()
    log.info(f"  PRISM breast rows: {len(df):,}  "
             f"(cells {df['depmap_id'].nunique()}, drugs {df['broad_id'].nunique()})")
    return df


# ============================================================
# E) Figure S1 and table S1
# ============================================================
def make_fig_s1(funnel: dict, breast_meta: pd.DataFrame,
                thresh_df: pd.DataFrame, breast_resp: pd.DataFrame):
    setup_nature_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))

    # (a) join funnel
    ax = axes[0, 0]
    funnel_keys = ["breast_all", "breast_cancer", "breast_cancer_inter_expr",
                   "breast_cancer_inter_gdsc", "breast_main_set"]
    funnel_labels = ["Breast", "Cancerous", "+ Expr", "+ GDSC2", "Main set"]
    vals = [funnel[k] for k in funnel_keys]
    bars = ax.bar(range(len(vals)), vals,
                  color=[NPG_PALETTE[i] for i in range(len(vals))])
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(funnel_labels, rotation=20, ha="right")
    ax.set_ylabel("Cell lines")
    ax.set_title("a  Cohort funnel", loc="left", fontweight="bold")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.5, str(v),
                ha="center", va="bottom", fontsize=7)

    # (b) OncotreeSubtype
    ax = axes[0, 1]
    counts = (breast_meta["OncotreeSubtype"].fillna("Unknown")
              .value_counts())
    if len(counts) > 8:
        head = counts.head(7)
        other = counts.iloc[7:].sum()
        counts = pd.concat([head, pd.Series({"Other": other})])
    ax.barh(range(len(counts))[::-1], counts.values,
            color=[NPG_PALETTE[i % len(NPG_PALETTE)] for i in range(len(counts))])
    ax.set_yticks(range(len(counts))[::-1])
    ax.set_yticklabels(counts.index, fontsize=6)
    ax.set_xlabel("Cell lines")
    ax.set_title("b  Oncotree subtype", loc="left", fontweight="bold")

    # (c) threshold sweep
    ax = axes[1, 0]
    ax.bar(thresh_df["threshold"].astype(str), thresh_df["drugs_retained"],
           color=NPG_PALETTE[3])
    ax.axvline(1, color=NPG_PALETTE[0], linestyle="--", linewidth=0.8,
               label="default (≥20)")
    ax.set_xlabel("Min cell lines tested per drug")
    ax.set_ylabel("Drugs retained")
    ax.set_title("c  Drug filter sweep", loc="left", fontweight="bold")
    for x, y in zip(range(len(thresh_df)), thresh_df["drugs_retained"]):
        ax.text(x, y + 1, str(y), ha="center", va="bottom", fontsize=7)
    ax.legend(loc="upper right")

    # (d) AUC histogram
    ax = axes[1, 1]
    aucs = breast_resp["auc"].dropna().values
    ax.hist(aucs, bins=40, color=NPG_PALETTE[2], edgecolor="white", linewidth=0.4)
    ax.set_xlabel("AUC (GDSC2; higher = more resistant)")
    ax.set_ylabel("Cell × drug pairs")
    ax.set_title("d  Breast AUC distribution", loc="left", fontweight="bold")
    ax.axvline(np.median(aucs), color=NPG_PALETTE[0], linestyle="--",
               linewidth=0.8, label=f"median = {np.median(aucs):.2f}")
    ax.legend(loc="upper left")

    fig.tight_layout()
    save_fig(fig, "fig_s1_cohort_overview", subdir="figures",
             formats=("pdf", "png"), close=True)


def write_tbl_s1(funnel: dict, unit_stats: dict, thresh_df: pd.DataFrame):
    rows = []
    for k, v in funnel.items():
        rows.append({"section": "cohort", "key": k, "value": v})
    for k, v in unit_stats.items():
        rows.append({"section": "ic50_unit_verification", "key": k, "value": v})
    for _, r in thresh_df.iterrows():
        rows.append({"section": "drug_threshold_sweep",
                     "key": f"drugs_at_threshold_{int(r.threshold)}",
                     "value": int(r.drugs_retained)})
    tbl = pd.DataFrame(rows)
    save_table(tbl, "tbl_s1_cohort_summary", subdir="tables",
               formats=("csv",), index=False)


# ============================================================
# Main
# ============================================================
def main(force: bool = False) -> None:
    log_path = setup_logger()
    log.info(f"crDRP Step 2 starting; log={log_path}; seed={SEED}; force={force}")

    PROCESSED.mkdir(parents=True, exist_ok=True)

    already_done = all(p.exists() for p in OUT_FILES.values())
    if already_done and not force:
        log.info("All target outputs already exist; skipping (use --force to rebuild).")
        for k, p in OUT_FILES.items():
            log.info(f"  ✓ {k}: {p}")
        return

    # ---- shared inputs --------------------------------------
    log.info("Loading shared inputs ...")
    model = pd.read_csv(RAW / "depmap" / "Model.csv", low_memory=False)

    # (A) unit verification
    unit_stats = verify_ic50_units()

    # Expression (pan-cancer base)
    expr, gene_map = build_expression()
    _save_processed_csv(gene_map, "gene_id_map")
    _save_processed_parquet(expr, "pan_expression", index=True)

    # Drug lookups + pan-cancer GDSC2 long
    dpc2name, name2broad = build_drug_lookup()
    gdsc_long = build_gdsc2_long(dpc2name, name2broad)
    _save_processed_parquet(gdsc_long, "pan_response", index=False)

    # (B) breast main set
    resp_filt, sample_meta, drug_meta, funnel, thresh_df = assemble_breast(
        model, expr, gdsc_long)

    breast_ids = sample_meta["ModelID"].tolist()
    breast_expr = expr.loc[expr.index.isin(breast_ids)].copy()
    log.info(f"  breast expression shape: {breast_expr.shape}")

    _save_processed_parquet(resp_filt, "breast_response", index=False)
    _save_processed_parquet(breast_expr, "breast_expression", index=True)
    _save_processed_csv(sample_meta, "breast_sample_meta")
    _save_processed_csv(drug_meta, "breast_drug_meta")

    # (C) PRISM held-out
    prism = build_prism_breast(set(breast_ids))
    _save_processed_parquet(prism, "prism_response", index=False)

    # (E) QC outputs
    make_fig_s1(funnel, sample_meta, thresh_df, resp_filt)
    write_tbl_s1(funnel, unit_stats, thresh_df)

    # ---- final summary --------------------------------------
    log.info("=" * 60)
    log.info("FINAL SHAPES")
    log.info("=" * 60)
    log.info(f"  breast main set:        {len(breast_ids)} cells × "
             f"{resp_filt['drug_dpc'].nunique()} drugs, "
             f"{resp_filt['auc'].notna().sum():,} AUC-non-null pairs, "
             f"{resp_filt['log2_ic50'].notna().sum():,} IC50-non-null pairs")
    log.info(f"  breast expression:      {breast_expr.shape}")
    log.info(f"  PRISM held-out (breast): {prism.shape} "
             f"({prism['depmap_id'].nunique()} cells × {prism['broad_id'].nunique()} drugs)")
    log.info(f"  pan-cancer response:    {len(gdsc_long):,} rows")
    log.info(f"  pan-cancer expression:  {expr.shape}")
    log.info(f"  log_path:               {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="Rebuild even if outputs exist.")
    args = parser.parse_args()
    warnings.filterwarnings("ignore",
                            message=".*Downcasting object dtype arrays on .fillna.*")
    main(force=args.force)
