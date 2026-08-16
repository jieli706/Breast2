#!/usr/bin/env python3
"""
Positive worked-example #1 (honest; results NOT pre-set): does the deconvolution resource's
compartment composition recover known immune biology of breast-cancer molecular subtypes?
Two read-outs, both cross-cohort:
  (A) Do immune/stromal compartment proportions differ by PAM50 subtype? (Kruskal-Wallis per
      compartment, BH-corrected; effect direction reported.)
  (B) Can compartments alone classify immune-hot vs immune-cold subtypes? (5-fold logistic-
      regression AUC, immune-hot = Basal/Her2, cold = LumA; both TCGA and METABRIC.)
Writes out/tables/tbl_12_*.csv. seed 7. No target leakage: classifier uses only compartment
proportions, subtype label is the target.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
from io_utils import s3_upload  # noqa
PROP = PROJ / "data" / "processed" / "proportions"
TBL = PROJ / "out" / "tables"
TBL.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore"); SEED = 7; np.random.seed(SEED)

IMMUNE = ["T_NK", "B_plasma", "myeloid"]
STROMA = ["CAF", "PVL", "endothelial"]

def load(coh):
    d = pd.read_parquet(PROP/f"{coh}_proportions.parquet").copy()
    comps = [c for c in ["malignant_epithelial","normal_epithelial","epithelial","CAF","PVL","endothelial","T_NK","B_plasma","myeloid"] if c in d.columns]
    d = d[d.pam50.notna() & (d.pam50 != "NC")].copy()
    return d, comps

# ---------- (A) compartment differs by PAM50? ----------
rowsA = []
for coh in ["tcga", "metabric"]:
    d, comps = load(coh)
    immune_comps = [c for c in IMMUNE + STROMA if c in comps]
    for c in immune_comps:
        groups = [g[c].dropna().values for _, g in d.groupby("pam50")]
        groups = [g for g in groups if len(g) >= 5]
        if len(groups) < 2: continue
        H, p = kruskal(*groups)
        # direction: mean in immune-hot (Basal/Her2) vs cold (LumA)
        hot = d[d.pam50.isin(["Basal", "Her2"])][c].mean()
        cold = d[d.pam50 == "LumA"][c].mean()
        rowsA.append({"cohort": coh, "compartment": c, "kruskal_H": H, "p": p,
                      "mean_hot_BasalHer2": hot, "mean_cold_LumA": cold, "hot_minus_cold": hot - cold})
A = pd.DataFrame(rowsA)
A["q"] = np.nan
for coh in A.cohort.unique():
    m = A.cohort == coh
    A.loc[m, "q"] = multipletests(A.loc[m, "p"], method="fdr_bh")[1]

# ---------- (B) classify immune-hot vs cold from compartments only ----------
rowsB = []
for coh in ["tcga", "metabric"]:
    d, comps = load(coh)
    feat = [c for c in IMMUNE + STROMA + (["malignant_epithelial"] if "malignant_epithelial" in comps else ["epithelial"]) if c in comps]
    sub = d[d.pam50.isin(["Basal", "Her2", "LumA"])].copy()
    sub["y"] = sub.pam50.isin(["Basal", "Her2"]).astype(int)  # hot=1, cold(LumA)=0
    X = sub[feat].values; y = sub.y.values
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        m = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y, oof)
    # single best immune compartment AUC for context
    best = max(feat, key=lambda c: roc_auc_score(y, sub[c].values) if sub[c].std() > 0 else 0.5)
    best_auc = roc_auc_score(y, sub[best].values)
    rowsB.append({"cohort": coh, "task": "immune-hot(Basal/Her2) vs cold(LumA)", "n": len(y),
                  "n_hot": int(y.sum()), "n_cold": int((1-y).sum()),
                  "compartment_AUC": auc, "best_single_compartment": best, "best_single_AUC": best_auc})
B = pd.DataFrame(rowsB)

A.to_csv(TBL/"tbl_12_compartment_by_subtype.csv", index=False)
B.to_csv(TBL/"tbl_12_immune_hotcold_classification.csv", index=False)
for f in ["tbl_12_compartment_by_subtype.csv", "tbl_12_immune_hotcold_classification.csv"]:
    s3_upload(TBL/f, s3_subpath=f"out/tables/{f}")

print("=== (A) compartment proportion differs by PAM50 subtype (Kruskal-Wallis, BH) ===")
print(A.round(4).to_string(index=False))
print("\n=== (B) classify immune-hot vs cold from compartments alone (5-fold AUC) ===")
print(B.round(3).to_string(index=False))
print("\nDONE")
