#!/usr/bin/env python3
"""
Positive-result deepening (honest; results NOT pre-set): does the TCGA B/plasma -> better OS
association hold up under (a) PAM50-subtype-stratified Cox, (b) KM by tertile with logrank,
(c) a METABRIC subtype-stratified re-test? All effect sizes reported as-is, BH-corrected.
Writes out/tables/tbl_11_*.csv. seed 7.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path
import numpy as np, pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from statsmodels.stats.multitest import multipletests

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
from io_utils import s3_upload  # noqa
PROC = PROJ / "data" / "processed"
PROP = PROC / "proportions"
TBL = PROJ / "out" / "tables"
TBL.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore"); np.random.seed(7)

def zscore(s): return (s - s.mean()) / (s.std() + 1e-9)

# ---------- TCGA ----------
t = pd.read_parquet(PROP/"tcga_proportions.parquet").copy()
t["stage"] = t["stage"].astype(str).str.extract(r"Stage\s*(IV|III|II|I)", expand=False)
t = t[t.os_time_days.notna() & t.os_event.notna() & (t.os_time_days > 0)].copy()

def cox_one(df, comp, covs):
    d = df[[comp, "os_time_days", "os_event"] + covs].dropna().copy()
    d = d.rename(columns={comp: "prop"}); d["prop"] = zscore(d["prop"])
    cat = [c for c in covs if d[c].dtype == object or str(d[c].dtype) == "category"]
    num = [c for c in covs if c not in cat]
    for c in num: d[c] = zscore(d[c])
    d = pd.get_dummies(d, columns=cat, drop_first=True, dtype=float)
    d = d.loc[:, (d.nunique() > 1) | d.columns.isin(["prop", "os_time_days", "os_event"])]
    m = CoxPHFitter(penalizer=0.1).fit(d, "os_time_days", "os_event", robust=True)
    s = m.summary.loc["prop"]
    return float(np.exp(s["coef"])), float(np.exp(s["coef lower 95%"])), float(np.exp(s["coef upper 95%"])), float(s["p"]), int(len(d))

# (a) PAM50-subtype-stratified B/plasma Cox (adjusted for stage+age within each subtype)
rows = []
for sub in sorted(t.pam50.dropna().unique()):
    d = t[t.pam50 == sub]
    if d.os_event.sum() < 8:  # need events
        rows.append({"analysis": "TCGA_Bplasma_by_PAM50", "stratum": sub, "n": len(d), "events": int(d.os_event.sum()), "HR": np.nan, "note": "too few events"}); continue
    try:
        hr, lo, hi, p, n = cox_one(d, "B_plasma", ["age", "stage"])
        rows.append({"analysis": "TCGA_Bplasma_by_PAM50", "stratum": sub, "n": n, "events": int(d.os_event.sum()), "HR": hr, "CI_low": lo, "CI_high": hi, "p": p})
    except Exception as e:
        rows.append({"analysis": "TCGA_Bplasma_by_PAM50", "stratum": sub, "n": len(d), "HR": np.nan, "note": f"fit failed: {type(e).__name__}"})

# (b) KM by B/plasma tertile (whole TCGA) + logrank
d = t[["B_plasma", "os_time_days", "os_event"]].dropna().copy()
d["tertile"] = pd.qcut(d.B_plasma, 3, labels=["low", "mid", "high"])
lr = multivariate_logrank_test(d.os_time_days, d.tertile, d.os_event)
km_rows = [{"analysis": "TCGA_Bplasma_KM_tertile", "logrank_p": float(lr.p_value), "n": len(d)}]
kmf = KaplanMeierFitter()
for g in ["low", "mid", "high"]:
    sub = d[d.tertile == g]; kmf.fit(sub.os_time_days, sub.os_event)
    # median survival + 5yr (1825d) survival prob
    surv5 = float(kmf.predict(1825))
    km_rows.append({"analysis": "TCGA_Bplasma_KM_tertile", "group": g, "n": len(sub), "events": int(sub.os_event.sum()), "surv_5yr": surv5})
# high-vs-low pairwise logrank
hl = logrank_test(d[d.tertile=="high"].os_time_days, d[d.tertile=="low"].os_time_days,
                  d[d.tertile=="high"].os_event, d[d.tertile=="low"].os_event)
km_rows.append({"analysis":"TCGA_Bplasma_KM_tertile","comparison":"high_vs_low","logrank_p":float(hl.p_value)})

# ---------- METABRIC subtype-stratified re-test ----------
m = pd.read_parquet(PROP/"metabric_proportions.parquet").copy()
m["event"] = m.OS_STATUS.astype(str).str.startswith("1").astype(int)
m = m[m.OS_MONTHS.notna() & (m.OS_MONTHS > 0)].copy()
def cox_m(df, comp, covs):
    d = df[[comp, "OS_MONTHS", "event"] + covs].dropna().copy()
    d = d.rename(columns={comp: "prop"}); d["prop"] = zscore(d["prop"])
    cat = [c for c in covs if d[c].dtype == object]
    num = [c for c in covs if c not in cat]
    for c in num: d[c] = zscore(d[c])
    d = pd.get_dummies(d, columns=cat, drop_first=True, dtype=float)
    d = d.loc[:, (d.nunique() > 1) | d.columns.isin(["prop", "OS_MONTHS", "event"])]
    mm = CoxPHFitter(penalizer=0.1).fit(d, "OS_MONTHS", "event", robust=True)
    s = mm.summary.loc["prop"]
    return float(np.exp(s["coef"])), float(np.exp(s["coef lower 95%"])), float(np.exp(s["coef upper 95%"])), float(s["p"]), int(len(d))
mrows = []
# whole cohort adjusted (context) + by ER status + by PAM50
for strat_name, groups in [("ALL", [("all", m)]),
                           ("by_ER", [(f"ER_{g}", m[m.ER_STATUS==g]) for g in m.ER_STATUS.dropna().unique()]),
                           ("by_PAM50", [(f"{g}", m[m.pam50==g]) for g in m.pam50.dropna().unique()])]:
    for gname, d in groups:
        if d.event.sum() < 10:
            mrows.append({"analysis":"METABRIC_Bplasma","strat":strat_name,"stratum":gname,"n":len(d),"events":int(d.event.sum()),"HR":np.nan,"note":"too few events"}); continue
        try:
            hr,lo,hi,p,n = cox_m(d,"B_plasma",["AGE_AT_DIAGNOSIS","GRADE"])
            mrows.append({"analysis":"METABRIC_Bplasma","strat":strat_name,"stratum":gname,"n":n,"events":int(d.event.sum()),"HR":hr,"CI_low":lo,"CI_high":hi,"p":p})
        except Exception as e:
            mrows.append({"analysis":"METABRIC_Bplasma","strat":strat_name,"stratum":gname,"n":len(d),"HR":np.nan,"note":f"fit failed {type(e).__name__}"})

# BH within each analysis family
def bh(df):
    df = df.copy(); df["q"] = np.nan
    msk = df.p.notna()
    if msk.sum() > 1: df.loc[msk, "q"] = multipletests(df.loc[msk, "p"], method="fdr_bh")[1]
    elif msk.sum() == 1: df.loc[msk, "q"] = df.loc[msk, "p"]
    return df

tcga_strat = bh(pd.DataFrame(rows))
mb = bh(pd.DataFrame(mrows))
km = pd.DataFrame(km_rows)

tcga_strat.to_csv(TBL/"tbl_11_tcga_bplasma_by_subtype.csv", index=False)
km.to_csv(TBL/"tbl_11_tcga_bplasma_KM.csv", index=False)
mb.to_csv(TBL/"tbl_11_metabric_bplasma_stratified.csv", index=False)
for f in ["tbl_11_tcga_bplasma_by_subtype.csv","tbl_11_tcga_bplasma_KM.csv","tbl_11_metabric_bplasma_stratified.csv"]:
    s3_upload(TBL/f, s3_subpath=f"out/tables/{f}")

print("=== TCGA B/plasma by PAM50 (adj age+stage) ===")
print(tcga_strat.to_string(index=False))
print("\n=== TCGA B/plasma KM tertile ===")
print(km.to_string(index=False))
print("\n=== METABRIC B/plasma stratified ===")
print(mb.to_string(index=False))
print("\nDONE")
