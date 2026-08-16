#!/usr/bin/env python3
"""
09a_new_analyses.py — Step 9 part A1 (cross-cohort composition) + A2 (survival Cox).
A1 → data/processed/crosscohort_composition.csv  (cohort × 7-type mean±SE)
A2 → data/processed/survival_cox_results.csv      (cohort, compartment, HR, CI, p, q, note)
Resource-utility use-case (NOT discovery); strict stats: covariate-adjusted Cox + BH.
"""
from __future__ import annotations
import logging, sys, warnings
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
from lifelines import CoxPHFitter
from statsmodels.stats.multitest import multipletests

PROJ=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(PROJ/"src"))
from io_utils import s3_upload  # noqa
PROC=PROJ/"data"/"processed"; PROP=PROC/"proportions"; LOGS=PROJ/"out"/"logs"
SEED=7; np.random.seed(SEED)
COMP8=["malignant_epithelial","normal_epithelial","CAF","PVL","endothelial","T_NK","B_plasma","myeloid"]
COMP7=["epithelial","CAF","PVL","endothelial","T_NK","B_plasma","myeloid"]
logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOGS/f"09a_new_analyses_{datetime.now():%Y%m%d_%H%M%S}.log"),logging.StreamHandler(sys.stdout)])
log=logging.getLogger("crDRP.step9a")

def to7(df):
    d=df.copy()
    if "malignant_epithelial" in d and "epithelial" not in d:
        d["epithelial"]=d["malignant_epithelial"]+d["normal_epithelial"]
    return d

def A1():
    log.info("="*50); log.info("A1 cross-cohort composition")
    src={"breast_CL":pd.read_csv(PROP/"cellline_breast_proportions_8state.csv").set_index("sample"),
         "pancancer_CL":pd.read_csv(PROP/"cellline_pancancer_proportions_8state.csv").set_index("sample"),
         "TCGA":pd.read_parquet(PROP/"tcga_proportions.parquet").set_index("sample_id"),
         "METABRIC":pd.read_parquet(PROP/"metabric_proportions.parquet").set_index("sample_id")}
    rows=[]
    for coh,df in src.items():
        d=to7(df)
        for c in COMP7:
            if c in d.columns:
                v=d[c].dropna().values
                rows.append({"cohort":coh,"compartment":c,"mean":float(v.mean()),
                             "se":float(v.std(ddof=1)/np.sqrt(len(v))),"n":len(v)})
    out=pd.DataFrame(rows); out.to_csv(PROC/"crosscohort_composition.csv",index=False)
    s3_upload(PROC/"crosscohort_composition.csv",s3_subpath="data/processed/crosscohort_composition.csv")
    log.info(f"  wrote crosscohort_composition.csv ({len(out)} rows)")
    log.info("\n"+out.pivot(index="compartment",columns="cohort",values="mean").round(3).to_string())
    return out

def _cox_one(df,prop_col,dur,evt,covs):
    d=df[[prop_col,dur,evt]+covs].dropna().copy()
    d=d.rename(columns={prop_col:"prop"})
    d["prop"]=(d["prop"]-d["prop"].mean())/(d["prop"].std()+1e-9)  # z-score → HR per SD
    # one-hot categoricals
    cat=[c for c in covs if d[c].dtype==object or str(d[c].dtype)=="category"]
    num=[c for c in covs if c not in cat]
    for c in num: d[c]=(d[c]-d[c].mean())/(d[c].std()+1e-9)
    d=pd.get_dummies(d,columns=cat,drop_first=True,dtype=float)
    # drop zero-variance dummies
    d=d.loc[:,(d.nunique()>1)|d.columns.isin(["prop",dur,evt])]
    cph=CoxPHFitter(penalizer=0.1)
    cph.fit(d,duration_col=dur,event_col=evt,robust=True)
    s=cph.summary.loc["prop"]
    return float(np.exp(s["coef"])),float(np.exp(s["coef lower 95%"])),float(np.exp(s["coef upper 95%"])),float(s["p"]),int(d.shape[0])

def A2():
    log.info("="*50); log.info("A2 compartment → survival Cox (resource use-case)")
    res=[]
    # TCGA
    t=pd.read_parquet(PROP/"tcga_proportions.parquet").copy()
    t["stage"]=t["stage"].astype(str).str.extract(r"Stage\s*(IV|III|II|I)",expand=False)
    t=t[t["os_time_days"].notna()&t["os_event"].notna()]
    log.info(f"  TCGA: {len(t)} with OS; stage non-null {t['stage'].notna().sum()}")
    for c in COMP8:
        try:
            hr,lo,hi,p,n=_cox_one(t,c,"os_time_days","os_event",["pam50","stage","age"])
            res.append({"cohort":"TCGA","compartment":c,"HR":hr,"CI_low":lo,"CI_high":hi,"p":p,"n":n})
        except Exception as e: log.warning(f"   TCGA {c}: {type(e).__name__} {e}")
    # METABRIC (7-type)
    m=pd.read_parquet(PROP/"metabric_proportions.parquet").copy()
    m["event"]=m["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    m=m[m["OS_MONTHS"].notna()&(m["OS_MONTHS"]>0)]
    log.info(f"  METABRIC: {len(m)} with OS")
    for c in COMP7:
        if c not in m.columns: continue
        try:
            hr,lo,hi,p,n=_cox_one(m,c,"OS_MONTHS","event",["pam50","AGE_AT_DIAGNOSIS","GRADE"])
            res.append({"cohort":"METABRIC","compartment":c,"HR":hr,"CI_low":lo,"CI_high":hi,"p":p,"n":n})
        except Exception as e: log.warning(f"   METABRIC {c}: {type(e).__name__} {e}")
    df=pd.DataFrame(res)
    # BH within cohort
    df["q"]=np.nan
    for coh in df.cohort.unique():
        idx=df.cohort==coh
        df.loc[idx,"q"]=multipletests(df.loc[idx,"p"],method="fdr_bh")[1]
    biased={"T_NK","B_plasma","myeloid"}
    df["note"]=df["compartment"].map(lambda c:"abundance systematically under-estimated (interpret rank not absolute)" if c in biased else "")
    df=df.sort_values(["cohort","q"])
    df.to_csv(PROC/"survival_cox_results.csv",index=False)
    s3_upload(PROC/"survival_cox_results.csv",s3_subpath="data/processed/survival_cox_results.csv")
    log.info("\n"+df[["cohort","compartment","HR","CI_low","CI_high","p","q"]].round(4).to_string(index=False))
    sig=df[df.q<0.05]
    log.info(f"  BH q<0.05: {len(sig)} compartment-cohort assoc")
    for _,r in sig.iterrows(): log.info(f"    {r.cohort} {r.compartment}: HR={r.HR:.2f} ({r.CI_low:.2f}-{r.CI_high:.2f}) q={r.q:.3g}")
    return df

if __name__=="__main__":
    warnings.filterwarnings("ignore")
    A1(); A2(); log.info("Done.")
