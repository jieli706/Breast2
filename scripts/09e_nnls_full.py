#!/usr/bin/env python3
"""09e: regenerate the Step-8 pseudo-bulks for test cells and run NNLS storing FULL 8-dim π
+ implied true compartment fractions → titration_pancancer_nnls_full.parquet.
Needed for Fig7 within-band correlation (R-fix-1) and per-compartment deconv accuracy."""
from __future__ import annotations
import logging, sys, warnings
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import nnls
PROJ=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(PROJ/"src"))
from io_utils import s3_upload  # noqa
PROC=PROJ/"data"/"processed"; PROP=PROC/"proportions"; LOGS=PROJ/"out"/"logs"; SEED=7; np.random.seed(SEED)
COMP8=["malignant_epithelial","normal_epithelial","CAF","PVL","endothelial","T_NK","B_plasma","myeloid"]
RHOS=[1.0,0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1]
TME_VERSIONS={"immune":["T_NK","B_plasma","myeloid"],"stroma":["CAF","PVL","endothelial"],
              "mixed":["normal_epithelial","CAF","PVL","endothelial","T_NK","B_plasma","myeloid"]}
logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOGS/f"09e_nnls_{datetime.now():%Y%m%d_%H%M%S}.log"),logging.StreamHandler(sys.stdout)])
log=logging.getLogger("crDRP.step9e")

def main():
    warnings.filterwarnings("ignore")
    # reproduce Step-8 test-cell split
    prop=pd.read_csv(PROP/"cellline_pancancer_proportions_8state.csv").set_index("sample")
    resp=pd.read_parquet(PROC/"pancancer_response_long.parquet").dropna(subset=["auc"])
    dids=set((PROC/"crdrp_tensors_pancancer"/"drug_ids.txt").read_text().splitlines())
    zcells=set((PROC/"crdrp_tensors_pancancer"/"cell_ids.txt").read_text().splitlines())
    hi=set(prop.index[prop.malignant_epithelial>0.8]); resp=resp[resp.drug_dpc.isin(dids)]
    usable=sorted(hi & set(resp.ModelID) & zcells)
    rng=np.random.default_rng(SEED); perm=rng.permutation(len(usable)); n_test=int(0.2*len(usable))
    test_cells=sorted(np.array(usable)[perm[:n_test]])
    log.info(f"  test cells {len(test_cells)}")
    pe=pd.read_parquet(PROC/"pancancer_expression.parquet"); genes=list(pe.columns); gi={g:i for i,g in enumerate(genes)}
    sig=pd.read_parquet(PROC/"signature_matrix_wu.parquet"); sg=[g for g in genes if g in sig.index]
    sl=pd.DataFrame(np.expm1(sig.loc[sg,COMP8].to_numpy(np.float64)),index=sg,columns=COMP8)
    S=np.zeros((len(genes),8))
    for j,c in enumerate(COMP8):
        for g,v in zip(sg,sl[c].to_numpy()): S[gi[g],j]=v
    S=S/(S.sum(0,keepdims=True)+1e-9)*1e6
    def tnorm(v): s=v.sum(); return v/s*1e6 if s>0 else v
    TMEvec={}
    for nm,cs in TME_VERSIONS.items():
        v=np.zeros(len(genes)); sgm=sl[cs].mean(1)
        for g,val in sgm.items(): v[gi[g]]=val
        TMEvec[nm]=tnorm(v)
    # implied true compartment fractions of each TME background (in 8-comp space, TPM-weighted → fraction of total signal)
    tme_frac={}
    for nm,cs in TME_VERSIONS.items():
        f=np.zeros(8)
        for c in cs: f[COMP8.index(c)]=1.0/len(cs)
        tme_frac[nm]=f
    rows=[]
    for cell in test_cells:
        mal=tnorm(np.expm1(pe.loc[cell].to_numpy(np.float64)*np.log(2)))
        for nm,tv in TMEvec.items():
            for rho in RHOS:
                ps=rho*mal+(1-rho)*tv
                pihat,_=nnls(S,ps); pihat=pihat/(pihat.sum()+1e-9)
                true=np.zeros(8); true[0]=rho; true+=(1-rho)*tme_frac[nm]  # malignant=rho, TME split
                rec={"cell":cell,"tme":nm,"rho":rho}
                for j,c in enumerate(COMP8): rec[f"pi_{c}"]=pihat[j]; rec[f"true_{c}"]=true[j]
                rows.append(rec)
    df=pd.DataFrame(rows); df.to_parquet(PROC/"titration_pancancer_nnls_full.parquet",index=False)
    s3_upload(PROC/"titration_pancancer_nnls_full.parquet",s3_subpath="data/processed/titration_pancancer_nnls_full.parquet")
    log.info(f"  wrote {len(df)} rows; per-compartment est-vs-true Pearson:")
    for c in COMP8:
        from scipy.stats import pearsonr
        r=pearsonr(df[f"true_{c}"],df[f"pi_{c}"]).statistic
        log.info(f"    {c:22s} r={r:.3f}")
    log.info("Done.")

if __name__=="__main__": main()
