#!/usr/bin/env python3
"""Recompute full 8-compartment NNLS pi on the EXISTING a1 mixtures, and pair with the
true pi and BayesPrism theta — so FigS5 can show per-compartment NNLS-vs-BayesPrism recovery.
Reuses the saved a1_mixture.tsv.gz (no regeneration); signature build identical to 09e/trackA1_gen."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import nnls
PROJ=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(PROJ/"src"))
PROC=PROJ/"data"/"processed"; A=PROC/"trackA"
COMP8=["malignant_epithelial","normal_epithelial","CAF","PVL","endothelial","T_NK","B_plasma","myeloid"]
TME_VERSIONS={"immune":["T_NK","B_plasma","myeloid"],"stroma":["CAF","PVL","endothelial"],
              "mixed":["normal_epithelial","CAF","PVL","endothelial","T_NK","B_plasma","myeloid"]}

truth=pd.read_parquet(A/"a1_truth_nnls.parquet")           # sample, cell, tme, rho, true_mal, nnls_pi_mal, lineage
mix=pd.read_csv(A/"a1_mixture.tsv.gz",sep="\t",index_col=0) # genes x samples (linear TPM)
genes=list(mix.index); gi={g:i for i,g in enumerate(genes)}

# signature S (identical recipe to trackA1_gen)
sig=pd.read_parquet(PROC/"signature_matrix_wu.parquet"); sg=[g for g in genes if g in sig.index]
sl=pd.DataFrame(np.expm1(sig.loc[sg,COMP8].to_numpy(np.float64)),index=sg,columns=COMP8)
S=np.zeros((len(genes),8))
for j,c in enumerate(COMP8):
    for g,v in zip(sg,sl[c].to_numpy()): S[gi[g],j]=v
S=S/(S.sum(0,keepdims=True)+1e-9)*1e6

# true 8-comp pi per sample (malignant=rho; TME split evenly among its compartments)
tme_frac={nm:np.array([1.0/len(cs) if COMP8[k] in cs else 0.0 for k in range(8)]) for nm,cs in TME_VERSIONS.items()}
rows=[]
for _,r in truth.iterrows():
    ps=mix[r["sample"]].to_numpy(np.float64)
    pihat,_=nnls(S,ps); pihat=pihat/(pihat.sum()+1e-9)
    true=np.zeros(8); true[0]=r["rho"]; true+=(1-r["rho"])*tme_frac[r["tme"]]
    rec={"sample":r["sample"],"tme":r["tme"],"rho":r["rho"]}
    for j,c in enumerate(COMP8):
        rec[f"true_{c}"]=float(true[j]); rec[f"nnls_{c}"]=float(pihat[j])
    rows.append(rec)
df=pd.DataFrame(rows)
df.to_parquet(A/"a1_nnls_full_pi.parquet",index=False)
print("wrote a1_nnls_full_pi.parquet", df.shape)
# quick per-compartment NNLS recovery print
from scipy.stats import pearsonr
for c in COMP8:
    tv=df[f"true_{c}"]; pv=df[f"nnls_{c}"]
    r=pearsonr(tv,pv).statistic if tv.std()>1e-9 and pv.std()>1e-9 else float("nan")
    print(f"  NNLS {c:22s} r={r:.3f}")
