#!/usr/bin/env python3
"""Track A1 step 1: regenerate a SUBSET of the Step-8 pan-cancer pseudo-bulks (known true rho),
write the mixture matrix for BayesPrism, and run NNLS on the identical mixtures.
Construction is byte-identical to 09e_nnls_full.py (linear-TPM rho*mal + (1-rho)*TME)."""
from __future__ import annotations
import sys, logging
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import nnls
from scipy.stats import pearsonr
PROJ=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(PROJ/"src"))
from io_utils import s3_upload  # noqa
PROC=PROJ/"data"/"processed"; PROP=PROC/"proportions"; OUTD=PROC/"trackA"; OUTD.mkdir(exist_ok=True)
LOGS=PROJ/"out"/"logs"; SEED=7; np.random.seed(SEED)
COMP8=["malignant_epithelial","normal_epithelial","CAF","PVL","endothelial","T_NK","B_plasma","myeloid"]
RHOS=[1.0,0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1]
TME_VERSIONS={"immune":["T_NK","B_plasma","myeloid"],"stroma":["CAF","PVL","endothelial"],
              "mixed":["normal_epithelial","CAF","PVL","endothelial","T_NK","B_plasma","myeloid"]}
N_CELLS=10
logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOGS/f"trackA1_gen_{datetime.now():%Y%m%d_%H%M%S}.log"),logging.StreamHandler(sys.stdout)])
log=logging.getLogger("A1gen")

# --- reproduce Step-8 test cells (same as 09e) ---
prop=pd.read_csv(PROP/"cellline_pancancer_proportions_8state.csv").set_index("sample")
resp=pd.read_parquet(PROC/"pancancer_response_long.parquet").dropna(subset=["auc"])
dids=set((PROC/"crdrp_tensors_pancancer"/"drug_ids.txt").read_text().splitlines())
zcells=set((PROC/"crdrp_tensors_pancancer"/"cell_ids.txt").read_text().splitlines())
hi=set(prop.index[prop.malignant_epithelial>0.8]); resp=resp[resp.drug_dpc.isin(dids)]
usable=sorted(hi & set(resp.ModelID) & zcells)
rng=np.random.default_rng(SEED); perm=rng.permutation(len(usable)); n_test=int(0.2*len(usable))
test_cells=sorted(np.array(usable)[perm[:n_test]])
log.info(f"test cells total={len(test_cells)}")
# pick N_CELLS evenly spaced across the sorted test cells (deterministic, lineage-spread)
idx=np.linspace(0,len(test_cells)-1,N_CELLS).round().astype(int)
sel_cells=[test_cells[i] for i in sorted(set(idx))]
mdl=pd.read_csv(PROJ/"data"/"raw"/"depmap"/"Model.csv",low_memory=False).set_index("ModelID")["OncotreeLineage"]
log.info(f"selected {len(sel_cells)} cells: "+", ".join(f"{c}({mdl.get(c,'?')})" for c in sel_cells))

# --- signature + TME vectors (identical to 09e) ---
pe=pd.read_parquet(PROC/"pancancer_expression.parquet"); genes=list(pe.columns); gi={g:i for i,g in enumerate(genes)}
sig=pd.read_parquet(PROC/"signature_matrix_wu.parquet"); sg=[g for g in genes if g in sig.index]
sl=pd.DataFrame(np.expm1(sig.loc[sg,COMP8].to_numpy(np.float64)),index=sg,columns=COMP8)
S=np.zeros((len(genes),8))
for j,c in enumerate(COMP8):
    col=sl[c].to_numpy()
    for g,v in zip(sg,col): S[gi[g],j]=v
S=S/(S.sum(0,keepdims=True)+1e-9)*1e6
def tnorm(v): s=v.sum(); return v/s*1e6 if s>0 else v
TMEvec={}
for nm,cs in TME_VERSIONS.items():
    v=np.zeros(len(genes)); sgm=sl[cs].mean(1)
    for g,val in sgm.items(): v[gi[g]]=val
    TMEvec[nm]=tnorm(v)
tme_frac={nm:np.array([1.0/len(cs) if COMP8[k] in cs else 0.0 for k in range(8)]) for nm,cs in TME_VERSIONS.items()}

# --- build mixtures + NNLS ---
mix={}; meta=[]; n=0
for cell in sel_cells:
    mal=tnorm(np.expm1(pe.loc[cell].to_numpy(np.float64)*np.log(2)))
    for nm,tv in TMEvec.items():
        for rho in RHOS:
            ps=rho*mal+(1-rho)*tv
            pihat,_=nnls(S,ps); pihat=pihat/(pihat.sum()+1e-9)
            true=np.zeros(8); true[0]=rho; true+=(1-rho)*tme_frac[nm]
            sid=f"S{n:04d}"; mix[sid]=ps
            meta.append({"sample":sid,"cell":cell,"tme":nm,"rho":rho,
                         "true_mal":float(true[0]),"nnls_pi_mal":float(pihat[0]),
                         "lineage":str(mdl.get(cell,"?"))})
            n+=1
log.info(f"built {n} pseudo-bulk mixtures")
M=pd.DataFrame(mix,index=genes)  # genes x samples (linear TPM)
M.index.name="gene"
M.to_csv(OUTD/"a1_mixture.tsv.gz",sep="\t")
meta_df=pd.DataFrame(meta)
meta_df.to_parquet(OUTD/"a1_truth_nnls.parquet",index=False)
log.info(f"wrote a1_mixture.tsv.gz ({M.shape}) and a1_truth_nnls.parquet")

# --- NNLS ceiling on this subset (sanity vs paper) ---
def band(r):
    for lo,hi_ in [(0.1,0.3),(0.3,0.5),(0.5,0.7),(0.7,1.01)]:
        if lo<=r<hi_: return f"{lo:.1f}-{min(hi_,1.0):.1f}"
    return "na"
meta_df["band"]=meta_df.rho.map(band)
g=pearsonr(meta_df.true_mal,meta_df.nnls_pi_mal).statistic
log.info(f"[NNLS subset] global Pearson(true_rho, pi_mal) = {g:.3f}  (paper full-set 0.77)")
for b,gb in meta_df.groupby("band"):
    if gb.rho.nunique()>1:
        log.info(f"[NNLS subset] band {b}: r={pearsonr(gb.true_mal,gb.nnls_pi_mal).statistic:.3f} (n={len(gb)})")
log.info("A1 generation done.")
