#!/usr/bin/env python3
"""Track A2: external replication of the baseline DRP benchmark on an INDEPENDENT cell-line
drug screen. CTRPv2 (the requested set) is firewalled on this HPC node (NCI FTP / figshare /
Orcestra / Zenodo all unreachable); the PRISM Repurposing Secondary screen (Corsello et al. 2020),
already held locally and assayed independently of GDSC2 on overlapping CCLE lines, is used as the
reachable independent replicate. Methodology is identical to the GDSC2 baseline (06_train_baseline):
GlobalXGB on [cell-PCA(top-2000 var genes) + 116-d drug-PCA], 3 CV regimes, seed 7.
Outputs out/trackA/a2_prism_results.json + per-drug arrays for the figure."""
from __future__ import annotations
import sys, json, logging, warnings
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GroupKFold
from scipy.stats import pearsonr
import xgboost as xgb
PROJ=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(PROJ/"src"))
from io_utils import s3_upload  # noqa
PROC=PROJ/"data"/"processed"; OUTD=PROC/"trackA"; OUTD.mkdir(exist_ok=True); LOGS=PROJ/"out"/"logs"
SEED=7; np.random.seed(SEED)
logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOGS/f"trackA2_{datetime.now():%Y%m%d_%H%M%S}.log"),logging.StreamHandler(sys.stdout)])
log=logging.getLogger("A2")

def pdm(df):
    rs=[pearsonr(g.y_true,g.y_pred).statistic for d,g in df.groupby("drug")
        if g.y_true.notna().sum()>=3 and g.y_true.std()>1e-9 and g.y_pred.std()>1e-9]
    return np.array(rs)
def pcm(df):
    rs=[pearsonr(g.y_true,g.y_pred).statistic for c,g in df.groupby("cell")
        if g.y_true.notna().sum()>=3 and g.y_true.std()>1e-9 and g.y_pred.std()>1e-9]
    return np.array(rs)

# ---- drug PCA (116-d) over the full embedding space, exactly as the paper ----
emb=pd.read_parquet(PROC/"drug_embeddings.parquet")
E=np.vstack(emb.embedding.apply(lambda v:np.asarray(v,dtype=np.float64)).values)
Es=StandardScaler().fit_transform(E)
DPCA=PCA(n_components=min(116,Es.shape[1]),random_state=SEED).fit_transform(Es)
demb_by_broad={}; demb_by_name={}
for i,row in emb.reset_index(drop=True).iterrows():
    if isinstance(row.broad_id,str): demb_by_broad[row.broad_id]=DPCA[i]
    if isinstance(row.drug_name,str): demb_by_name.setdefault(row.drug_name.upper(),DPCA[i])
log.info(f"drug PCA: {DPCA.shape}; broad_id keys={len(demb_by_broad)} name keys={len(demb_by_name)}")

EXPR=pd.read_parquet(PROC/"breast_expression.parquet")  # ModelID x genes, log2(TPM+1)

def run_dataset(resp, cell_col, name_col, label_col, label_tag):
    """Join drugs to the embedding by drug NAME (present in both GDSC2 and PRISM tables);
    cell_col/name_col/label_col adapt to each table's schema. Dedup to one AUC per (cell, drug)."""
    resp=resp.dropna(subset=["auc"]).copy()
    resp["_k"]=resp[name_col].astype(str).str.upper()
    resp=resp[resp._k.isin(demb_by_name)].copy()
    resp["_dvec"]=resp._k.map(demb_by_name)
    resp=resp[resp[cell_col].isin(EXPR.index)].copy()
    resp["cell"]=resp[cell_col].astype(str); resp["drug"]=resp[label_col].astype(str)
    # dedup replicate measurements: mean AUC per (cell, drug)
    dvec=resp.groupby("drug")["_dvec"].first()
    resp=resp.groupby(["cell","drug"],as_index=False).agg(auc=("auc","mean"))
    resp["_dvec"]=resp["drug"].map(dvec)
    log.info(f"  modellable pairs={len(resp)} cells={resp.cell.nunique()} drugs={resp.drug.nunique()}")
    D=np.vstack(resp["_dvec"].values)
    cells=resp.cell.values; drugs=resp.drug.values; y=resp.auc.values
    out={}
    for regime in ["pair","drug","cell"]:
        if regime=="pair":
            splitter=KFold(5,shuffle=True,random_state=SEED).split(resp); groups=None
        elif regime=="drug":
            splitter=GroupKFold(5).split(resp,groups=drugs)
        else:
            splitter=GroupKFold(5).split(resp,groups=cells)
        yp=np.full(len(resp),np.nan)
        for tr,te in splitter:
            tr_cells=sorted(set(cells[tr]))
            # cell PCA on train cells, top-2000 var genes
            Xtr_expr=EXPR.loc[tr_cells]
            v=Xtr_expr.var(0).sort_values(ascending=False); top=v.index[:2000]
            ncomp=min(40,len(tr_cells)-1)
            cp=PCA(n_components=ncomp,random_state=SEED)
            cpca_tr=cp.fit_transform(StandardScaler().fit_transform(Xtr_expr[top].values)) if False else None
            sc=StandardScaler().fit(Xtr_expr[top].values)
            cp.fit(sc.transform(Xtr_expr[top].values))
            cmap={c:cp.transform(sc.transform(EXPR.loc[[c],top].values))[0] for c in set(cells)}
            Ctr=np.vstack([cmap[c] for c in cells[tr]]); Cte=np.vstack([cmap[c] for c in cells[te]])
            Xtr=np.hstack([Ctr,D[tr]]); Xte=np.hstack([Cte,D[te]])
            m=xgb.XGBRegressor(n_estimators=600,max_depth=6,learning_rate=0.05,subsample=0.8,
                               colsample_bytree=0.8,reg_lambda=1.0,random_state=SEED,n_jobs=8)
            m.fit(Xtr,y[tr])
            yp[te]=m.predict(Xte)
        dfp=pd.DataFrame({"cell":cells,"drug":drugs,"y_true":y,"y_pred":yp}).dropna()
        pd_=pdm(dfp); pc_=pcm(dfp)
        # per-drug r keyed by drug name (for cross-dataset shared-drug comparison)
        perdrug_keyed={}
        for d,g in dfp.groupby("drug"):
            if g.y_true.notna().sum()>=3 and g.y_true.std()>1e-9 and g.y_pred.std()>1e-9:
                perdrug_keyed[str(d)]=float(pearsonr(g.y_true,g.y_pred).statistic)
        out[regime]={"perdrug_median":float(np.median(pd_)),"perdrug_n":int(len(pd_)),
                     "percell_median":float(np.median(pc_)),"percell_n":int(len(pc_)),
                     "overall_pearson":float(pearsonr(dfp.y_true,dfp.y_pred).statistic),
                     "overall_rmse":float(np.sqrt(((dfp.y_true-dfp.y_pred)**2).mean())),
                     "perdrug_values":[float(x) for x in pd_],
                     "percell_values":[float(x) for x in pc_],
                     "perdrug_keyed":perdrug_keyed}
        if regime=="pair":  # save raw OOF preds for the pred-vs-measured panel
            dfp.assign(dataset=label_tag).to_parquet(OUTD/f"a2_oof_{label_tag}.parquet",index=False)
        log.info(f"  [{regime}] per-drug median r={out[regime]['perdrug_median']:.3f} "
                 f"(n={out[regime]['perdrug_n']}); per-cell={out[regime]['percell_median']:.3f}; "
                 f"overall={out[regime]['overall_pearson']:.3f}")
    return out

warnings.filterwarnings("ignore")
results={"note":"CTRPv2 firewalled on HPC node; PRISM secondary screen used as reachable independent replicate."}

log.info("="*60); log.info("PRISM (independent screen) baseline benchmark")
pr=pd.read_parquet(PROC/"breast_prism_response_long.parquet")
results["PRISM"]=run_dataset(pr,cell_col="depmap_id",name_col="name",label_col="name",label_tag="PRISM")

log.info("="*60); log.info("GDSC2 control with IDENTICAL pipeline (drug_name join)")
g2=pd.read_parquet(PROC/"breast_response_long.parquet")
results["GDSC2_samecode"]=run_dataset(g2,cell_col="ModelID",name_col="drug_name",label_col="drug_name",label_tag="GDSC2")

# also pull the published GDSC2 numbers from existing OOF for reference
oof=pd.read_parquet(PROC/"baseline_oof_predictions.parquet")
gd={}
for rg in ["pair","drug","cell"]:
    s=oof[(oof.method=="GlobalXGB")&(oof.cv_regime==rg)].rename(columns={"drug_dpc":"drug","ModelID":"cell"})
    v=pdm(s); gd[rg]={"perdrug_median":float(np.median(v)),"perdrug_n":int(len(v)),
                      "perdrug_values":[float(x) for x in v]}
results["GDSC2_published_oof"]=gd
log.info("GDSC2 published-OOF per-drug medians: "+", ".join(f"{k}={gd[k]['perdrug_median']:.3f}" for k in gd))

(OUTD/"a2_prism_results.json").write_text(json.dumps(results,indent=2))
s3_upload(OUTD/"a2_prism_results.json",s3_subpath="data/processed/trackA/a2_prism_results.json")
log.info("A2 done -> a2_prism_results.json")
