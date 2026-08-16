#!/usr/bin/env python3
"""
08_pancancer_purity.py
======================
Step 8: harden the Step-7c purity finding from breast → pan-cancer.
Thesis: tumor purity confounds DRP, and deconvolution can't rescue it because
its accuracy ceiling is too low on admixtures.

Exp1  pan-cancer purity titration: 3 model classes (ElasticNet / GlobalXGB /
      crDRP-bulk NN) trained on hi-purity pan-cancer cells, probed with
      pseudo-bulks at ρ∈{1..0.1} × 3 TME backgrounds. per-drug Pearson vs ρ +
      drift, stratified by lineage. (+ crDRP-full for Exp3 admixture comparison.)
Exp2  deconvolution ceiling: NNLS-on-signature (full) + BayesPrism (subset, R)
      estimate malignant fraction on pseudo-bulks → corr vs true ρ, stratified;
      deconv error vs DRP drift.
Exp3  deconvolution-aware (crDRP-full) vs bulk on admixtures (folded into Exp1).

Idempotent: heavy pseudo-bulk predictions checkpointed to
  data/processed/titration_pancancer_predictions.parquet
Outputs: fig4_pancancer_purity_titration, fig3_deconv_ceiling, tbl_6, tbl_7.
"""
from __future__ import annotations
import importlib.util, json, logging, sys, warnings
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from scipy.stats import pearsonr, spearmanr
from scipy.optimize import nnls
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
import xgboost as xgb

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ/"src")); sys.path.insert(0, str(PROJ/"scripts"))
from io_utils import s3_upload, save_fig, save_table  # noqa
from nature_style import NPG_PALETTE, setup_nature_style  # noqa
_m=importlib.util.spec_from_file_location("crdrp",PROJ/"scripts"/"07_crdrp_model.py"); crdrp=importlib.util.module_from_spec(_m); _m.loader.exec_module(crdrp)
_b=importlib.util.spec_from_file_location("step7b",PROJ/"scripts"/"07b_finetune_breast.py"); s7b=importlib.util.module_from_spec(_b); _b.loader.exec_module(s7b)
_c=importlib.util.spec_from_file_location("step7c",PROJ/"scripts"/"07c_purity_titration.py"); s7c=importlib.util.module_from_spec(_c); _c.loader.exec_module(s7c)

SEED=7; torch.manual_seed(SEED); np.random.seed(SEED)
DEV="cuda" if torch.cuda.is_available() else "cpu"
PROC=PROJ/"data"/"processed"; TP=PROC/"crdrp_tensors_pancancer"; TB=PROC/"crdrp_tensors"; LOGS=PROJ/"out"/"logs"
COMP=["malignant_epithelial","normal_epithelial","CAF","PVL","endothelial","T_NK","B_plasma","myeloid"]
RHOS=[1.0,0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1]
TME_VERSIONS={"immune":["T_NK","B_plasma","myeloid"],"stroma":["CAF","PVL","endothelial"],
              "mixed":["normal_epithelial","CAF","PVL","endothelial","T_NK","B_plasma","myeloid"]}
PREDS_CKPT=PROC/"titration_pancancer_predictions.parquet"
NNLS_CKPT=PROC/"titration_pancancer_nnls.parquet"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(LOGS/f"08_pancancer_purity_{datetime.now():%Y%m%d_%H%M%S}.log"),
                              logging.StreamHandler(sys.stdout)])
log=logging.getLogger("crDRP.step8")


def main(force=False):
    log.info(f"Step 8 pan-cancer purity; seed={SEED}; device={DEV}; force={force}")
    proj=s7c.ZProjector()

    # ---- select hi-purity cells with response + Z̃ ----
    prop=pd.read_csv(PROC/"proportions"/"cellline_pancancer_proportions_8state.csv").set_index("sample")
    resp=pd.read_parquet(PROC/"pancancer_response_long.parquet").dropna(subset=["auc"])
    drug_ids=(TP/"drug_ids.txt").read_text().splitlines(); dset=set(drug_ids); dmap={d:i for i,d in enumerate(drug_ids)}
    drug_feat=np.load(TP/"drug_feat.npy")
    zcells=(TP/"cell_ids.txt").read_text().splitlines(); zidx={c:i for i,c in enumerate(zcells)}
    hi=set(prop.index[prop.malignant_epithelial>0.8])
    resp=resp[resp.drug_dpc.isin(dset)]
    usable=sorted(hi & set(resp.ModelID) & set(zcells))
    log.info(f"  usable hi-purity cells: {len(usable)}")
    rng=np.random.default_rng(SEED); perm=rng.permutation(len(usable))
    n_test=int(0.2*len(usable)); test_cells=set(np.array(usable)[perm[:n_test]]); train_cells=set(np.array(usable)[perm[n_test:]])
    log.info(f"  train cells {len(train_cells)}; test cells {len(test_cells)}")

    # ---- expression + gene spaces ----
    pe=pd.read_parquet(PROC/"pancancer_expression.parquet")
    genes_all=list(pe.columns)
    # bulk PCA fit on train cells (var2000 → PCA50 → standardize)
    vargenes=pe.loc[sorted(train_cells)].var(0).sort_values(ascending=False).head(2000).index.tolist()
    scb=StandardScaler().fit(pe.loc[sorted(train_cells),vargenes].to_numpy(np.float64))
    pcab=PCA(40,random_state=SEED).fit(scb.transform(pe.loc[sorted(train_cells),vargenes].to_numpy(np.float64)))
    postb=StandardScaler().fit(pcab.transform(scb.transform(pe.loc[sorted(train_cells),vargenes].to_numpy(np.float64))))
    def bulkfeat(log2tpm_2d):  # (n, len(vargenes))
        return postb.transform(pcab.transform(scb.transform(log2tpm_2d))).astype(np.float32)
    log.info(f"  bulk PCA(40) evr {pcab.explained_variance_ratio_.sum():.3f}")

    # ---- training pairs (real ρ=1) ----
    tr=resp[resp.ModelID.isin(train_cells)].copy()
    Xb_tr=bulkfeat(pe.loc[tr.ModelID,vargenes].to_numpy(np.float64))
    Xd_tr=drug_feat[[dmap[d] for d in tr.drug_dpc]]
    y_tr=tr.auc.to_numpy(np.float32)
    log.info(f"  train pairs {len(tr)}")

    # ---- train bulk-class models ----
    log.info("  training ElasticNet ...")
    en=ElasticNet(alpha=0.05,l1_ratio=0.5,max_iter=5000,random_state=SEED).fit(np.hstack([Xb_tr,Xd_tr]),y_tr)
    log.info("  training GlobalXGB ...")
    dtr=xgb.DMatrix(np.hstack([Xb_tr,Xd_tr]),label=y_tr)
    gbt=xgb.train(dict(max_depth=4,eta=0.05,subsample=0.8,colsample_bytree=0.8,objective="reg:squarederror",seed=SEED,nthread=8),
                  dtr,num_boost_round=400)
    log.info("  training crDRP-bulk NN ...")
    pi_p=np.load(TP/"cell_pi.npy"); Z_p=np.load(TP/"cell_Z.npy")
    bulk_real=bulkfeat(pe.loc[zcells,vargenes].to_numpy(np.float64))  # all pancancer cells bulk feat (50d)
    tci=np.array([zidx[c] for c in tr.ModelID]); tdi=np.array([dmap[d] for d in tr.drug_dpc])
    st_bulk=s7b._train("bulk",{},pi_p,Z_p,drug_feat,bulk_real,tci,tdi,y_tr,n_epoch=80,lr=1e-3,
                       inner_val_frac=0.1,by_cells=True,init=None,freeze=False)
    log.info("  training crDRP-full NN ...")
    st_full=s7b._train("crdrp",{},pi_p,Z_p,drug_feat,None,tci,tdi,y_tr,n_epoch=80,lr=1e-3,
                       inner_val_frac=0.1,by_cells=True,init=None,freeze=False)

    # ---- TME backgrounds (linear TPM, on genes_all) ----
    sig=pd.read_parquet(PROC/"signature_matrix_wu.parquet")
    sgenes=[g for g in genes_all if g in sig.index]
    sig_lin=pd.DataFrame(np.expm1(sig.loc[sgenes,COMP].to_numpy(np.float64)),index=sgenes,columns=COMP)
    def tpm_norm(v):
        s=v.sum(); return v/s*1e6 if s>0 else v
    TME={}
    for name,comps in TME_VERSIONS.items():
        v=np.zeros(len(genes_all))
        sg=sig_lin[comps].mean(1)
        gi={g:i for i,g in enumerate(genes_all)}
        for g,val in sg.items(): v[gi[g]]=val
        TME[name]=tpm_norm(v)
    # malignant TPM per test cell
    gi={g:i for i,g in enumerate(genes_all)}
    malTPM={c: tpm_norm(np.expm1(pe.loc[c].to_numpy(np.float64)*np.log(2))) for c in test_cells}
    # signature for NNLS (genes_all space, 8 comp, TPM)
    S=np.zeros((len(genes_all),8))
    for j,comp in enumerate(COMP):
        for g,val in zip(sgenes, sig_lin[comp].to_numpy()): S[gi[g],j]=val
    S=S/ (S.sum(0,keepdims=True)+1e-9)*1e6
    var_idx=[gi[g] for g in vargenes]; zb_idx=[gi[g] for g in proj.genes if g in gi]
    zb_pos=[proj.gidx[g] for g in proj.genes if g in gi]
    TME_idx=list(range(1,8))

    # ---- ground truth + lineage ----
    gt=resp[resp.ModelID.isin(test_cells)].set_index(["ModelID","drug_dpc"])["auc"]
    drugs=sorted(resp[resp.ModelID.isin(test_cells)].drug_dpc.unique())
    di_all=np.array([dmap[d] for d in drugs])
    mdl=pd.read_csv(PROC.parent/"raw"/"depmap"/"Model.csv",low_memory=False).set_index("ModelID")["OncotreeLineage"]

    # ===== titration (checkpointed) =====
    if PREDS_CKPT.exists() and not force:
        log.info(f"  [skip] loading cached predictions {PREDS_CKPT}")
        allpred=pd.read_parquet(PREDS_CKPT); nnls_df=pd.read_parquet(NNLS_CKPT)
    else:
        rows=[]; nrows=[]
        ZTME=np.zeros((8,64),np.float32)  # signature-projected TME Z (constant)
        for j,comp in enumerate(COMP):
            full=np.zeros(len(proj.genes));
            for g in proj.genes:
                if g in gi: full[proj.gidx[g]]=np.log1p(S[gi[g],j])
            ZTME[j]=proj.project(full[None,:],comp)[0]
        tlist=sorted(test_cells)
        for ti,cell in enumerate(tlist):
            mal=malTPM[cell]
            for tme_name,tme_v in TME.items():
                for rho in RHOS:
                    ps=rho*mal+(1-rho)*tme_v                      # (genes_all,) TPM
                    # NNLS deconv
                    pihat,_=nnls(S,ps); pihat=pihat/(pihat.sum()+1e-9)
                    nrows.append({"cell":cell,"tme":tme_name,"rho":rho,"pi_mal":pihat[0],
                                  "lineage":mdl.get(cell,"NA")})
                    # bulk feature
                    ps_log2=np.log2(ps[var_idx]+1)[None,:]
                    bf=bulkfeat(ps_log2)[0]
                    Xq=np.hstack([np.repeat(bf[None,:],len(drugs),0),drug_feat[di_all]])
                    p_en=en.predict(Xq); p_gbt=gbt.predict(xgb.DMatrix(Xq))
                    mb=crdrp.BulkDRP(bulk_dim=40,drug_dim=116); mb.load_state_dict(st_bulk); mb.eval()
                    with torch.no_grad():
                        pb=mb(torch.tensor(np.repeat(bf[None,:],len(drugs),0)),torch.tensor(drug_feat[di_all])).numpy()
                    # crDRP-full: pi=NNLS, malignant Z=unmix, TME Z=signature
                    mal_est=np.clip((ps - S[:,TME_idx]@pihat[TME_idx])/max(pihat[0],1e-3),0,None)
                    full=np.zeros(len(proj.genes))
                    for k,g in enumerate(proj.genes):
                        if g in gi: full[proj.gidx[g]]=np.log1p(mal_est[gi[g]])
                    Zin=ZTME.copy(); Zin[0]=proj.project(full[None,:],"malignant_epithelial")[0]
                    mf=crdrp.CrDRP(z_dim=64,drug_dim=116); mf.load_state_dict(st_full); mf.eval()
                    with torch.no_grad():
                        pir=torch.tensor(np.repeat(pihat[None,:].astype(np.float32),len(drugs),0))
                        Zr=torch.tensor(np.repeat(Zin[None,:,:].astype(np.float32),len(drugs),0))
                        pf=mf(pir,Zr,torch.tensor(drug_feat[di_all]))[0].numpy()
                    for k,d in enumerate(drugs):
                        if (cell,d) in gt.index:
                            rows.append({"cell":cell,"drug":d,"tme":tme_name,"rho":rho,"lineage":mdl.get(cell,"NA"),
                                         "gt":gt.loc[(cell,d)],"ElasticNet":p_en[k],"GlobalXGB":p_gbt[k],
                                         "crDRP_bulk":pb[k],"crDRP_full":pf[k]})
            if (ti+1)%20==0: log.info(f"    titrated {ti+1}/{len(tlist)} test cells")
        allpred=pd.DataFrame(rows); nnls_df=pd.DataFrame(nrows)
        allpred.to_parquet(PREDS_CKPT,index=False); nnls_df.to_parquet(NNLS_CKPT,index=False)
        log.info(f"  saved predictions {len(allpred)} rows, nnls {len(nnls_df)} rows")
        s3_upload(PREDS_CKPT,s3_subpath=f"data/processed/{PREDS_CKPT.name}")

    analyze(allpred, nnls_df)


def _perdrug(df,col,gtcol="gt"):
    rs=[]
    for d,g in df.groupby("drug"):
        if g[gtcol].notna().sum()>=3 and g[gtcol].std()>1e-9 and g[col].std()>1e-9:
            rs.append(pearsonr(g[gtcol],g[col]).statistic)
    return np.median(rs) if rs else np.nan

MODELS=["ElasticNet","GlobalXGB","crDRP_bulk","crDRP_full"]

def analyze(allpred, nnls_df):
    log.info("="*60); log.info("ANALYSIS")
    # ---- Exp1: per-drug Pearson vs rho + drift (mixed TME primary) ----
    rows=[]
    for tme in TME_VERSIONS:
        sub_t=allpred[allpred.tme==tme]
        base={m:sub_t[sub_t.rho==1.0].set_index(["cell","drug"])[m] for m in MODELS}
        for rho in RHOS:
            s=sub_t[sub_t.rho==rho]; rec={"tme":tme,"rho":rho}
            key=s.set_index(["cell","drug"])
            for m in MODELS:
                rec[f"perdrug_{m}"]=_perdrug(s,m)
                rec[f"drift_{m}"]=float(np.mean(np.abs(key[m]-base[m].reindex(key.index))))
            rows.append(rec)
    rdf=pd.DataFrame(rows); save_table(rdf,"tbl_6_purity_titration_pancancer",subdir="tables",formats=("csv",),index=False)

    # ---- Exp2: deconv ceiling ----
    crux=pearsonr(nnls_df.rho,nnls_df.pi_mal).statistic
    crux_s=spearmanr(nnls_df.rho,nnls_df.pi_mal).statistic
    lowp=nnls_df[nnls_df.rho<0.4]
    crux_low=pearsonr(lowp.rho,lowp.pi_mal).statistic if len(lowp)>5 else np.nan
    cdrows=[{"scope":"all","pearson":crux,"spearman":crux_s,"n":len(nnls_df)},
            {"scope":"rho<0.4","pearson":crux_low,"spearman":np.nan,"n":len(lowp)}]
    for tme in TME_VERSIONS:
        s=nnls_df[nnls_df.tme==tme]; cdrows.append({"scope":f"tme={tme}","pearson":pearsonr(s.rho,s.pi_mal).statistic,
                                                    "spearman":spearmanr(s.rho,s.pi_mal).statistic,"n":len(s)})
    cdf=pd.DataFrame(cdrows); save_table(cdf,"tbl_7_deconv_ceiling",subdir="tables",formats=("csv",),index=False)
    log.info(f"  CEILING corr(pi_mal,rho): all Pearson {crux:.3f} Spearman {crux_s:.3f}; rho<0.4 Pearson {crux_low:.3f}")

    # ---- deconv error vs DRP drift (per cell×tme×rho: |pi_mal-rho| vs crDRP_full drift) ----
    nn=nnls_df.copy(); nn["deconv_err"]=np.abs(nn.pi_mal-nn.rho)
    # drift per (cell,tme,rho) for crDRP_full
    dd=[]
    for tme in TME_VERSIONS:
        sub_t=allpred[allpred.tme==tme]; base=sub_t[sub_t.rho==1.0].set_index(["cell","drug"])["crDRP_full"]
        for (cell,rho),g in sub_t.groupby(["cell","rho"]):
            k=g.set_index(["cell","drug"])["crDRP_full"]
            dd.append({"cell":cell,"tme":tme,"rho":rho,"drift_full":float(np.mean(np.abs(k-base.reindex(k.index))))})
    ddf=pd.DataFrame(dd).merge(nn,on=["cell","tme","rho"])
    err_drift_r=pearsonr(ddf.deconv_err,ddf.drift_full).statistic if len(ddf)>5 else np.nan
    log.info(f"  deconv_err vs crDRP_full drift: Pearson {err_drift_r:.3f}")

    # ---- report key numbers ----
    log.info("  per-drug Pearson vs rho (mixed TME):")
    mt=rdf[rdf.tme=="mixed"]
    for rho in (1.0,0.5,0.3):
        r=mt[mt.rho==rho].iloc[0]
        log.info(f"    ρ={rho}: EN {r.perdrug_ElasticNet:.3f} | XGB {r.perdrug_GlobalXGB:.3f} | "
                 f"crDRP-bulk {r.perdrug_crDRP_bulk:.3f} | crDRP-full {r.perdrug_crDRP_full:.3f}")
    draw_fig4(rdf,allpred); draw_fig3(nnls_df,ddf,err_drift_r,crux)
    log.info("Done.")


def draw_fig4(rdf,allpred):
    setup_nature_style()
    fig,ax=plt.subplots(2,2,figsize=(9.5,7.5))
    mt=rdf[rdf.tme=="mixed"]; mc={m:NPG_PALETTE[i] for i,m in enumerate(MODELS)}
    lab={"ElasticNet":"ElasticNet","GlobalXGB":"GlobalXGB","crDRP_bulk":"crDRP-bulk","crDRP_full":"crDRP-full"}
    a=ax[0,0]
    for m in MODELS: a.plot(mt.rho,mt[f"perdrug_{m}"],"-o",ms=3,color=mc[m],label=lab[m])
    a.invert_xaxis(); a.set_xlabel("tumor purity ρ"); a.set_ylabel("per-drug Pearson vs measured AUC")
    a.legend(fontsize=6); a.set_title("a  Accuracy vs purity (mixed TME)",loc="left",fontweight="bold",fontsize=9)
    a=ax[0,1]
    for m in MODELS: a.plot(mt.rho,mt[f"drift_{m}"],"-o",ms=3,color=mc[m],label=lab[m])
    a.invert_xaxis(); a.set_xlabel("tumor purity ρ"); a.set_ylabel("mean |pred(ρ)−pred(1)|")
    a.legend(fontsize=6); a.set_title("b  Prediction drift",loc="left",fontweight="bold",fontsize=9)
    # (c) drift by lineage at rho=0.3 (GlobalXGB)
    a=ax[1,0]; s=allpred[(allpred.tme=="mixed")]
    base=s[s.rho==1.0].set_index(["cell","drug"])["GlobalXGB"]; s3_=s[s.rho==0.3]
    dl=[]
    for lin,g in s3_.groupby("lineage"):
        k=g.set_index(["cell","drug"])["GlobalXGB"]; dl.append((lin,np.mean(np.abs(k-base.reindex(k.index))),g.cell.nunique()))
    dl=pd.DataFrame(dl,columns=["lineage","drift","n"]).query("n>=3").sort_values("drift",ascending=False).head(12)
    a.barh(range(len(dl))[::-1],dl.drift,color=NPG_PALETTE[3]); a.set_yticks(range(len(dl))[::-1]); a.set_yticklabels(dl.lineage,fontsize=6)
    a.set_xlabel("GlobalXGB drift at ρ=0.3"); a.set_title("c  Drift by lineage",loc="left",fontweight="bold",fontsize=9)
    # (d) TME version comparison (GlobalXGB drift)
    a=ax[1,1]
    for tme in TME_VERSIONS:
        s=rdf[rdf.tme==tme]; a.plot(s.rho,s.drift_GlobalXGB,"-o",ms=3,label=tme)
    a.invert_xaxis(); a.set_xlabel("tumor purity ρ"); a.set_ylabel("GlobalXGB drift")
    a.legend(fontsize=6,title="TME bg",title_fontsize=6); a.set_title("d  TME background",loc="left",fontweight="bold",fontsize=9)
    fig.tight_layout(); save_fig(fig,"fig4_pancancer_purity_titration",subdir="figures",formats=("pdf","png"),close=True)


def draw_fig3(nnls_df,ddf,err_drift_r,crux):
    setup_nature_style()
    fig,ax=plt.subplots(2,2,figsize=(9,7))
    a=ax[0,0]; a.scatter(nnls_df.rho,nnls_df.pi_mal,s=3,alpha=0.2,color=NPG_PALETTE[2],rasterized=True,edgecolors="none")
    a.plot([0,1],[0,1],"k--",lw=0.5); a.set_xlabel("true ρ"); a.set_ylabel("NNLS π_malignant")
    a.set_title(f"a  Deconv ceiling (r={crux:.3f})",loc="left",fontweight="bold",fontsize=9)
    a=ax[0,1]
    err_by=nnls_df.assign(err=np.abs(nnls_df.pi_mal-nnls_df.rho)).groupby("rho")["err"].mean()
    a.plot(err_by.index,err_by.values,"-o",ms=3,color=NPG_PALETTE[0]); a.invert_xaxis()
    a.set_xlabel("true ρ"); a.set_ylabel("mean |π_mal − ρ|"); a.set_title("b  Deconv error vs purity",loc="left",fontweight="bold",fontsize=9)
    a=ax[1,0]; a.scatter(ddf.deconv_err,ddf.drift_full,s=3,alpha=0.2,color=NPG_PALETTE[4],rasterized=True,edgecolors="none")
    a.set_xlabel("deconv error |π_mal−ρ|"); a.set_ylabel("crDRP-full drift")
    a.set_title(f"c  Deconv error → DRP drift (r={err_drift_r:.3f})",loc="left",fontweight="bold",fontsize=9)
    a=ax[1,1]
    for tme in TME_VERSIONS:
        s=nnls_df[nnls_df.tme==tme]; eb=s.assign(err=np.abs(s.pi_mal-s.rho)).groupby("rho")["err"].mean()
        a.plot(eb.index,eb.values,"-o",ms=3,label=tme)
    a.invert_xaxis(); a.set_xlabel("true ρ"); a.set_ylabel("mean deconv error")
    a.legend(fontsize=6,title="TME bg",title_fontsize=6); a.set_title("d  Error by TME background",loc="left",fontweight="bold",fontsize=9)
    fig.tight_layout(); save_fig(fig,"fig3_deconv_ceiling",subdir="figures",formats=("pdf","png"),close=True)


if __name__=="__main__":
    import argparse; warnings.filterwarnings("ignore")
    p=argparse.ArgumentParser(); p.add_argument("--force",action="store_true"); main(p.parse_args().force)
