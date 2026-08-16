#!/usr/bin/env python3
"""
07c_purity_titration.py
=======================
Decisive go/no-go for the purity-robustness proposition:
  "crDRP (deconvolve-then-predict) is robust to falling tumor purity; a bulk
   predictor (predict-on-raw-bulk) drifts as TME contamination rises."

Part A — crDRP-rawmal: malignant compartment Z = raw bulk (projected to the
  shared 64-d malignant Z basis) instead of BayesPrism Z̃. TME compartments keep
  deconvolved Z̃. Same pan-cancer pretrain + breast head-finetune; report
  pair-holdout per-drug median Pearson (expect: does it recover toward bulk 0.29?).

Part B — in-silico purity titration:
  pseudo_bulk(cell, ρ) = ρ·malignant_TPM(cell) + (1-ρ)·TME_TPM   (linear TPM space)
  ρ ∈ {1.0 .. 0.1}. Ground truth = measured AUC at ρ=1 (malignant unchanged →
  a purity-robust model should not drift).
    bulk model : crDRP-bulk eats pseudo_bulk PCA directly  → drifts
    crDRP      : NNLS-deconvolve pseudo_bulk → π + recovered malignant Z → predict
  Crux metric: corr(NNLS π_malignant, true ρ) — if deconvolution fails, crDRP drifts too.

Honest caveat: pseudo-bulk TME background and the NNLS reference both come from the
Wu atlas (signature), so the TME-recovery side is partially circular; the malignant
side is NOT (NNLS uses the global Wu-malignant signature vs cell-specific malignant).

Outputs: out/figures/fig4_purity_titration.{pdf,png}, out/tables/tbl_4_purity_titration.csv
"""
from __future__ import annotations
import importlib.util, logging, sys, warnings
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from scipy.stats import pearsonr, spearmanr
from scipy.optimize import nnls
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ/"src")); sys.path.insert(0, str(PROJ/"scripts"))
from io_utils import s3_upload, save_fig, save_table  # noqa
from nature_style import NPG_PALETTE, setup_nature_style  # noqa
_m = importlib.util.spec_from_file_location("crdrp", PROJ/"scripts"/"07_crdrp_model.py")
crdrp = importlib.util.module_from_spec(_m); _m.loader.exec_module(crdrp)
_b = importlib.util.spec_from_file_location("step7b", PROJ/"scripts"/"07b_finetune_breast.py")
s7b = importlib.util.module_from_spec(_b); _b.loader.exec_module(s7b)

SEED=7; torch.manual_seed(SEED); np.random.seed(SEED)
DEV="cuda" if torch.cuda.is_available() else "cpu"
PROC=PROJ/"data"/"processed"; TB=PROC/"crdrp_tensors"; TP=PROC/"crdrp_tensors_pancancer"; LOGS=PROJ/"out"/"logs"
COMP=["malignant_epithelial","normal_epithelial","CAF","PVL","endothelial","T_NK","B_plasma","myeloid"]
RHOS=[1.0,0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(LOGS/f"07c_purity_{datetime.now():%Y%m%d_%H%M%S}.log"),
                              logging.StreamHandler(sys.stdout)])
log=logging.getLogger("crDRP.step7c")


# ---- shared malignant Z basis projector (from z_pca_basis.npz) ----
class ZProjector:
    def __init__(self):
        d = np.load(TB/"z_pca_basis.npz", allow_pickle=True)
        self.genes = list(d["genes"]); self.gidx = {g:i for i,g in enumerate(self.genes)}
        self.d = d
    def project(self, expr_log1p, comp):
        # expr_log1p: (n, n_basis_genes) aligned to self.genes
        x = (expr_log1p - self.d[f"{comp}_mean"]) / self.d[f"{comp}_scale"]
        pcs = x @ self.d[f"{comp}_comp"].T
        return ((pcs - self.d[f"{comp}_pmean"]) / self.d[f"{comp}_pscale"]).astype(np.float32)


def build_rawmal_Z(cohort, proj):
    """cell_Z with malignant column replaced by raw-bulk projection."""
    Z = np.load((TB if cohort=="breast" else TP)/"cell_Z.npy").copy()
    ids = ((TB if cohort=="breast" else TP)/"cell_ids.txt").read_text().splitlines()
    expr = pd.read_parquet(PROC/("breast_expression.parquet" if cohort=="breast"
                                 else "pancancer_expression.parquet")).loc[ids]
    g = [x for x in proj.genes if x in expr.columns]
    # raw bulk linear → log1p, aligned to basis genes (missing→0)
    lin = np.expm1(expr[g].to_numpy(np.float64)*np.log(2))
    full = np.zeros((len(ids), len(proj.genes)))
    cols = [proj.gidx[x] for x in g]; full[:, cols] = np.log1p(lin)
    Z[:, 0, :] = proj.project(full, "malignant_epithelial")
    return Z


# ============================================================
def partA(proj):
    log.info("="*60); log.info("Part A: crDRP-rawmal cell-line pair-holdout")
    sub, folds = s7b.build_folds()
    pi=np.load(TB/"cell_pi.npy"); dg=np.load(TB/"drug_feat.npy")
    Zb=build_rawmal_Z("breast",proj); Zp=build_rawmal_Z("pancancer",proj)
    # pretrain on pancancer rawmal
    pip=np.load(TP/"cell_pi.npy"); dgp=np.load(TP/"drug_feat.npy")
    pcp=np.load(TP/"pair_cell_idx.npy"); pdp=np.load(TP/"pair_drug_idx.npy")
    yp=pd.read_parquet(TP/"index.parquet")["auc"].to_numpy(np.float32)
    log.info("  pretraining crDRP-rawmal on pan-cancer ...")
    pre = s7b._train("crdrp",{},pip,Zp,dgp,None,pcp,pdp,yp,n_epoch=60,lr=1e-3,
                     inner_val_frac=0.1,by_cells=True,init=None,freeze=False)
    cmap={c:i for i,c in enumerate((TB/"cell_ids.txt").read_text().splitlines())}
    dmap={d:i for i,d in enumerate((TB/"drug_ids.txt").read_text().splitlines())}
    ci=sub.ModelID.map(cmap).to_numpy(); di=sub.drug_dpc.map(dmap).to_numpy(); y=sub.auc.to_numpy(np.float32)
    oof=[]
    for tr,te in folds["pair"]:
        st=s7b._train("crdrp",{},pi,Zb,dg,None,ci[tr],di[tr],y[tr],n_epoch=80,lr=1e-3,
                      inner_val_frac=0.15,by_cells=False,init=pre,freeze=True)
        yp_=s7b.predict("crdrp",{},st,pi,Zb,dg,None,ci[te],di[te])
        oof.append(pd.DataFrame({"ModelID":sub.ModelID.values[te],"drug_dpc":sub.drug_dpc.values[te],
                                 "y_true":y[te],"y_pred":yp_}))
    m=s7b.metrics(pd.concat(oof,ignore_index=True),"crDRP-rawmal","pair")
    log.info(f"  crDRP-rawmal pair-holdout per-drug median Pearson = {m['perdrug_pearson_median']:.3f} "
             f"(full was 0.223, bulk 0.291, baseline 0.30)")
    return m, pre, Zb


# ============================================================
def train_full(kind, cfg, Z, bulk, proj):
    """Train one model on ALL breast pairs (pretrain + head-ft) for titration."""
    sub,_=s7b.build_folds()
    pi=np.load(TB/"cell_pi.npy"); dg=np.load(TB/"drug_feat.npy")
    cmap={c:i for i,c in enumerate((TB/"cell_ids.txt").read_text().splitlines())}
    dmap={d:i for i,d in enumerate((TB/"drug_ids.txt").read_text().splitlines())}
    ci=sub.ModelID.map(cmap).to_numpy(); di=sub.drug_dpc.map(dmap).to_numpy(); y=sub.auc.to_numpy(np.float32)
    # pretrain
    pip=np.load(TP/"cell_pi.npy"); dgp=np.load(TP/"drug_feat.npy")
    pcp=np.load(TP/"pair_cell_idx.npy"); pdp=np.load(TP/"pair_drug_idx.npy")
    ypp=pd.read_parquet(TP/"index.parquet")["auc"].to_numpy(np.float32)
    if kind=="bulk":
        Zp=None; bp=np.load(TP/"cell_bulk_shared.npy")
    else:
        Zp=build_rawmal_Z("pancancer",proj); bp=None
    pre=s7b._train(kind,cfg,pip,Zp,dgp,bp,pcp,pdp,ypp,n_epoch=60,lr=1e-3,
                   inner_val_frac=0.1,by_cells=True,init=None,freeze=False)
    st=s7b._train(kind,cfg,pi,Z,dg,bulk,ci,di,y,n_epoch=80,lr=1e-3,
                  inner_val_frac=0.15,by_cells=False,init=pre,freeze=True)
    return st, (pi,dg,cmap,dmap)


def partB(proj, rawmal_Zb, rawmal_state):
    log.info("="*60); log.info("Part B: in-silico purity titration")
    # ---- signature (linear TPM-normalized, 8 compartments) ----
    sig=pd.read_parquet(PROC/"signature_matrix_wu.parquet")  # gene × 8 (log-norm mean)
    genes=[g for g in proj.genes if g in sig.index]
    S_lin=np.expm1(sig.loc[genes, COMP].to_numpy(np.float64))      # (G,8) linear
    S_lin=S_lin/ (S_lin.sum(0,keepdims=True)+1e-9) * 1e6           # TPM-normalize each compartment
    TME_idx=list(range(1,8)); mal_i=0
    TME_lin = S_lin[:,TME_idx].mean(1); TME_lin=TME_lin/TME_lin.sum()*1e6   # mixed-TME background (TPM)

    # ---- breast malignant TPM per cell (on basis genes) ----
    be=pd.read_parquet(PROC/"breast_expression.parquet")
    cell_ids=(TB/"cell_ids.txt").read_text().splitlines()
    malTPM=np.expm1(be.loc[cell_ids, genes].to_numpy(np.float64)*np.log(2))   # (n_cell,G) TPM
    malTPM=malTPM/(malTPM.sum(1,keepdims=True)+1e-9)*1e6

    # ---- bulk PCA transform (refit on pancancer var-2000, project pseudo-bulks) ----
    pe=pd.read_parquet(PROC/"pancancer_expression.parquet")
    vargenes=pe.var(0).sort_values(ascending=False).head(2000).index
    vg=[g for g in vargenes if g in be.columns]
    scb=StandardScaler().fit(pe[vg].to_numpy(np.float64))
    pcab=PCA(40,random_state=SEED).fit(scb.transform(pe[vg].to_numpy(np.float64)))
    postb=StandardScaler().fit(pcab.transform(scb.transform(pe[vg].to_numpy(np.float64))))
    def bulk_feat(log2tpm_df):  # df: cells × vg (log2 TPM)
        return postb.transform(pcab.transform(scb.transform(log2tpm_df))).astype(np.float32)

    # ---- train the two titration models on ALL breast ----
    bulk_real=np.load(TB/"cell_bulk_shared.npy")
    log.info("  training crDRP-bulk (titration) ...")
    st_bulk,(pi,dg,cmap,dmap)=train_full("bulk",{},None,bulk_real,proj)
    log.info("  using crDRP-rawmal (titration) from Part A ...")
    st_craw=rawmal_state

    # ---- response pairs (drug indices) ----
    sub,_=s7b.build_folds()
    # ground truth per (cell,drug): measured AUC
    gt=sub.set_index(["ModelID","drug_dpc"])["auc"]
    drugs=sorted(sub.drug_dpc.unique())
    Zb_dec=np.load(TB/"cell_Z.npy")  # deconvolved TME Z for breast (used as TME Z fallback)

    rows=[]; pi_recovery=[]
    # signature genes index in basis
    gpos=[proj.gidx[g] for g in genes]
    S_for_nnls=S_lin  # (G,8)
    for ci_, cell in enumerate(cell_ids):
        mal_c=malTPM[ci_]                       # (G,) TPM
        for rho in RHOS:
            pseudo=rho*mal_c+(1-rho)*TME_lin    # (G,) TPM linear
            # --- NNLS deconvolution: pseudo ≈ S @ pi ---
            pihat,_=nnls(S_for_nnls, pseudo)
            pihat=pihat/(pihat.sum()+1e-9)
            pi_recovery.append((rho, pihat[mal_i]))
            # --- recover malignant expr: unmix ---
            mal_est=np.clip((pseudo - S_lin[:,TME_idx]@pihat[TME_idx]) / max(pihat[mal_i],1e-3), 0, None)
            # build crDRP rawmal input Z: malignant=recovered, TME=deconvolved (breast cell's)
            Zin=Zb_dec[ci_].copy()  # (8,64) deconvolved
            full_log=np.zeros(len(proj.genes)); full_log[gpos]=np.log1p(mal_est)
            Zin[0]=proj.project(full_log[None,:],"malignant_epithelial")[0]
            # --- bulk input: pseudo → log2tpm → PCA40 ---
            ps_log2=pd.DataFrame((np.log2(pseudo+1))[None,:], columns=genes).reindex(columns=vg, fill_value=0.0)
            bfeat=bulk_feat(ps_log2.to_numpy(np.float64))[0]
            # --- predict for all drugs ---
            di_all=np.array([dmap[d] for d in drugs])
            ci_rep=np.zeros(len(drugs),int)  # single cell; we feed arrays per-drug
            # crDRP rawmal
            mod=crdrp.CrDRP(z_dim=64,drug_dim=116); mod.load_state_dict(st_craw); mod.eval()
            with torch.no_grad():
                pir=torch.tensor(np.repeat(pihat[None,:].astype(np.float32),len(drugs),0))
                Zr=torch.tensor(np.repeat(Zin[None,:,:].astype(np.float32),len(drugs),0))
                rc=mod(pir,Zr,torch.tensor(dg[di_all]))[0].numpy()
            # bulk
            mb=crdrp.BulkDRP(bulk_dim=40,drug_dim=116); mb.load_state_dict(st_bulk); mb.eval()
            with torch.no_grad():
                rb=mb(torch.tensor(np.repeat(bfeat[None,:],len(drugs),0)),torch.tensor(dg[di_all])).numpy()
            for j,d in enumerate(drugs):
                if (cell,d) in gt.index:
                    rows.append({"cell":cell,"drug":d,"rho":rho,"gt":gt.loc[(cell,d)],
                                 "pred_crdrp":rc[j],"pred_bulk":rb[j]})
        if (ci_+1)%15==0: log.info(f"    titrated {ci_+1}/{len(cell_ids)} cells")
    df=pd.DataFrame(rows)
    pr=pd.DataFrame(pi_recovery,columns=["rho","pi_mal"])
    df.to_parquet(PROC/"titration_raw_predictions.parquet",index=False)
    pr.to_parquet(PROC/"titration_pi_recovery.parquet",index=False)
    log.info(f"  saved raw titration predictions ({len(df)} rows)")

    # ---- metrics per rho ----
    res=[]
    base_c=df[df.rho==1.0].set_index(["cell","drug"])["pred_crdrp"]
    base_b=df[df.rho==1.0].set_index(["cell","drug"])["pred_bulk"]
    for rho in RHOS:
        sub_r=df[df.rho==rho]
        def perdrug(col):
            rs=[]
            for d,g in sub_r.groupby("drug"):
                if g["gt"].notna().sum()>=3 and g["gt"].std()>1e-9 and g[col].std()>1e-9:
                    rs.append(pearsonr(g["gt"],g[col]).statistic)
            return np.median(rs) if rs else np.nan
        key=sub_r.set_index(["cell","drug"])
        drift_c=np.mean(np.abs(key["pred_crdrp"]-base_c.reindex(key.index)))
        drift_b=np.mean(np.abs(key["pred_bulk"]-base_b.reindex(key.index)))
        res.append({"rho":rho,"perdrug_pearson_crdrp":perdrug("pred_crdrp"),
                    "perdrug_pearson_bulk":perdrug("pred_bulk"),
                    "drift_crdrp":drift_c,"drift_bulk":drift_b,
                    "pi_mal_mean":pr[pr.rho==rho]["pi_mal"].mean()})
    rdf=pd.DataFrame(res)
    save_table(rdf,"tbl_4_purity_titration",subdir="tables",formats=("csv",),index=False)
    pimal_corr=pearsonr(pr.rho,pr.pi_mal).statistic
    log.info(f"  CRUX: corr(NNLS pi_malignant, true rho) = {pimal_corr:.3f}")
    log.info("  per-rho:\n"+rdf.round(3).to_string(index=False))

    draw_fig4(rdf,df,pr,pimal_corr)
    return rdf, pimal_corr


def draw_fig4(rdf,df,pr,pimal_corr):
    setup_nature_style()
    fig,ax=plt.subplots(2,2,figsize=(9,7))
    # (a) per-drug Pearson vs rho
    a=ax[0,0]
    a.plot(rdf.rho,rdf.perdrug_pearson_crdrp,"-o",ms=3,color=NPG_PALETTE[0],label="crDRP (deconv)")
    a.plot(rdf.rho,rdf.perdrug_pearson_bulk,"-s",ms=3,color=NPG_PALETTE[3],label="bulk")
    a.set_xlabel("tumor purity ρ"); a.set_ylabel("per-drug Pearson vs measured AUC")
    a.invert_xaxis(); a.legend(fontsize=7); a.set_title("a  Accuracy vs purity",loc="left",fontweight="bold",fontsize=9)
    # (b) drift vs rho
    a=ax[0,1]
    a.plot(rdf.rho,rdf.drift_crdrp,"-o",ms=3,color=NPG_PALETTE[0],label="crDRP")
    a.plot(rdf.rho,rdf.drift_bulk,"-s",ms=3,color=NPG_PALETTE[3],label="bulk")
    a.set_xlabel("tumor purity ρ"); a.set_ylabel("mean |pred(ρ) − pred(1.0)|")
    a.invert_xaxis(); a.legend(fontsize=7); a.set_title("b  Prediction drift",loc="left",fontweight="bold",fontsize=9)
    # (c) rho=0.3 scatter
    a=ax[1,0]; s=df[df.rho==0.3]
    a.scatter(s["gt"],s.pred_bulk,s=2,alpha=0.3,color=NPG_PALETTE[3],label="bulk",rasterized=True,edgecolors="none")
    a.scatter(s["gt"],s.pred_crdrp,s=2,alpha=0.3,color=NPG_PALETTE[0],label="crDRP",rasterized=True,edgecolors="none")
    lims=[s["gt"].min(),s["gt"].max()]; a.plot(lims,lims,"k--",lw=0.5)
    a.set_xlabel("measured AUC (ρ=1)"); a.set_ylabel("predicted AUC at ρ=0.3")
    a.legend(fontsize=7); a.set_title("c  Low-purity (ρ=0.3)",loc="left",fontweight="bold",fontsize=9)
    # (d) pi_mal vs rho (CRUX)
    a=ax[1,1]
    a.scatter(pr.rho,pr.pi_mal,s=4,alpha=0.3,color=NPG_PALETTE[2],rasterized=True,edgecolors="none")
    a.plot([0,1],[0,1],"k--",lw=0.5)
    a.set_xlabel("true ρ"); a.set_ylabel("NNLS π_malignant")
    a.set_title(f"d  Deconvolution crux (r={pimal_corr:.3f})",loc="left",fontweight="bold",fontsize=9)
    fig.tight_layout(); save_fig(fig,"fig4_purity_titration",subdir="figures",formats=("pdf","png"),close=True)


def main():
    log.info(f"crDRP Step 7c purity titration; seed={SEED}; device={DEV}")
    proj=ZProjector()
    mA, rawmal_pre, rawmal_Zb = partA(proj)
    # final rawmal model trained on ALL breast for titration
    log.info("  training crDRP-rawmal on ALL breast for titration ...")
    sub,_=s7b.build_folds()
    pi=np.load(TB/"cell_pi.npy"); dg=np.load(TB/"drug_feat.npy")
    cmap={c:i for i,c in enumerate((TB/"cell_ids.txt").read_text().splitlines())}
    dmap={d:i for i,d in enumerate((TB/"drug_ids.txt").read_text().splitlines())}
    ci=sub.ModelID.map(cmap).to_numpy(); di=sub.drug_dpc.map(dmap).to_numpy(); y=sub.auc.to_numpy(np.float32)
    st_craw=s7b._train("crdrp",{},pi,rawmal_Zb,dg,None,ci,di,y,n_epoch=80,lr=1e-3,
                       inner_val_frac=0.15,by_cells=False,init=rawmal_pre,freeze=True)
    rdf,pimal_corr=partB(proj, rawmal_Zb, st_craw)
    log.info("="*60); log.info("VERDICT INPUTS")
    log.info(f"  crDRP-rawmal cell-line per-drug: {mA['perdrug_pearson_median']:.3f}")
    log.info(f"  pi_mal vs rho corr (crux): {pimal_corr:.3f}")
    for rho in (0.5,0.3):
        r=rdf[rdf.rho==rho].iloc[0]
        log.info(f"  ρ={rho}: crDRP per-drug {r.perdrug_pearson_crdrp:.3f} vs bulk {r.perdrug_pearson_bulk:.3f} "
                 f"| drift crDRP {r.drift_crdrp:.3f} vs bulk {r.drift_bulk:.3f}")
    log.info("Done.")


if __name__=="__main__":
    warnings.filterwarnings("ignore"); main()
