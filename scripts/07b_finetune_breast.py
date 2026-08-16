#!/usr/bin/env python3
"""
07b_finetune_breast.py
======================
crDRP breast finetune + benchmark vs baseline (GlobalXGB per-drug 0.30) +
6-variant ablation. Per-drug median Pearson is the headline metric (same as 06).

Splits are byte-identical to 06's GlobalXGB: same 4906-pair frame (45 cells ×
117 embedded drugs), same KFold(shuffle,seed7)/GroupKFold folds.

Strategies (crDRP-full):
  zero-shot   : pan-cancer pretrain → infer breast (no finetune)
  full-ft     : pretrain init, all layers, lr 1e-4, early stop on inner-val
  head-ft     : freeze MLP_enc+MLP_drug, finetune contrib/attn/bias, lr 1e-3

Ablations (pair-holdout, best strategy):
  full / bulk / noattn / noprop / nobias / noPretrain
  arch-modifying variants get their OWN pan-cancer pretrain (cheap).

Outputs:
  out/tables/tbl_3_crdrp_ablation.csv
  out/tables/tbl_3_crdrp_cv_strategy.csv   (3 CV × 3 strategy grid)
  data/processed/crdrp_oof_predictions.parquet
  out/figures/fig2_baseline_benchmark.{pdf,png}  (updated, + crDRP column)
  out/figures/fig3_ablation.{pdf,png}
"""
from __future__ import annotations
import importlib.util, json, logging, sys, warnings
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GroupKFold

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
from io_utils import s3_upload, save_fig, save_table  # noqa
from nature_style import NPG_PALETTE, setup_nature_style  # noqa
_spec = importlib.util.spec_from_file_location("crdrp", PROJ/"scripts"/"07_crdrp_model.py")
crdrp = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(crdrp)

SEED = 7; torch.manual_seed(SEED); np.random.seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
PROC = PROJ/"data"/"processed"; TB = PROC/"crdrp_tensors"; TP = PROC/"crdrp_tensors_pancancer"
LOGS = PROJ/"out"/"logs"; N_FOLDS = 5

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(LOGS/f"07b_finetune_{datetime.now():%Y%m%d_%H%M%S}.log"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("crDRP.step7b")


# ============================================================
# byte-identical folds (replicate 06's construction exactly)
# ============================================================
def build_folds():
    resp = pd.read_parquet(PROC/"breast_response_long.parquet").dropna(subset=["auc"])
    expr_idx = pd.read_parquet(PROC/"breast_expression.parquet").index
    pairs = resp[resp.ModelID.isin(expr_idx)].reset_index(drop=True)        # 11146 (06 order)
    drug_ids = (TB/"drug_ids.txt").read_text().splitlines()
    sub = pairs[pairs.drug_dpc.isin(set(drug_ids))].reset_index(drop=True)  # 4906 (GlobalXGB order)
    folds = {}
    idxarr = np.arange(len(sub))
    folds["pair"] = list(KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(idxarr))
    folds["drug"] = list(GroupKFold(n_splits=N_FOLDS).split(idxarr, groups=sub.drug_dpc.values))
    folds["cell"] = list(GroupKFold(n_splits=N_FOLDS).split(idxarr, groups=sub.ModelID.values))
    return sub, folds


# ============================================================
# shared pan-cancer bulk PCA (for bulk ablation pretrain)
# ============================================================
def build_shared_bulk():
    out_b = TB/"cell_bulk_shared.npy"; out_p = TP/"cell_bulk_shared.npy"
    if out_b.exists() and out_p.exists():
        return
    log.info("  building shared bulk PCA (fit on pan-cancer, project breast) ...")
    pe = pd.read_parquet(PROC/"pancancer_expression.parquet")
    be = pd.read_parquet(PROC/"breast_expression.parquet")
    genes = pe.var(axis=0).sort_values(ascending=False).head(2000).index
    Xp = pe[genes].to_numpy(np.float64); Xb = be[genes].to_numpy(np.float64)
    sc = StandardScaler().fit(Xp); pca = PCA(40, random_state=SEED).fit(sc.transform(Xp))
    post = StandardScaler().fit(pca.transform(sc.transform(Xp)))
    pan_ids = (TP/"cell_ids.txt").read_text().splitlines()
    br_ids = (TB/"cell_ids.txt").read_text().splitlines()
    Pb = post.transform(pca.transform(sc.transform(be.loc[br_ids][genes].to_numpy(np.float64)))).astype(np.float32)
    Pp = post.transform(pca.transform(sc.transform(pe.loc[pan_ids][genes].to_numpy(np.float64)))).astype(np.float32)
    np.save(out_b, Pb); np.save(out_p, Pp)
    log.info(f"  shared bulk: breast {Pb.shape}, pan {Pp.shape}, evr {pca.explained_variance_ratio_.sum():.3f}")


# ============================================================
# metrics (same as 06)
# ============================================================
def _corr(a, b, kind):
    if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9: return np.nan
    return (pearsonr if kind == "p" else spearmanr)(a, b).statistic

def ndcg10(yt, yp, k=10):
    if len(yt) < 2: return np.nan
    rel = -np.asarray(yt); rel = rel - rel.min()
    order = np.argsort(np.asarray(yp))[:k]
    dcg = sum(rel[i]/np.log2(r+2) for r, i in enumerate(order))
    ideal = np.argsort(-rel)[:k]; idcg = sum(rel[i]/np.log2(r+2) for r, i in enumerate(ideal))
    return dcg/idcg if idcg > 0 else np.nan

def metrics(df, method, regime):
    pr=[]; sp=[]
    for d,g in df.groupby("drug_dpc"):
        if g.y_true.notna().sum()>=3:
            pr.append(_corr(g.y_true.values,g.y_pred.values,"p")); sp.append(_corr(g.y_true.values,g.y_pred.values,"s"))
    pr=np.array([x for x in pr if not np.isnan(x)]); sp=np.array([x for x in sp if not np.isnan(x)])
    pc=[]; nd=[]
    for c,g in df.groupby("ModelID"):
        if g.y_true.notna().sum()>=3:
            pc.append(_corr(g.y_true.values,g.y_pred.values,"p")); nd.append(ndcg10(g.y_true.values,g.y_pred.values))
    pc=np.array([x for x in pc if not np.isnan(x)]); nd=np.array([x for x in nd if not np.isnan(x)])
    return {"method":method,"cv_regime":regime,"n_pairs":len(df),"n_drugs":len(pr),
            "perdrug_pearson_median":float(np.median(pr)) if len(pr) else np.nan,
            "perdrug_pearson_iqr":float(np.percentile(pr,75)-np.percentile(pr,25)) if len(pr) else np.nan,
            "perdrug_spearman_median":float(np.median(sp)) if len(sp) else np.nan,
            "percell_pearson_median":float(np.median(pc)) if len(pc) else np.nan,
            "ndcg10_median":float(np.median(nd)) if len(nd) else np.nan,
            "overall_pearson":float(_corr(df.y_true.values,df.y_pred.values,"p")),
            "overall_rmse":float(np.sqrt(np.mean((df.y_true-df.y_pred)**2)))}


# ============================================================
# pan-cancer pretrain for an arbitrary model config (cached)
# ============================================================
_PRECACHE = {}
def pretrain_state(kind, cfg):
    key = (kind, tuple(sorted(cfg.items())))
    if key in _PRECACHE: return _PRECACHE[key]
    # crDRP-full reuses the 07a checkpoint
    if kind == "crdrp" and not any(cfg.get(k) for k in ("no_attn","no_prop","no_bias")):
        ck = torch.load(PROJ/"out"/"models"/"crdrp_pretrain.pt", map_location="cpu", weights_only=False)
        _PRECACHE[key] = ck["state_dict"]; return ck["state_dict"]
    pi=np.load(TP/"cell_pi.npy"); Z=np.load(TP/"cell_Z.npy"); dg=np.load(TP/"drug_feat.npy")
    pc=np.load(TP/"pair_cell_idx.npy"); pdd=np.load(TP/"pair_drug_idx.npy")
    y=pd.read_parquet(TP/"index.parquet")["auc"].to_numpy(np.float32)
    bulk = np.load(TP/"cell_bulk_shared.npy") if kind=="bulk" else None
    log.info(f"    pretraining {kind} {cfg} on pan-cancer ...")
    st = _train(kind, cfg, pi, Z, dg, bulk, pc, pdd, y, n_epoch=60, lr=1e-3,
                inner_val_frac=0.1, by_cells=True, init=None, freeze=False)
    _PRECACHE[key] = st; return st


# ============================================================
# generic train (returns best-inner-val state); kind in {crdrp,bulk}
# ============================================================
def _make_model(kind, cfg):
    if kind == "bulk": return crdrp.BulkDRP(bulk_dim=40, drug_dim=116).to(DEV)
    return crdrp.CrDRP(z_dim=64, drug_dim=116, **cfg).to(DEV)

def _fwd(model, kind, pi, Z, dg, bulk, ci, di):
    t = lambda a: torch.tensor(a).to(DEV)
    if kind == "bulk":
        return model(t(bulk[ci]), t(dg[di]))
    return model(t(pi[ci]), t(Z[ci]), t(dg[di]))[0]

def _train(kind, cfg, pi, Z, dg, bulk, pc, pdd, y, n_epoch, lr,
           inner_val_frac, by_cells, init, freeze):
    model = _make_model(kind, cfg)
    if init is not None:
        model.load_state_dict(init, strict=True)
    if freeze:  # head-ft: freeze encoders
        for n,p in model.named_parameters():
            if n.startswith("mlp_enc") or n.startswith("mlp_drug") or n.startswith("mlp_bulk") or n=="comp_id":
                p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=3e-4)
    # inner-val split for early stop
    rng = np.random.default_rng(SEED)
    if by_cells:
        cu = np.unique(pc); rng.shuffle(cu); vc = set(cu[:max(1,int(inner_val_frac*len(cu)))])
        vmask = np.array([c in vc for c in pc])
    else:
        perm = rng.permutation(len(pc)); ncut = int(inner_val_frac*len(pc))
        vmask = np.zeros(len(pc), bool); vmask[perm[:ncut]] = True
    tr, va = np.where(~vmask)[0], np.where(vmask)[0]
    best_sp, best_state, since = -1e9, {k:v.cpu().clone() for k,v in model.state_dict().items()}, 0
    bs = 512
    for ep in range(n_epoch):
        model.train(); perm = rng.permutation(len(tr))
        for i in range(0, len(tr), bs):
            j = tr[perm[i:i+bs]]
            opt.zero_grad()
            if kind=="bulk":
                r = _fwd(model,kind,pi,Z,dg,bulk,pc[j],pdd[j]); loss = torch.nn.functional.huber_loss(r, torch.tensor(y[j]).to(DEV), delta=0.05)
            else:
                out = model(torch.tensor(pi[pc[j]]).to(DEV),torch.tensor(Z[pc[j]]).to(DEV),torch.tensor(dg[pdd[j]]).to(DEV))
                loss,_,_ = crdrp.crdrp_loss(out[0], torch.tensor(y[j]).to(DEV), out[1])
            loss.backward(); torch.nn.utils.clip_grad_norm_(params,5.0); opt.step()
        # inner val spearman
        model.eval()
        with torch.no_grad():
            rp = _fwd(model,kind,pi,Z,dg,bulk,pc[va],pdd[va]).cpu().numpy()
        sp = spearmanr(y[va], rp).statistic if np.std(rp)>1e-9 else -1
        if sp > best_sp: best_sp=sp; best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}; since=0
        else:
            since+=1
            if since>=15: break
    return best_state


def predict(kind, cfg, state, pi, Z, dg, bulk, ci, di):
    model = _make_model(kind, cfg); model.load_state_dict(state); model.eval()
    with torch.no_grad():
        return _fwd(model, kind, pi, Z, dg, bulk, ci, di).cpu().numpy()


# ============================================================
def run_variant(kind, cfg, strategy, sub, folds, regime, tensors, use_pretrain=True):
    pi,Z,dg,bulk = tensors
    cell_ids = (TB/"cell_ids.txt").read_text().splitlines(); cmap={c:i for i,c in enumerate(cell_ids)}
    drug_ids = (TB/"drug_ids.txt").read_text().splitlines(); dmap={d:i for i,d in enumerate(drug_ids)}
    ci_all = sub.ModelID.map(cmap).to_numpy(); di_all = sub.drug_dpc.map(dmap).to_numpy()
    y_all = sub.auc.to_numpy(np.float32)
    init = pretrain_state(kind, cfg) if use_pretrain else None
    oof=[]
    for tr,te in folds[regime]:
        if strategy=="zeroshot":
            st = init
        else:
            freeze = (strategy=="head")
            lr = 1e-4 if strategy=="full" else 1e-3
            st = _train(kind,cfg,pi,Z,dg,bulk, ci_all[tr],di_all[tr],y_all[tr],
                        n_epoch=80, lr=lr, inner_val_frac=0.15, by_cells=(regime=="cell"),
                        init=init, freeze=freeze)
        yp = predict(kind,cfg,st,pi,Z,dg,bulk, ci_all[te],di_all[te])
        oof.append(pd.DataFrame({"ModelID":sub.ModelID.values[te],"drug_dpc":sub.drug_dpc.values[te],
                                 "y_true":y_all[te],"y_pred":yp}))
    return pd.concat(oof, ignore_index=True)


def main():
    log.info(f"crDRP Step 7b; seed={SEED}; device={DEV}")
    build_shared_bulk()
    sub, folds = build_folds()
    log.info(f"  folds (4906 pairs): " + ", ".join(
        f"{r}={[len(te) for _,te in folds[r]]}" for r in ("pair","drug","cell")))

    pi=np.load(TB/"cell_pi.npy"); Z=np.load(TB/"cell_Z.npy"); dg=np.load(TB/"drug_feat.npy")
    bulk=np.load(TB/"cell_bulk_shared.npy")
    tensors=(pi,Z,dg,bulk)

    # ---- 3 CV × 3 strategy grid (crDRP-full) ----
    grid=[]; oof_store=[]
    for regime in ("pair","drug","cell"):
        for strat in ("zeroshot","full","head"):
            oof = run_variant("crdrp",{},strat,sub,folds,regime,tensors)
            m = metrics(oof,f"crDRP-{strat}",regime); grid.append(m)
            oof["method"]=f"crDRP-{strat}"; oof["cv_regime"]=regime; oof_store.append(oof)
            log.info(f"  [{regime}/{strat}] per-drug Pearson median={m['perdrug_pearson_median']:.3f} "
                     f"overall={m['overall_pearson']:.3f} RMSE={m['overall_rmse']:.3f}")
    grid_df=pd.DataFrame(grid)
    save_table(grid_df,"tbl_3_crdrp_cv_strategy",subdir="tables",formats=("csv",),index=False)

    # pick best strategy by pair-holdout per-drug
    pair_g = grid_df[grid_df.cv_regime=="pair"].sort_values("perdrug_pearson_median",ascending=False)
    best_strat = pair_g.iloc[0]["method"].replace("crDRP-","")
    log.info(f"  best strategy (pair-holdout): {best_strat}")

    # ---- ablation (pair-holdout, best strategy) ----
    ab=[]; ab_oof=[]
    variants = [("crDRP-full","crdrp",{},True),
                ("crDRP-bulk","bulk",{},True),
                ("crDRP-noattn","crdrp",{"no_attn":True},True),
                ("crDRP-noprop","crdrp",{"no_prop":True},True),
                ("crDRP-nobias","crdrp",{"no_bias":True},True),
                ("crDRP-noPretrain","crdrp",{},False)]
    for name,kind,cfg,usep in variants:
        oof = run_variant(kind,cfg,best_strat,sub,folds,"pair",tensors,use_pretrain=usep)
        m = metrics(oof,name,"pair"); ab.append(m)
        oof["method"]=name; oof["cv_regime"]="pair_ablation"; ab_oof.append(oof)
        log.info(f"  [ablation/{name}] per-drug Pearson median={m['perdrug_pearson_median']:.3f}")
    ab_df=pd.DataFrame(ab)
    save_table(ab_df,"tbl_3_crdrp_ablation",subdir="tables",formats=("csv",),index=False)

    all_oof=pd.concat(oof_store+ab_oof,ignore_index=True)
    all_oof.to_parquet(PROC/"crdrp_oof_predictions.parquet",index=False)
    s3_upload(PROC/"crdrp_oof_predictions.parquet",s3_subpath="data/processed/crdrp_oof_predictions.parquet")

    draw_figs(grid_df, ab_df, all_oof, best_strat)
    report(grid_df, ab_df, best_strat)


def draw_figs(grid_df, ab_df, all_oof, best_strat):
    setup_nature_style()
    base = pd.read_parquet(PROC/"baseline_oof_predictions.parquet")
    # ---- fig2 updated ----
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    ax=axes[0]
    methods=["ElasticNet","RandomForest","XGBoost","GlobalXGB",f"crDRP-{best_strat}"]
    mc={m:NPG_PALETTE[i] for i,m in enumerate(methods)}
    regimes=["pair","cell","drug"]; width=0.16
    def perdrug_list(df,meth,reg):
        s=df[(df.method==meth)&(df.cv_regime==reg)]; out=[]
        for d,g in s.groupby("drug_dpc"):
            if g.y_true.notna().sum()>=3 and g.y_true.std()>1e-9 and g.y_pred.std()>1e-9:
                out.append(pearsonr(g.y_true,g.y_pred).statistic)
        return out
    for mi,meth in enumerate(methods):
        src = all_oof if meth.startswith("crDRP") else base
        for ri,reg in enumerate(regimes):
            vals=perdrug_list(src,meth,reg)
            if not vals: continue
            x=ri+(mi-2)*width
            ax.boxplot(vals,positions=[x],widths=width*0.9,patch_artist=True,
                       boxprops=dict(facecolor=mc[meth],edgecolor="black",linewidth=0.3),
                       medianprops=dict(color="black",linewidth=0.5),
                       whiskerprops=dict(linewidth=0.3),capprops=dict(linewidth=0.3),showfliers=False)
    ax.axhline(0.30,color="grey",ls="--",lw=0.6); ax.axhline(0,color="grey",lw=0.3)
    ax.set_xticks(range(len(regimes))); ax.set_xticklabels([f"{r}-holdout" for r in regimes],fontsize=7)
    ax.set_ylabel("per-drug Pearson r"); ax.set_title("a  crDRP vs baselines",loc="left",fontweight="bold",fontsize=9)
    ax.legend([plt.Rectangle((0,0),1,1,color=mc[m]) for m in methods],methods,fontsize=5,ncol=3,
              loc="upper center",bbox_to_anchor=(0.5,-0.16),frameon=False)
    ax=axes[1]
    s=all_oof[(all_oof.method==f"crDRP-{best_strat}")&(all_oof.cv_regime=="pair")]
    ax.scatter(s.y_true,s.y_pred,s=2,alpha=0.3,color=NPG_PALETTE[4],rasterized=True,edgecolors="none")
    lims=[s.y_true.min(),s.y_true.max()]; ax.plot(lims,lims,"k--",lw=0.5)
    r=pearsonr(s.y_true,s.y_pred).statistic; rmse=np.sqrt(np.mean((s.y_true-s.y_pred)**2))
    ax.set_xlabel("measured AUC"); ax.set_ylabel("predicted AUC")
    ax.set_title(f"b  crDRP-{best_strat} pair-holdout\n(overall r={r:.3f}, RMSE={rmse:.3f})",loc="left",fontweight="bold",fontsize=9)
    fig.tight_layout(); save_fig(fig,"fig2_baseline_benchmark",subdir="figures",formats=("pdf","png"),close=True)

    # ---- fig3 ablation ----
    fig,ax=plt.subplots(figsize=(6,4))
    order=["crDRP-full","crDRP-bulk","crDRP-noattn","crDRP-noprop","crDRP-nobias","crDRP-noPretrain"]
    vals=[ab_df[ab_df.method==m]["perdrug_pearson_median"].iloc[0] for m in order]
    colors=[NPG_PALETTE[0]]+[NPG_PALETTE[3]]*5
    bars=ax.bar(range(len(order)),vals,color=colors,edgecolor="black",linewidth=0.4)
    ax.axhline(0.30,color="grey",ls="--",lw=0.7,label="GlobalXGB 0.30")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order,rotation=35,ha="right",fontsize=7)
    ax.set_ylabel("per-drug Pearson median (pair-holdout)")
    ax.set_title("crDRP ablation",loc="left",fontweight="bold")
    for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+0.005,f"{v:.3f}",ha="center",fontsize=6)
    ax.legend(fontsize=7); fig.tight_layout()
    save_fig(fig,"fig3_ablation",subdir="figures",formats=("pdf","png"),close=True)


def report(grid_df, ab_df, best_strat):
    log.info("="*60); log.info("SUMMARY")
    for reg in ("pair","drug","cell"):
        sub=grid_df[grid_df.cv_regime==reg]
        best=sub.sort_values("perdrug_pearson_median",ascending=False).iloc[0]
        log.info(f"  {reg}-holdout best crDRP: {best['method']} per-drug median {best['perdrug_pearson_median']:.3f}")
    full=ab_df[ab_df.method=="crDRP-full"]["perdrug_pearson_median"].iloc[0]
    bulk=ab_df[ab_df.method=="crDRP-bulk"]["perdrug_pearson_median"].iloc[0]
    log.info(f"  compartment gain (full {full:.3f} - bulk {bulk:.3f}) = {full-bulk:+.3f}")
    log.info("Done.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
