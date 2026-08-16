#!/usr/bin/env python3
"""
07d_leakfree_pretrain.py
========================
Resolve the Step 7c Part-A confound: does crDRP-rawmal still beat baseline (0.30)
when the 45 breast cell lines are EXCLUDED from pan-cancer pretrain?
  - leaky pretrain (breast included) gave rawmal pair-holdout per-drug = 0.376
  - clean test: re-pretrain with breast cells removed, then breast pair-holdout finetune
Also runs leak-free crDRP-bulk for context.
Reports per-drug median Pearson vs baseline GlobalXGB 0.30.
"""
from __future__ import annotations
import importlib.util, logging, sys, warnings
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, torch

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ/"src")); sys.path.insert(0, str(PROJ/"scripts"))
from io_utils import save_table  # noqa
_b = importlib.util.spec_from_file_location("step7b", PROJ/"scripts"/"07b_finetune_breast.py")
s7b = importlib.util.module_from_spec(_b); _b.loader.exec_module(s7b)
_c = importlib.util.spec_from_file_location("step7c", PROJ/"scripts"/"07c_purity_titration.py")
s7c = importlib.util.module_from_spec(_c); _c.loader.exec_module(s7c)

SEED=7; torch.manual_seed(SEED); np.random.seed(SEED)
PROC=PROJ/"data"/"processed"; TB=PROC/"crdrp_tensors"; TP=PROC/"crdrp_tensors_pancancer"; LOGS=PROJ/"out"/"logs"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(LOGS/f"07d_leakfree_{datetime.now():%Y%m%d_%H%M%S}.log"),
                              logging.StreamHandler(sys.stdout)])
log=logging.getLogger("crDRP.step7d")


def leakfree_pairs():
    """pan-cancer pretrain pairs with breast cells removed."""
    breast = set((TB/"cell_ids.txt").read_text().splitlines())
    pan_ids = (TP/"cell_ids.txt").read_text().splitlines()
    pan_is_breast = np.array([c in breast for c in pan_ids])
    pc=np.load(TP/"pair_cell_idx.npy"); pdd=np.load(TP/"pair_drug_idx.npy")
    y=pd.read_parquet(TP/"index.parquet")["auc"].to_numpy(np.float32)
    keep = ~pan_is_breast[pc]
    n_breast_cells = int(pan_is_breast.sum())
    log.info(f"  pan-cancer cells that are breast: {n_breast_cells}; "
             f"pairs dropped: {(~keep).sum()} / {len(pc)} → {keep.sum()} leak-free pairs")
    return pc[keep], pdd[keep], y[keep]


def finetune_eval(kind, cfg, Z, bulk, pretrain_state, tag):
    sub, folds = s7b.build_folds()
    pi=np.load(TB/"cell_pi.npy"); dg=np.load(TB/"drug_feat.npy")
    cmap={c:i for i,c in enumerate((TB/"cell_ids.txt").read_text().splitlines())}
    dmap={d:i for i,d in enumerate((TB/"drug_ids.txt").read_text().splitlines())}
    ci=sub.ModelID.map(cmap).to_numpy(); di=sub.drug_dpc.map(dmap).to_numpy(); y=sub.auc.to_numpy(np.float32)
    oof=[]
    for tr,te in folds["pair"]:
        st=s7b._train(kind,cfg,pi,Z,dg,bulk,ci[tr],di[tr],y[tr],n_epoch=80,lr=1e-3,
                      inner_val_frac=0.15,by_cells=False,init=pretrain_state,freeze=True)
        yp=s7b.predict(kind,cfg,st,pi,Z,dg,bulk,ci[te],di[te])
        oof.append(pd.DataFrame({"ModelID":sub.ModelID.values[te],"drug_dpc":sub.drug_dpc.values[te],
                                 "y_true":y[te],"y_pred":yp}))
    m=s7b.metrics(pd.concat(oof,ignore_index=True),tag,"pair")
    log.info(f"  {tag}: per-drug median Pearson = {m['perdrug_pearson_median']:.3f}")
    return m


def main():
    log.info("crDRP Step 7d: leakage-free pretrain test")
    proj=s7c.ZProjector()
    pc,pdd,y = leakfree_pairs()
    pip=np.load(TP/"cell_pi.npy"); dgp=np.load(TP/"drug_feat.npy")

    rows=[]
    # ---- crDRP-rawmal (leak-free) ----
    Zp_raw=s7c.build_rawmal_Z("pancancer",proj); Zb_raw=s7c.build_rawmal_Z("breast",proj)
    log.info("  pretraining crDRP-rawmal LEAK-FREE ...")
    pre=s7b._train("crdrp",{},pip,Zp_raw,dgp,None,pc,pdd,y,n_epoch=60,lr=1e-3,
                   inner_val_frac=0.1,by_cells=True,init=None,freeze=False)
    rows.append(finetune_eval("crdrp",{},Zb_raw,None,pre,"crDRP-rawmal-leakfree"))

    # ---- crDRP-bulk (leak-free) for context ----
    bp=np.load(TP/"cell_bulk_shared.npy"); bb=np.load(TB/"cell_bulk_shared.npy")
    log.info("  pretraining crDRP-bulk LEAK-FREE ...")
    preb=s7b._train("bulk",{},pip,None,dgp,bp,pc,pdd,y,n_epoch=60,lr=1e-3,
                    inner_val_frac=0.1,by_cells=True,init=None,freeze=False)
    rows.append(finetune_eval("bulk",{},None,bb,preb,"crDRP-bulk-leakfree"))

    df=pd.DataFrame(rows)
    save_table(df,"tbl_5_leakfree_pretrain",subdir="tables",formats=("csv",),index=False)
    log.info("="*60); log.info("VERDICT")
    for _,r in df.iterrows():
        log.info(f"  {r['method']}: {r['perdrug_pearson_median']:.3f}")
    log.info("  reference: leaky rawmal 0.376 | bulk(7b) 0.291 | baseline GlobalXGB 0.30 (no pretrain)")
    log.info("Done.")


if __name__=="__main__":
    warnings.filterwarnings("ignore"); main()
