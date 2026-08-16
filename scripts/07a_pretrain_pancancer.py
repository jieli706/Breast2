#!/usr/bin/env python3
"""
07a_pretrain_pancancer.py
=========================
Pan-cancer pretrain of crDRP on real GDSC2 AUC (same task as finetune, just a
wider cell domain). Validates the model trains + generalizes before breast
finetune. Split is over CELLS (90/10) to mimic the cell-holdout regime.

Outputs:
  out/models/crdrp_pretrain.pt           (best-val checkpoint + config)
  out/figures/fig_s5_pretrain_curve.{pdf,png}
"""
from __future__ import annotations
import json, logging, sys
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import pearsonr, spearmanr

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src")); sys.path.insert(0, str(PROJ / "scripts"))
from io_utils import s3_upload, save_fig  # noqa
from nature_style import NPG_PALETTE, setup_nature_style  # noqa
import importlib.util
_spec = importlib.util.spec_from_file_location("crdrp", PROJ / "scripts" / "07_crdrp_model.py")
crdrp = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(crdrp)

SEED = 7
torch.manual_seed(SEED); np.random.seed(SEED)
TEN = PROC = PROJ / "data" / "processed" / "crdrp_tensors_pancancer"
MODELS = PROJ / "out" / "models"
LOGS = PROJ / "out" / "logs"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(LOGS / f"07a_pretrain_{datetime.now():%Y%m%d_%H%M%S}.log"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("crDRP.step7a")


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"crDRP pan-cancer pretrain; seed={SEED}; device={dev}")

    pi = np.load(TEN/"cell_pi.npy"); Z = np.load(TEN/"cell_Z.npy"); drug = np.load(TEN/"drug_feat.npy")
    pc = np.load(TEN/"pair_cell_idx.npy"); pd_ = np.load(TEN/"pair_drug_idx.npy")
    idx = pd.read_parquet(TEN/"index.parquet")
    y = idx["auc"].to_numpy(np.float32)
    log.info(f"  pairs {len(y)}; cells {pi.shape[0]} (w/ Z̃); drugs {drug.shape[0]}; "
             f"Z {Z.shape}; pi {pi.shape}; drug {drug.shape}")
    log.info(f"  AUC: mean {y.mean():.3f} std {y.std():.3f} range [{y.min():.2f},{y.max():.2f}]")

    # ---- split over cells that HAVE response (90/10) ----
    cells_with_resp = np.unique(pc)
    rng = np.random.default_rng(SEED); rng.shuffle(cells_with_resp)
    n_val = max(1, int(0.1 * len(cells_with_resp)))
    val_cells = set(cells_with_resp[:n_val].tolist())
    is_val = np.array([c in val_cells for c in pc])
    log.info(f"  cells with response: {len(cells_with_resp)}; "
             f"val cells {len(val_cells)}; train pairs {(~is_val).sum()}; val pairs {is_val.sum()}")

    def make_loader(mask, shuffle):
        t = lambda a: torch.tensor(a)
        ds = TensorDataset(t(pi[pc[mask]]), t(Z[pc[mask]]), t(drug[pd_[mask]]), t(y[mask]))
        return DataLoader(ds, batch_size=512, shuffle=shuffle, drop_last=False)
    tr = make_loader(~is_val, True); va = make_loader(is_val, False)

    model = crdrp.CrDRP(z_dim=Z.shape[2], drug_dim=drug.shape[1]).to(dev)
    log.info(f"  crDRP params: {crdrp.count_params(model):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)

    hist = {"epoch": [], "train_loss": [], "val_loss": [], "val_spearman": [], "val_pearson": []}
    best_sp, best_state, patience, since = -1e9, None, 20, 0
    for epoch in range(200):
        model.train(); tl = 0.0; nb = 0
        for bpi, bZ, bphi, by in tr:
            bpi, bZ, bphi, by = [x.to(dev) for x in (bpi, bZ, bphi, by)]
            opt.zero_grad()
            r, a, c = model(bpi, bZ, bphi)
            loss, _, _ = crdrp.crdrp_loss(r, by, a)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tl += loss.item(); nb += 1
        sched.step()
        # val
        model.eval(); vp, vy, vl, vnb = [], [], 0.0, 0
        with torch.no_grad():
            for bpi, bZ, bphi, by in va:
                bpi, bZ, bphi, by = [x.to(dev) for x in (bpi, bZ, bphi, by)]
                r, a, c = model(bpi, bZ, bphi)
                loss, _, _ = crdrp.crdrp_loss(r, by, a)
                vl += loss.item(); vnb += 1
                vp.append(r.cpu().numpy()); vy.append(by.cpu().numpy())
        vp = np.concatenate(vp); vy = np.concatenate(vy)
        sp = spearmanr(vy, vp).statistic; pr = pearsonr(vy, vp).statistic
        hist["epoch"].append(epoch); hist["train_loss"].append(tl/nb)
        hist["val_loss"].append(vl/vnb); hist["val_spearman"].append(sp); hist["val_pearson"].append(pr)
        if epoch % 10 == 0 or epoch < 5:
            log.info(f"  epoch {epoch:3d}  train {tl/nb:.4f}  val {vl/vnb:.4f}  "
                     f"val Spearman {sp:.3f}  Pearson {pr:.3f}")
        if sp > best_sp:
            best_sp = sp; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            since = 0
        else:
            since += 1
            if since >= patience:
                log.info(f"  early stop at epoch {epoch} (best val Spearman {best_sp:.3f})"); break

    # final val metrics from best
    model.load_state_dict(best_state); model.eval()
    vp, vy = [], []
    with torch.no_grad():
        for bpi, bZ, bphi, by in va:
            bpi, bZ, bphi = bpi.to(dev), bZ.to(dev), bphi.to(dev)
            r, _, _ = model(bpi, bZ, bphi); vp.append(r.cpu().numpy()); vy.append(by.numpy())
    vp = np.concatenate(vp); vy = np.concatenate(vy)
    rmse = float(np.sqrt(np.mean((vp - vy) ** 2)))
    final = {"val_pearson": float(pearsonr(vy, vp).statistic),
             "val_spearman": float(spearmanr(vy, vp).statistic),
             "val_rmse": rmse, "best_val_spearman": float(best_sp),
             "n_train_pairs": int((~is_val).sum()), "n_val_pairs": int(is_val.sum()),
             "n_val_cells": len(val_cells), "epochs_run": len(hist["epoch"])}
    log.info("=" * 60)
    log.info(f"  PRETRAIN val: Pearson {final['val_pearson']:.3f}  "
             f"Spearman {final['val_spearman']:.3f}  RMSE {final['val_rmse']:.3f}")

    ckpt = MODELS / "crdrp_pretrain.pt"
    torch.save({"state_dict": best_state,
                "config": {"z_dim": int(Z.shape[2]), "drug_dim": int(drug.shape[1])},
                "final": final, "history": hist, "seed": SEED}, ckpt)
    s3_upload(ckpt, s3_subpath=f"out/models/{ckpt.name}")
    log.info(f"  saved {ckpt}")

    # ---- curves ----
    setup_nature_style()
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    ax[0].plot(hist["epoch"], hist["train_loss"], color=NPG_PALETTE[3], label="train")
    ax[0].plot(hist["epoch"], hist["val_loss"], color=NPG_PALETTE[0], label="val")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss (Huber+L1)")
    ax[0].set_title("a  Pretrain loss", loc="left", fontweight="bold"); ax[0].legend(fontsize=7)
    ax[1].plot(hist["epoch"], hist["val_spearman"], color=NPG_PALETTE[2], label="Spearman")
    ax[1].plot(hist["epoch"], hist["val_pearson"], color=NPG_PALETTE[1], label="Pearson")
    ax[1].axhline(0.30, color="grey", ls="--", lw=0.6, label="baseline 0.30")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val correlation")
    ax[1].set_title("b  Pan-cancer val (over held-out cells)", loc="left", fontweight="bold")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, "fig_s5_pretrain_curve", subdir="figures", formats=("pdf","png"), close=True)
    log.info("Done.")


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    main()
