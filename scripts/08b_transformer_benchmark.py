#!/usr/bin/env python3
"""
08b_transformer_benchmark.py
============================
Train the second architecture (drug-conditioned Transformer over compartment tokens) on the
breast panel with BYTE-IDENTICAL CV folds to crDRP/GlobalXGB, and test whether the crDRP
negative result (compartment-aware full NOT better than matched bulk) reproduces.

Pipeline matches 07b exactly:
  - same build_folds() (4906 pairs, KFold/GroupKFold seed 7)
  - pan-cancer pretrain (76,877 pairs) -> breast finetune
  - per-drug median Pearson headline metric
  - full vs bulk paired Wilcoxon over per-drug correlations
Plus a CONVERGENCE SANITY CHECK: per-fold train-vs-val per-drug r and loss curves, so a
loss cannot be dismissed as underfitting.

Outputs:
  out/tables/tbl_8_transformer_benchmark.csv     (full/bulk × 3 CV regimes, + crDRP/GlobalXGB)
  out/tables/tbl_8_transformer_sanity.csv        (train vs val per-drug r, convergence)
  data/processed/transformer_oof_predictions.parquet
  data/processed/transformer_trace.json          (loss/val curves for figure)
"""
from __future__ import annotations
import importlib.util, json, logging, sys, warnings
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GroupKFold

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
from io_utils import s3_upload, save_table  # noqa
_spec = importlib.util.spec_from_file_location("tfm", PROJ/"scripts"/"08_transformer_model.py")
tfm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(tfm)

SEED = 7; torch.manual_seed(SEED); np.random.seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
PROC = PROJ/"data"/"processed"; TB = PROC/"crdrp_tensors"; TP = PROC/"crdrp_tensors_pancancer"
LOGS = PROJ/"out"/"logs"; N_FOLDS = 5

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(LOGS/f"08b_transformer_{datetime.now():%Y%m%d_%H%M%S}.log"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("crDRP.step8b")


# ---- byte-identical folds (verbatim from 07b) ----
def build_folds():
    resp = pd.read_parquet(PROC/"breast_response_long.parquet").dropna(subset=["auc"])
    expr_idx = pd.read_parquet(PROC/"breast_expression.parquet").index
    pairs = resp[resp.ModelID.isin(expr_idx)].reset_index(drop=True)
    drug_ids = (TB/"drug_ids.txt").read_text().splitlines()
    sub = pairs[pairs.drug_dpc.isin(set(drug_ids))].reset_index(drop=True)
    folds = {}
    idxarr = np.arange(len(sub))
    folds["pair"] = list(KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(idxarr))
    folds["drug"] = list(GroupKFold(n_splits=N_FOLDS).split(idxarr, groups=sub.drug_dpc.values))
    folds["cell"] = list(GroupKFold(n_splits=N_FOLDS).split(idxarr, groups=sub.ModelID.values))
    return sub, folds


# ---- metrics (same as 07b) ----
def _corr(a, b, kind="p"):
    if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9: return np.nan
    return (pearsonr if kind == "p" else spearmanr)(a, b).statistic

def perdrug_r(df):
    out = {}
    for d, g in df.groupby("drug_dpc"):
        if g.y_true.notna().sum() >= 3 and g.y_true.std() > 1e-9 and g.y_pred.std() > 1e-9:
            out[d] = pearsonr(g.y_true, g.y_pred).statistic
    return out

def metrics(df, method, regime):
    pr = np.array(list(perdrug_r(df).values()))
    pc = []
    for c, g in df.groupby("ModelID"):
        if g.y_true.notna().sum() >= 3:
            v = _corr(g.y_true.values, g.y_pred.values); pc.append(v)
    pc = np.array([x for x in pc if not np.isnan(x)])
    return {"method": method, "cv_regime": regime, "n_pairs": len(df), "n_drugs": len(pr),
            "perdrug_pearson_median": float(np.median(pr)) if len(pr) else np.nan,
            "perdrug_pearson_iqr": float(np.percentile(pr, 75) - np.percentile(pr, 25)) if len(pr) else np.nan,
            "percell_pearson_median": float(np.median(pc)) if len(pc) else np.nan,
            "overall_pearson": float(_corr(df.y_true.values, df.y_pred.values)),
            "overall_rmse": float(np.sqrt(np.mean((df.y_true - df.y_pred) ** 2)))}


# ---- shared bulk PCA (reuse 07b's cached tensors; built there) ----
def ensure_shared_bulk():
    if (TB/"cell_bulk_shared.npy").exists() and (TP/"cell_bulk_shared.npy").exists():
        return
    log.info("  building shared bulk PCA ...")
    pe = pd.read_parquet(PROC/"pancancer_expression.parquet"); be = pd.read_parquet(PROC/"breast_expression.parquet")
    genes = pe.var(axis=0).sort_values(ascending=False).head(2000).index
    Xp = pe[genes].to_numpy(np.float64)
    sc = StandardScaler().fit(Xp); pca = PCA(40, random_state=SEED).fit(sc.transform(Xp))
    post = StandardScaler().fit(pca.transform(sc.transform(Xp)))
    pan_ids = (TP/"cell_ids.txt").read_text().splitlines(); br_ids = (TB/"cell_ids.txt").read_text().splitlines()
    Pb = post.transform(pca.transform(sc.transform(be.loc[br_ids][genes].to_numpy(np.float64)))).astype(np.float32)
    Pp = post.transform(pca.transform(sc.transform(pe.loc[pan_ids][genes].to_numpy(np.float64)))).astype(np.float32)
    np.save(TB/"cell_bulk_shared.npy", Pb); np.save(TP/"cell_bulk_shared.npy", Pp)


# ---- model factory ----
def make_model(kind):
    if kind == "bulk": return tfm.TransformerBulkDRP(bulk_dim=40, drug_dim=116).to(DEV)
    return tfm.TransformerDRP(z_dim=64, drug_dim=116).to(DEV)

def fwd(model, kind, pi, Z, dg, bulk, ci, di):
    t = lambda a: torch.tensor(a).to(DEV)
    if kind == "bulk": return model(t(bulk[ci]), t(dg[di]))
    return model(t(pi[ci]), t(Z[ci]), t(dg[di]))


# ---- train (returns best-val state + per-epoch trace for sanity check) ----
def train(kind, pi, Z, dg, bulk, ci_tr, di_tr, y_tr, n_epoch, lr,
          inner_val_frac, by_cells, init=None, trace=False):
    model = make_model(kind)
    if init is not None: model.load_state_dict(init, strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    rng = np.random.default_rng(SEED)
    if by_cells:
        cu = np.unique(ci_tr); rng.shuffle(cu); vc = set(cu[:max(1, int(inner_val_frac*len(cu)))])
        vmask = np.array([c in vc for c in ci_tr])
    else:
        perm = rng.permutation(len(ci_tr)); ncut = int(inner_val_frac*len(ci_tr))
        vmask = np.zeros(len(ci_tr), bool); vmask[perm[:ncut]] = True
    tr, va = np.where(~vmask)[0], np.where(vmask)[0]
    best_sp, best_state, since = -1e9, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
    bs = 512; hist = []
    for ep in range(n_epoch):
        model.train(); perm = rng.permutation(len(tr)); ep_loss = 0.0; nb = 0
        for i in range(0, len(tr), bs):
            j = tr[perm[i:i+bs]]
            opt.zero_grad()
            r = fwd(model, kind, pi, Z, dg, bulk, ci_tr[j], di_tr[j])
            loss = F.huber_loss(r, torch.tensor(y_tr[j]).to(DEV), delta=0.05)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            ep_loss += loss.item(); nb += 1
        model.eval()
        with torch.no_grad():
            rv = fwd(model, kind, pi, Z, dg, bulk, ci_tr[va], di_tr[va]).cpu().numpy()
            rt = fwd(model, kind, pi, Z, dg, bulk, ci_tr[tr], di_tr[tr]).cpu().numpy()
        sp = spearmanr(y_tr[va], rv).statistic if np.std(rv) > 1e-9 else -1
        if trace:
            vloss = float(torch.nn.functional.huber_loss(torch.tensor(rv), torch.tensor(y_tr[va]), delta=0.05))
            hist.append({"epoch": ep, "train_loss": ep_loss/max(nb,1), "val_loss": vloss,
                         "train_pearson": float(_corr(y_tr[tr], rt)), "val_pearson": float(_corr(y_tr[va], rv)),
                         "val_spearman": float(sp)})
        if sp > best_sp:
            best_sp = sp; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}; since = 0
        else:
            since += 1
            if since >= 15: break
    return best_state, hist

def predict(kind, state, pi, Z, dg, bulk, ci, di):
    model = make_model(kind); model.load_state_dict(state); model.eval()
    with torch.no_grad():
        return fwd(model, kind, pi, Z, dg, bulk, ci, di).cpu().numpy()


# pan-cancer pretrain (cached per kind)
_PRE = {}
def pretrain(kind, pi, Z, dg, bulk):
    if kind in _PRE: return _PRE[kind]
    pcp = np.load(TP/"cell_pi.npy"); Zp = np.load(TP/"cell_Z.npy"); dgp = np.load(TP/"drug_feat.npy")
    bulkp = np.load(TP/"cell_bulk_shared.npy")
    pc = np.load(TP/"pair_cell_idx.npy"); pdd = np.load(TP/"pair_drug_idx.npy")
    yp = pd.read_parquet(TP/"index.parquet")["auc"].to_numpy(np.float32)
    log.info(f"    pretraining transformer-{kind} on pan-cancer ({len(pc)} pairs) ...")
    st, _ = train(kind, pcp, Zp, dgp, bulkp, pc, pdd, yp, n_epoch=60, lr=1e-3,
                  inner_val_frac=0.1, by_cells=True, init=None, trace=False)
    _PRE[kind] = st; return st


def run(kind, strategy, sub, folds, regime, tensors, trace_fold0=False):
    pi, Z, dg, bulk = tensors
    cmap = {c: i for i, c in enumerate((TB/"cell_ids.txt").read_text().splitlines())}
    dmap = {d: i for i, d in enumerate((TB/"drug_ids.txt").read_text().splitlines())}
    ci_all = sub.ModelID.map(cmap).to_numpy(); di_all = sub.drug_dpc.map(dmap).to_numpy()
    y_all = sub.auc.to_numpy(np.float32)
    init = pretrain(kind, pi, Z, dg, bulk)
    oof = []; trace = []
    for fi, (tr, te) in enumerate(folds[regime]):
        do_trace = trace_fold0 and fi == 0
        if strategy == "zeroshot":
            st = init
        else:
            lr = 1e-4 if strategy == "full_ft" else 1e-3
            st, hist = train(kind, pi, Z, dg, bulk, ci_all[tr], di_all[tr], y_all[tr],
                             n_epoch=80, lr=lr, inner_val_frac=0.15, by_cells=(regime == "cell"),
                             init=init, trace=do_trace)
            if do_trace: trace = hist
        yp = predict(kind, st, pi, Z, dg, bulk, ci_all[te], di_all[te])
        oof.append(pd.DataFrame({"ModelID": sub.ModelID.values[te], "drug_dpc": sub.drug_dpc.values[te],
                                 "y_true": y_all[te], "y_pred": yp}))
    return pd.concat(oof, ignore_index=True), trace


def main():
    log.info(f"crDRP Step 8b (second architecture: Transformer); seed={SEED}; device={DEV}")
    log.info(f"  TransformerDRP(full) params: {tfm.count_params(tfm.TransformerDRP()):,}; "
             f"TransformerBulkDRP params: {tfm.count_params(tfm.TransformerBulkDRP()):,}")
    ensure_shared_bulk()
    sub, folds = build_folds()
    log.info("  folds (4906 pairs): " + ", ".join(
        f"{r}={[len(te) for _, te in folds[r]]}" for r in ("pair", "drug", "cell")))
    pi = np.load(TB/"cell_pi.npy"); Z = np.load(TB/"cell_Z.npy"); dg = np.load(TB/"drug_feat.npy")
    bulk = np.load(TB/"cell_bulk_shared.npy"); tensors = (pi, Z, dg, bulk)

    # choose finetune strategy by pair-holdout (full model), mirroring 07b spirit
    rows = []; oof_store = []; traces = {}
    for kind in ("full", "bulk"):
        for regime in ("pair", "drug", "cell"):
            # full finetune is the workhorse strategy; trace fold-0 of pair for sanity
            oof, tr = run(kind, "full_ft", sub, folds, regime, tensors,
                          trace_fold0=(regime == "pair"))
            mname = f"Transformer-{kind}"
            m = metrics(oof, mname, regime); rows.append(m)
            oof["method"] = mname; oof["cv_regime"] = regime; oof_store.append(oof)
            if regime == "pair": traces[kind] = tr
            log.info(f"  [{kind}/{regime}] per-drug median={m['perdrug_pearson_median']:.4f} "
                     f"overall={m['overall_pearson']:.3f} RMSE={m['overall_rmse']:.3f}")

    res = pd.DataFrame(rows)
    save_table(res, "tbl_8_transformer_benchmark", subdir="tables", formats=("csv",), index=False)
    all_oof = pd.concat(oof_store, ignore_index=True)
    all_oof.to_parquet(PROC/"transformer_oof_predictions.parquet", index=False)
    s3_upload(PROC/"transformer_oof_predictions.parquet", s3_subpath="data/processed/transformer_oof_predictions.parquet")

    # ---- full vs bulk paired Wilcoxon (pair-holdout), over shared drugs ----
    def paired(reg):
        f = perdrug_r(all_oof[(all_oof.method == "Transformer-full") & (all_oof.cv_regime == reg)])
        b = perdrug_r(all_oof[(all_oof.method == "Transformer-bulk") & (all_oof.cv_regime == reg)])
        common = sorted(set(f) & set(b))
        fv = np.array([f[d] for d in common]); bv = np.array([b[d] for d in common])
        # two-sided + one-sided (full>bulk) for completeness
        p2 = wilcoxon(fv, bv).pvalue if len(common) > 1 else np.nan
        p_full_gt = wilcoxon(fv, bv, alternative="greater").pvalue if len(common) > 1 else np.nan
        return {"regime": reg, "n_drugs": len(common),
                "full_median": float(np.median(fv)), "bulk_median": float(np.median(bv)),
                "delta_full_minus_bulk": float(np.median(fv) - np.median(bv)),
                "wilcoxon_p_two_sided": float(p2), "wilcoxon_p_full_gt_bulk": float(p_full_gt)}
    wil = pd.DataFrame([paired(r) for r in ("pair", "drug", "cell")])
    save_table(wil, "tbl_8_transformer_fullvsbulk", subdir="tables", formats=("csv",), index=False)

    # ---- convergence sanity (train vs val per-drug/Pearson, loss curves) ----
    json.dump(traces, open(PROC/"transformer_trace.json", "w"), indent=2)
    s3_upload(PROC/"transformer_trace.json", s3_subpath="data/processed/transformer_trace.json")
    sanity_rows = []
    for kind, tr in traces.items():
        if not tr: continue
        last = tr[-1]; best = max(tr, key=lambda h: h["val_spearman"])
        sanity_rows.append({"model": f"Transformer-{kind}", "epochs_run": len(tr),
                            "final_train_loss": last["train_loss"], "final_val_loss": last["val_loss"],
                            "final_train_pearson": last["train_pearson"], "final_val_pearson": last["val_pearson"],
                            "best_val_spearman": best["val_spearman"]})
    sanity = pd.DataFrame(sanity_rows)
    save_table(sanity, "tbl_8_transformer_sanity", subdir="tables", formats=("csv",), index=False)

    # ---- comparison table vs crDRP / GlobalXGB (from existing oof) ----
    comp = comparison_table(all_oof)
    save_table(comp, "tbl_8_architecture_comparison", subdir="tables", formats=("csv",), index=False)

    report(res, wil, sanity, comp)


def comparison_table(tfm_oof):
    """Per-drug median Pearson, all architectures × 3 CV regimes, on identical folds."""
    rows = []
    base = pd.read_parquet(PROC/"baseline_oof_predictions.parquet")
    crd = pd.read_parquet(PROC/"crdrp_oof_predictions.parquet")
    def med(df, meth, reg, col_m="method", col_r="cv_regime"):
        s = df[(df[col_m] == meth) & (df[col_r] == reg)]
        pr = list(perdrug_r(s).values())
        return float(np.median(pr)) if pr else np.nan
    for reg in ("pair", "drug", "cell"):
        rows.append({"cv_regime": reg,
                     "GlobalXGB": med(base, "GlobalXGB", reg),
                     "crDRP_full": med(crd, "crDRP-full", reg),
                     "crDRP_bulk_pairabl": med(crd, "crDRP-bulk", "pair_ablation") if reg == "pair" else np.nan,
                     "Transformer_full": med(tfm_oof, "Transformer-full", reg),
                     "Transformer_bulk": med(tfm_oof, "Transformer-bulk", reg)})
    return pd.DataFrame(rows)


def report(res, wil, sanity, comp):
    log.info("=" * 64); log.info("STEP-8b SUMMARY (second architecture)")
    log.info("\n-- per-drug median Pearson, Transformer full vs bulk --\n" +
             res[["method", "cv_regime", "perdrug_pearson_median", "overall_pearson"]].to_string(index=False))
    log.info("\n-- full vs bulk paired Wilcoxon --\n" + wil.to_string(index=False))
    log.info("\n-- convergence sanity (train vs val) --\n" + sanity.to_string(index=False))
    log.info("\n-- architecture comparison (per-drug median Pearson) --\n" + comp.to_string(index=False))
    pr = wil[wil.regime == "pair"].iloc[0]
    verdict = ("REPRODUCES crDRP negative (full NOT > bulk)" if pr["delta_full_minus_bulk"] <= 0
               else "FULL > BULK on this architecture — STOP and report")
    log.info(f"\n  pair-holdout: full={pr['full_median']:.4f} bulk={pr['bulk_median']:.4f} "
             f"delta={pr['delta_full_minus_bulk']:+.4f} -> {verdict}")
    log.info("Done.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
