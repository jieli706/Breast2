#!/usr/bin/env python3
"""
06_train_baseline.py
====================
crDRP baseline benchmark (Figure 2, lower half). Classical drug-response
predictors on the breast main set, to be compared against crDRP later.

Inputs
  breast_response_long.parquet  (45 cell × 275 drug; AUC primary, log2_ic50 secondary)
  breast_expression.parquet     (45 × 19215 log2-TPM)
  drug_embeddings.parquet       (morgan2048_mordred, 3464-d)

Feature reduction
  cell : var-top-2000 genes → PCA → z-score. Fit ONLY on the training cells of
         each fold (no leakage). 45 cells caps PCA at <=n_train-1 (~35), so the
         requested 128-d is clipped; actual dim is reported.
  drug : 3464-d embedding → PCA 128-d, fit ONCE on all embedded drugs
         (unsupervised, response-independent → no leakage).

Models
  per-drug  ElasticNet / RandomForest(2000) / XGBoost(1000+early-stop)
            one model per drug, cell features → that drug's AUC across cells.
  global    single XGBoost on (cell ⊕ drug) features over all embedded-drug
            pairs (crDRP's direct comparator: same joint cell+drug input).

CV regimes (each reported separately, seed 7)
  pair-holdout : random 5-fold over cell×drug pairs
  drug-holdout : 5-fold GroupKFold over drugs (zero-shot new drug)
  cell-holdout : 5-fold GroupKFold over cells (new cell line)
  NB per-drug models cannot do drug-holdout (no model for an unseen drug) →
     reported only for the global model.

Outputs
  out/tables/tbl_2_baseline_metrics.csv    (method × CV regime × metric)
  out/figures/fig2_baseline_benchmark.{pdf,png}
  data/processed/baseline_oof_predictions.parquet  (all out-of-fold preds)
"""
from __future__ import annotations

import argparse
import logging
import sys
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GroupKFold
import xgboost as xgb

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT / "src"))
from io_utils import s3_upload, save_fig, save_table  # noqa: E402
from nature_style import NPG_PALETTE, setup_nature_style  # noqa: E402

SEED = 7
np.random.seed(SEED)

PROC = PROJ_ROOT / "data" / "processed"
LOGS = PROJ_ROOT / "out" / "logs"

N_CELL_PCA = 128       # capped to n_train-1 per fold
N_DRUG_PCA = 128
N_VAR_GENES = 2000
N_FOLDS = 5

OUT_TBL = PROJ_ROOT / "out" / "tables" / "tbl_2_baseline_metrics.csv"
OUT_OOF = PROC / "baseline_oof_predictions.parquet"


def setup_logger():
    LOGS.mkdir(parents=True, exist_ok=True)
    p = LOGS / f"06_train_baseline_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(p), logging.StreamHandler(sys.stdout)])
    for n in ("matplotlib", "fontTools", "PIL"):
        logging.getLogger(n).setLevel(logging.WARNING)
log = logging.getLogger("crDRP.step6")


# ============================================================
# Feature builders
# ============================================================
def fit_cell_transformer(expr_train: pd.DataFrame):
    """var-top-2000 → PCA → scaler, fit on training cells only.
    Returns (transform_fn, n_components_used)."""
    variances = expr_train.var(axis=0)
    top_genes = variances.sort_values(ascending=False).head(N_VAR_GENES).index
    Xtr = expr_train[top_genes].to_numpy(dtype=np.float64)
    n_comp = min(N_CELL_PCA, Xtr.shape[0] - 1, Xtr.shape[1])
    pca = PCA(n_components=n_comp, random_state=SEED).fit(Xtr)
    scaler = StandardScaler().fit(pca.transform(Xtr))

    def transform(expr: pd.DataFrame) -> np.ndarray:
        X = expr[top_genes].to_numpy(dtype=np.float64)
        return scaler.transform(pca.transform(X))
    return transform, n_comp, float(pca.explained_variance_ratio_.sum())


def build_drug_pca(embed: pd.DataFrame):
    """Global drug-embedding PCA (response-independent, fit once)."""
    X = np.stack(embed["embedding"].values).astype(np.float64)
    n_comp = min(N_DRUG_PCA, X.shape[0] - 1, X.shape[1])
    scaler0 = StandardScaler().fit(X)
    pca = PCA(n_components=n_comp, random_state=SEED).fit(scaler0.transform(X))
    Z = pca.transform(scaler0.transform(X))
    Z = StandardScaler().fit_transform(Z)
    evr = float(pca.explained_variance_ratio_.sum())
    drug_feat = {did: Z[i] for i, did in enumerate(embed["drug_id"].values)}
    return drug_feat, n_comp, evr


# ============================================================
# Metric helpers
# ============================================================
def _safe_corr(y_true, y_pred, kind):
    if len(y_true) < 3 or np.std(y_true) < 1e-9 or np.std(y_pred) < 1e-9:
        return np.nan
    f = pearsonr if kind == "pearson" else spearmanr
    return float(f(y_true, y_pred).statistic)

def ndcg_at_k(y_true, y_pred, k=10):
    """NDCG@k treating LOWER AUC (more sensitive) as more relevant.
    relevance = rank by -AUC (sensitive drugs rank high)."""
    n = len(y_true)
    if n < 2: return np.nan
    rel = (-np.asarray(y_true))  # higher = more sensitive
    rel = rel - rel.min()        # non-negative
    order_pred = np.argsort(-np.asarray(y_pred))[:k]   # NB pred is AUC; want lowest AUC top
    order_pred = np.argsort(np.asarray(y_pred))[:k]    # lowest predicted AUC first
    dcg = sum(rel[idx] / np.log2(i + 2) for i, idx in enumerate(order_pred))
    ideal = np.argsort(-rel)[:k]
    idcg = sum(rel[idx] / np.log2(i + 2) for i, idx in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else np.nan


def compute_metrics(df_pred: pd.DataFrame, method: str, regime: str) -> dict:
    """df_pred has columns: ModelID, drug_dpc, y_true, y_pred."""
    rows = {}
    # per-drug correlations
    pr, sp = [], []
    for d, g in df_pred.groupby("drug_dpc"):
        if g["y_true"].notna().sum() >= 3:
            pr.append(_safe_corr(g["y_true"].values, g["y_pred"].values, "pearson"))
            sp.append(_safe_corr(g["y_true"].values, g["y_pred"].values, "spearman"))
    pr = np.array([x for x in pr if not np.isnan(x)])
    sp = np.array([x for x in sp if not np.isnan(x)])
    # per-cell correlations + NDCG
    pc, ndcg = [], []
    for c, g in df_pred.groupby("ModelID"):
        if g["y_true"].notna().sum() >= 3:
            pc.append(_safe_corr(g["y_true"].values, g["y_pred"].values, "pearson"))
            ndcg.append(ndcg_at_k(g["y_true"].values, g["y_pred"].values, 10))
    pc = np.array([x for x in pc if not np.isnan(x)])
    ndcg = np.array([x for x in ndcg if not np.isnan(x)])
    rmse = float(np.sqrt(np.mean((df_pred["y_true"] - df_pred["y_pred"]) ** 2)))
    return {
        "method": method, "cv_regime": regime,
        "n_pairs": int(len(df_pred)),
        "n_drugs_eval": int(len(pr)),
        "perdrug_pearson_median": float(np.median(pr)) if len(pr) else np.nan,
        "perdrug_pearson_iqr": float(np.subtract(*np.percentile(pr, [75, 25]))) if len(pr) else np.nan,
        "perdrug_spearman_median": float(np.median(sp)) if len(sp) else np.nan,
        "percell_pearson_median": float(np.median(pc)) if len(pc) else np.nan,
        "ndcg10_median": float(np.median(ndcg)) if len(ndcg) else np.nan,
        "overall_rmse": rmse,
    }


# ============================================================
# Model fitters (return predictions on a test feature matrix)
# ============================================================
def fit_elasticnet(Xtr, ytr, Xte):
    m = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000, random_state=SEED)
    m.fit(Xtr, ytr); return m.predict(Xte)

def fit_rf(Xtr, ytr, Xte):
    m = RandomForestRegressor(n_estimators=2000, n_jobs=8, random_state=SEED,
                              max_features="sqrt")
    m.fit(Xtr, ytr); return m.predict(Xte)

def fit_xgb(Xtr, ytr, Xte, n_round=1000):
    dtr = xgb.DMatrix(Xtr, label=ytr)
    dte = xgb.DMatrix(Xte)
    # small validation split for early stop
    n = len(ytr)
    idx = np.arange(n); np.random.RandomState(SEED).shuffle(idx)
    cut = max(3, int(0.85 * n))
    tr_i, va_i = idx[:cut], idx[cut:]
    params = dict(max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8,
                  objective="reg:squarederror", eval_metric="rmse", seed=SEED,
                  nthread=8)
    if len(va_i) >= 2:
        dtr2 = xgb.DMatrix(Xtr[tr_i], label=ytr[tr_i])
        dva = xgb.DMatrix(Xtr[va_i], label=ytr[va_i])
        bst = xgb.train(params, dtr2, num_boost_round=n_round,
                        evals=[(dva, "val")], early_stopping_rounds=30,
                        verbose_eval=False)
    else:
        bst = xgb.train(params, dtr, num_boost_round=200, verbose_eval=False)
    return bst.predict(dte)

PERDRUG_MODELS = {"ElasticNet": fit_elasticnet, "RandomForest": fit_rf,
                  "XGBoost": fit_xgb}


# ============================================================
# CV split generators (return list of (train_pair_idx, test_pair_idx))
# ============================================================
def make_folds(pairs: pd.DataFrame, regime: str):
    idx = np.arange(len(pairs))
    if regime == "pair":
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        return list(kf.split(idx))
    elif regime == "drug":
        gkf = GroupKFold(n_splits=N_FOLDS)
        return list(gkf.split(idx, groups=pairs["drug_dpc"].values))
    elif regime == "cell":
        gkf = GroupKFold(n_splits=N_FOLDS)
        return list(gkf.split(idx, groups=pairs["ModelID"].values))
    raise ValueError(regime)


# ============================================================
def run_perdrug(pairs, expr, regime):
    """Per-drug models under pair/cell holdout. Returns {method: oof_df}."""
    folds = make_folds(pairs, regime)
    oof = {m: [] for m in PERDRUG_MODELS}
    cell_pca_dims = []
    for fi, (tr, te) in enumerate(folds):
        tr_pairs = pairs.iloc[tr]; te_pairs = pairs.iloc[te]
        train_cells = tr_pairs["ModelID"].unique()
        transform, ncomp, _ = fit_cell_transformer(expr.loc[train_cells])
        cell_pca_dims.append(ncomp)
        # transform all cells once
        all_cells = pairs["ModelID"].unique()
        cellfeat = pd.DataFrame(transform(expr.loc[all_cells]), index=all_cells)
        for mname, fn in PERDRUG_MODELS.items():
            preds = []
            for d, g_te in te_pairs.groupby("drug_dpc"):
                g_tr = tr_pairs[tr_pairs["drug_dpc"] == d]
                if len(g_tr) < 5:   # need a few training cells
                    continue
                Xtr = cellfeat.loc[g_tr["ModelID"]].to_numpy()
                ytr = g_tr["auc"].to_numpy()
                Xte = cellfeat.loc[g_te["ModelID"]].to_numpy()
                yhat = fn(Xtr, ytr, Xte)
                preds.append(pd.DataFrame({
                    "ModelID": g_te["ModelID"].values,
                    "drug_dpc": d, "y_true": g_te["auc"].values, "y_pred": yhat}))
            if preds: oof[mname].append(pd.concat(preds, ignore_index=True))
    log.info(f"    [{regime}] cell PCA dims per fold: {cell_pca_dims}")
    return {m: pd.concat(v, ignore_index=True) for m, v in oof.items() if v}


def run_global(pairs, expr, drug_feat, regime):
    """Global XGBoost on cell⊕drug features, all 3 regimes."""
    sub = pairs[pairs["drug_dpc"].map(lambda d: d in drug_feat)].reset_index(drop=True)
    if len(sub) == 0: return None
    folds = make_folds(sub, regime)
    oof = []
    for fi, (tr, te) in enumerate(folds):
        tr_pairs = sub.iloc[tr]; te_pairs = sub.iloc[te]
        train_cells = tr_pairs["ModelID"].unique()
        if len(train_cells) < 3: continue
        transform, _, _ = fit_cell_transformer(expr.loc[train_cells])
        all_cells = sub["ModelID"].unique()
        cellfeat = {c: transform(expr.loc[[c]])[0] for c in all_cells}
        def feats(pp):
            return np.vstack([np.concatenate([cellfeat[c], drug_feat[d]])
                              for c, d in zip(pp["ModelID"], pp["drug_dpc"])])
        Xtr = feats(tr_pairs); ytr = tr_pairs["auc"].to_numpy()
        Xte = feats(te_pairs)
        yhat = fit_xgb(Xtr, ytr, Xte)
        oof.append(pd.DataFrame({
            "ModelID": te_pairs["ModelID"].values,
            "drug_dpc": te_pairs["drug_dpc"].values,
            "y_true": te_pairs["auc"].values, "y_pred": yhat}))
    return pd.concat(oof, ignore_index=True) if oof else None


# ============================================================
def main(force: bool):
    setup_logger()
    log.info(f"crDRP Step 6 baseline benchmark; seed={SEED}")

    resp = pd.read_parquet(PROC / "breast_response_long.parquet")
    expr = pd.read_parquet(PROC / "breast_expression.parquet")
    embed = pd.read_parquet(PROC / "drug_embeddings.parquet")

    # Keep pairs with AUC + cell having expression
    pairs = resp.dropna(subset=["auc"]).copy()
    pairs = pairs[pairs["ModelID"].isin(expr.index)].reset_index(drop=True)
    log.info(f"  usable pairs: {len(pairs)} "
             f"({pairs['ModelID'].nunique()} cells × {pairs['drug_dpc'].nunique()} drugs)")

    # Global drug PCA
    drug_feat, ndrug_pca, drug_evr = build_drug_pca(embed)
    log.info(f"  drug PCA: {ndrug_pca}-d, explained var = {drug_evr:.3f}")
    n_emb = pairs["drug_dpc"].map(lambda d: d in drug_feat).sum()
    log.info(f"  pairs with drug embedding (for global model): {n_emb} "
             f"({pairs[pairs['drug_dpc'].map(lambda d: d in drug_feat)]['drug_dpc'].nunique()} drugs)")

    # Report cell PCA explained var (full-cohort, illustrative)
    _, ncell_full, cell_evr = fit_cell_transformer(expr)
    log.info(f"  cell PCA (full cohort): {ncell_full}-d, explained var = {cell_evr:.3f}")

    all_metrics, all_oof = [], []

    # per-drug models: pair + cell holdout
    for regime in ("pair", "cell"):
        log.info(f"  --- per-drug models, {regime}-holdout ---")
        res = run_perdrug(pairs, expr, regime)
        for mname, oof in res.items():
            oof["method"] = mname; oof["cv_regime"] = regime
            all_oof.append(oof)
            mt = compute_metrics(oof, mname, regime)
            all_metrics.append(mt)
            log.info(f"    {mname:12s} per-drug Pearson median = "
                     f"{mt['perdrug_pearson_median']:.3f}  RMSE={mt['overall_rmse']:.3f}")

    # global model: all 3 regimes
    for regime in ("pair", "drug", "cell"):
        log.info(f"  --- global XGBoost, {regime}-holdout ---")
        oof = run_global(pairs, expr, drug_feat, regime)
        if oof is None: continue
        oof["method"] = "GlobalXGB"; oof["cv_regime"] = regime
        all_oof.append(oof)
        mt = compute_metrics(oof, "GlobalXGB", regime)
        all_metrics.append(mt)
        log.info(f"    GlobalXGB per-drug Pearson median = "
                 f"{mt['perdrug_pearson_median']:.3f}  RMSE={mt['overall_rmse']:.3f}")

    # Save metrics + OOF
    tbl = pd.DataFrame(all_metrics)
    save_table(tbl, "tbl_2_baseline_metrics", subdir="tables",
               formats=("csv",), index=False)
    oof_all = pd.concat(all_oof, ignore_index=True)
    oof_all.to_parquet(OUT_OOF, index=False)
    s3_upload(OUT_OOF, s3_subpath=f"data/processed/{OUT_OOF.name}")
    log.info(f"  wrote {OUT_OOF} ({oof_all.shape})")

    draw_fig2(oof_all, tbl)

    # ---- report ----
    log.info("=" * 60)
    log.info("SUMMARY")
    for regime in ("pair", "drug", "cell"):
        sub = tbl[tbl["cv_regime"] == regime].sort_values(
            "perdrug_pearson_median", ascending=False)
        if len(sub):
            best = sub.iloc[0]
            log.info(f"  {regime}-holdout best: {best['method']} "
                     f"per-drug Pearson median = {best['perdrug_pearson_median']:.3f}")
    log.info("Done.")


def draw_fig2(oof_all, tbl):
    setup_nature_style()
    regime_names = {"pair": "pair-holdout", "drug": "drug-holdout", "cell": "cell-holdout"}
    methods = ["ElasticNet", "RandomForest", "XGBoost", "GlobalXGB"]
    mcolors = {m: NPG_PALETTE[i] for i, m in enumerate(methods)}

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.5))

    # (a) per-drug Pearson r boxplots across CV regimes × method
    ax = axes[0, 0]
    regimes = ["pair", "cell", "drug"]
    width = 0.2
    for mi, m in enumerate(methods):
        for ri, reg in enumerate(regimes):
            sub = oof_all[(oof_all["method"] == m) & (oof_all["cv_regime"] == reg)]
            if not len(sub): continue
            prs = []
            for d, g in sub.groupby("drug_dpc"):
                if g["y_true"].notna().sum() >= 3 and g["y_true"].std() > 1e-9:
                    prs.append(_safe_corr(g["y_true"].values, g["y_pred"].values, "pearson"))
            prs = [x for x in prs if not np.isnan(x)]
            if not prs: continue
            x = ri + (mi - 1.5) * width
            ax.boxplot(prs, positions=[x], widths=width * 0.9, patch_artist=True,
                       boxprops=dict(facecolor=mcolors[m], edgecolor="black", linewidth=0.3),
                       medianprops=dict(color="black", linewidth=0.5),
                       whiskerprops=dict(linewidth=0.3), capprops=dict(linewidth=0.3),
                       showfliers=False)
    ax.set_xticks(range(len(regimes)))
    ax.set_xticklabels([regime_names[r] for r in regimes], fontsize=7)
    ax.axhline(0, color="grey", linewidth=0.4, linestyle="--")
    ax.set_ylabel("per-drug Pearson r")
    ax.set_title("a  Baseline accuracy across CV regimes", loc="left", fontweight="bold", fontsize=8)
    handles = [plt.Rectangle((0,0),1,1,color=mcolors[m]) for m in methods]
    ax.legend(handles, methods, fontsize=6, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.18), frameon=False)

    # (b) best baseline pair-holdout predicted vs measured
    ax = axes[0, 1]
    pair_tbl = tbl[tbl["cv_regime"] == "pair"].sort_values("perdrug_pearson_median", ascending=False)
    best_m = pair_tbl.iloc[0]["method"] if len(pair_tbl) else "XGBoost"
    sub = oof_all[(oof_all["method"] == best_m) & (oof_all["cv_regime"] == "pair")]
    ax.scatter(sub["y_true"], sub["y_pred"], s=2, alpha=0.3, color=NPG_PALETTE[3],
               rasterized=True, edgecolors="none")
    lims = [min(sub["y_true"].min(), sub["y_pred"].min()),
            max(sub["y_true"].max(), sub["y_pred"].max())]
    ax.plot(lims, lims, "k--", linewidth=0.5)
    r = _safe_corr(sub["y_true"].values, sub["y_pred"].values, "pearson")
    rmse = np.sqrt(np.mean((sub["y_true"] - sub["y_pred"]) ** 2))
    ax.set_xlabel("measured AUC"); ax.set_ylabel("predicted AUC")
    ax.set_title(f"b  {best_m} pair-holdout\n(overall r={r:.3f}, RMSE={rmse:.3f})",
                 loc="left", fontweight="bold", fontsize=8)

    # (c) per-drug r histogram (best pair-holdout)
    ax = axes[1, 0]
    prs = []
    for d, g in sub.groupby("drug_dpc"):
        if g["y_true"].notna().sum() >= 3 and g["y_true"].std() > 1e-9:
            prs.append(_safe_corr(g["y_true"].values, g["y_pred"].values, "pearson"))
    prs = [x for x in prs if not np.isnan(x)]
    ax.hist(prs, bins=30, color=NPG_PALETTE[2], edgecolor="white", linewidth=0.4)
    ax.axvline(np.median(prs), color=NPG_PALETTE[0], linestyle="--", linewidth=0.8,
               label=f"median={np.median(prs):.2f}")
    ax.set_xlabel("per-drug Pearson r"); ax.set_ylabel("drugs")
    ax.set_title(f"c  Per-drug r distribution ({best_m}, pair)",
                 loc="left", fontweight="bold", fontsize=8)
    ax.legend(fontsize=6)

    # (d) drug-holdout vs pair-holdout per-drug r (global model)
    ax = axes[1, 1]
    def perdrug_r(method, regime):
        s = oof_all[(oof_all["method"] == method) & (oof_all["cv_regime"] == regime)]
        out = {}
        for d, g in s.groupby("drug_dpc"):
            if g["y_true"].notna().sum() >= 3 and g["y_true"].std() > 1e-9:
                out[d] = _safe_corr(g["y_true"].values, g["y_pred"].values, "pearson")
        return out
    rp = perdrug_r("GlobalXGB", "pair"); rd = perdrug_r("GlobalXGB", "drug")
    common = sorted(set(rp) & set(rd))
    if common:
        xp = [rp[d] for d in common]; yd = [rd[d] for d in common]
        ax.scatter(xp, yd, s=6, alpha=0.5, color=NPG_PALETTE[4], edgecolors="none")
        lims = [-0.6, 1.0]
        ax.plot(lims, lims, "k--", linewidth=0.5)
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel("per-drug r (pair-holdout)")
        ax.set_ylabel("per-drug r (drug-holdout)")
        med_drop = np.median(xp) - np.median(yd)
        ax.set_title(f"d  GlobalXGB zero-shot drop\n(median {np.median(xp):.2f}→{np.median(yd):.2f})",
                     loc="left", fontweight="bold", fontsize=8)
    else:
        ax.text(0.5, 0.5, "insufficient overlap", ha="center", transform=ax.transAxes)
        ax.set_title("d  zero-shot drop", loc="left", fontweight="bold", fontsize=8)

    fig.tight_layout()
    save_fig(fig, "fig2_baseline_benchmark", subdir="figures",
             formats=("pdf", "png"), close=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    main(p.parse_args().force)
