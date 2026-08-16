#!/usr/bin/env python3
"""Run crDRP-bulk at drug- and cell-holdout (it was previously only run at pair, as the
pair_ablation comparator). Needed so Fig 5h can show the additive-architecture full-vs-bulk
gap across all three CV regimes — matching the Transformer, with no fabricated bars.
Reuses 07b's exact folds / pretrain / train machinery. seed 7."""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
PROJ = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJ/"src"))
from io_utils import s3_upload  # noqa
_s = importlib.util.spec_from_file_location("ft", PROJ/"scripts"/"07b_finetune_breast.py")
ft = importlib.util.module_from_spec(_s); _s.loader.exec_module(ft)

PROC = PROJ/"data"/"processed"; TB = PROC/"crdrp_tensors"

def main():
    ft.build_shared_bulk()
    sub, folds = ft.build_folds()
    pi = np.load(TB/"cell_pi.npy"); Z = np.load(TB/"cell_Z.npy")
    dg = np.load(TB/"drug_feat.npy"); bulk = np.load(TB/"cell_bulk_shared.npy")
    tensors = (pi, Z, dg, bulk)
    oof_all = pd.read_parquet(PROC/"crdrp_oof_predictions.parquet")
    # full fine-tune strategy, matching the workhorse used elsewhere
    add = []
    for regime in ("drug", "cell"):
        # skip if already present
        have = ((oof_all.method == "crDRP-bulk") & (oof_all.cv_regime == regime)).any()
        if have:
            print(f"  crDRP-bulk/{regime} already present, skip"); continue
        oof = ft.run_variant("bulk", {}, "full", sub, folds, regime, tensors, use_pretrain=True)
        m = ft.metrics(oof, "crDRP-bulk", regime)
        oof["method"] = "crDRP-bulk"; oof["cv_regime"] = regime
        add.append(oof)
        print(f"  crDRP-bulk/{regime}: per-drug median={m['perdrug_pearson_median']:.4f}")
    if add:
        out = pd.concat([oof_all] + add, ignore_index=True)
        out.to_parquet(PROC/"crdrp_oof_predictions.parquet", index=False)
        s3_upload(PROC/"crdrp_oof_predictions.parquet", s3_subpath="data/processed/crdrp_oof_predictions.parquet")
        print(f"  appended {sum(len(a) for a in add)} rows -> crdrp_oof_predictions.parquet")
    else:
        print("  nothing to add")

if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    main()
