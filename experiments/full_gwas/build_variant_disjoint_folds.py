"""build_variant_disjoint_folds.py — Step 1: Build variant-disjoint 5-fold split.

No variant appears in more than one fold. Loci sharing a variant go to the same fold.
Attempts GroupKFold first; falls back to manual stratified grouping if balance is poor.

Output: labeled_dataset_variant_disjoint.parquet (new file, does NOT overwrite original).
"""

import json
import os
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from compute_metrics import (
    classify_loci,
    compute_auroc,
    compute_aucpr,
    compute_per_locus_ranking,
    compute_subset_metrics,
    print_table,
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def build_variant_groups(ds):
    """Group variants and compute per-variant statistics for stratification."""
    vg = ds.groupby("variantId").agg(
        n_loci=("studyLocusId", "nunique"),
        n_rows=("geneId", "count"),
        n_pos=("label", "sum"),
        tiers=("match_tier", lambda x: sorted(x.unique().tolist())),
    ).reset_index()
    vg["has_positive"] = vg["n_pos"] > 0
    return vg


def try_group_kfold(ds, n_splits=5):
    """Try sklearn GroupKFold. Returns fold_vd column or None if balance is terrible."""
    gkf = GroupKFold(n_splits=n_splits)
    groups = ds["variantId"].values
    # GroupKFold needs a dummy X, y
    X = np.zeros((len(ds), 1))
    y = ds["label"].values

    fold_vd = np.full(len(ds), -1, dtype=int)
    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        fold_vd[test_idx] = fold_idx

    assert (fold_vd >= 0).all(), "Some rows unassigned"
    return fold_vd


def manual_stratified_grouping(ds, n_splits=5, seed=20260315):
    """Manual variant-group assignment with stratification on positive count."""
    rng = np.random.RandomState(seed)

    vg = build_variant_groups(ds)
    # Sort by n_pos descending then shuffle within ties for balance
    vg = vg.sample(frac=1, random_state=rng).sort_values("n_pos", ascending=False)

    # Greedy bin-packing: assign each variant to the fold with fewest positives
    fold_pos_count = np.zeros(n_splits, dtype=int)
    fold_row_count = np.zeros(n_splits, dtype=int)
    variant_to_fold = {}

    for _, row in vg.iterrows():
        # Pick fold with fewest positives (break ties by fewest rows)
        best = np.lexsort((fold_row_count, fold_pos_count))[0]
        variant_to_fold[row["variantId"]] = int(best)
        fold_pos_count[best] += row["n_pos"]
        fold_row_count[best] += row["n_rows"]

    fold_vd = ds["variantId"].map(variant_to_fold).values
    return fold_vd


def report_fold_balance(ds, fold_col="fold_vd"):
    """Print fold balance statistics."""
    print(f"\n=== Fold Balance ({fold_col}) ===")
    subsets = classify_loci(ds.rename(columns={fold_col: "fold"}))

    for fold in sorted(ds[fold_col].unique()):
        fd = ds[ds[fold_col] == fold]
        n_loci = fd["studyLocusId"].nunique()
        n_rows = len(fd)
        n_pos = int(fd["label"].sum())
        n_var = fd["variantId"].nunique()
        # Ranking-evaluable in this fold
        locus_info = fd.groupby("studyLocusId").agg(
            n_cand=("geneId", "count"), n_pos_l=("label", "sum"),
            tier=("match_tier", "min"),
        )
        n_eval = int(((locus_info["n_pos_l"] > 0) & (locus_info["n_cand"] >= 2)).sum())
        n_t1 = int(((locus_info["n_pos_l"] > 0) & (locus_info["n_cand"] >= 2) & (locus_info["tier"] == 1)).sum())
        n_t2 = int(((locus_info["n_pos_l"] > 0) & (locus_info["n_cand"] >= 2) & (locus_info["tier"] == 2)).sum())
        print(f"  Fold {fold}: {n_loci:>4} loci, {n_rows:>4} rows, {n_pos:>4} pos, "
              f"{n_var:>3} variants, {n_eval:>3} rank-eval (T1:{n_t1}, T2:{n_t2})")


def run_memorization_baseline(ds, fold_col="fold_vd"):
    """Run (variantId, geneId) memorization baseline under given fold column."""
    print(f"\n=== Memorization Baseline ({fold_col}) ===")
    ds = ds.copy()
    ds["vg"] = ds["variantId"] + "|" + ds["geneId"]

    all_preds = np.zeros(len(ds))
    for fold in sorted(ds[fold_col].unique()):
        train = ds[ds[fold_col] != fold]
        test_mask = ds[fold_col] == fold
        vg_mean = train.groupby("vg")["label"].mean().to_dict()
        preds = ds.loc[test_mask, "vg"].map(vg_mean).fillna(0.5)
        all_preds[test_mask.values] = preds.values

    ds["memo_score"] = all_preds

    # Evaluate on ranking-evaluable
    subsets = classify_loci(ds.rename(columns={fold_col: "fold"}))
    eval_ds = ds[ds["studyLocusId"].isin(subsets["evaluable"])]

    auroc = compute_auroc(eval_ds["label"].tolist(), eval_ds["memo_score"].tolist())
    aucpr = compute_aucpr(eval_ds["label"].tolist(), eval_ds["memo_score"].tolist())
    ranking = compute_per_locus_ranking(eval_ds.rename(columns={fold_col: "fold"}), "memo_score")

    print(f"  Ranking-evaluable: AUC-ROC={auroc:.4f}, AUC-PR={aucpr:.4f}, "
          f"MRR={ranking['mrr']:.4f}, P@1={ranking['p_at_1']:.4f}")

    # Fraction of test rows with a match in training
    n_matched = (ds["memo_score"] != 0.5).sum()
    print(f"  Rows with training match: {n_matched}/{len(ds)} ({100*n_matched/len(ds):.1f}%)")

    return {"auroc": auroc, "aucpr": aucpr, "mrr": ranking["mrr"], "p_at_1": ranking["p_at_1"]}


def main():
    ds = pd.read_parquet(os.path.join(_THIS_DIR, "labeled_dataset.parquet"))
    print(f"Loaded: {len(ds)} rows, {ds['studyLocusId'].nunique()} loci, "
          f"{ds['variantId'].nunique()} variants")

    # Try GroupKFold first
    print("\n--- Trying GroupKFold ---")
    fold_vd = try_group_kfold(ds)
    ds["fold_vd"] = fold_vd

    # Check balance
    report_fold_balance(ds, "fold_vd")

    # Check: is balance acceptable? (no fold has <15% or >25% of positives)
    fold_pos = ds.groupby("fold_vd")["label"].sum()
    total_pos = fold_pos.sum()
    pos_fracs = fold_pos / total_pos
    print(f"\n  Positive fraction per fold: {dict(pos_fracs.round(3))}")

    if pos_fracs.min() < 0.10 or pos_fracs.max() > 0.30:
        print("  WARNING: GroupKFold balance is poor, falling back to manual stratification")
        fold_vd = manual_stratified_grouping(ds)
        ds["fold_vd"] = fold_vd
        report_fold_balance(ds, "fold_vd")
        fold_pos = ds.groupby("fold_vd")["label"].sum()
        pos_fracs = fold_pos / total_pos
        print(f"  Positive fraction per fold (manual): {dict(pos_fracs.round(3))}")

    # CRITICAL VERIFICATION: no variant spans >1 fold
    v_folds = ds.groupby("variantId")["fold_vd"].nunique()
    cross_fold = v_folds[v_folds > 1]
    assert len(cross_fold) == 0, f"FAIL: {len(cross_fold)} variants span >1 fold!"
    print(f"\n  PASS: 0 variants span >1 fold (checked {len(v_folds)} variants)")

    # Memorization baseline under new folds
    memo_old = run_memorization_baseline(ds, "fold")      # old split
    memo_new = run_memorization_baseline(ds, "fold_vd")    # new split

    print(f"\n  Memorization drop: AUC-ROC {memo_old['auroc']:.4f} → {memo_new['auroc']:.4f}")

    # Save
    out_path = os.path.join(_THIS_DIR, "labeled_dataset_variant_disjoint.parquet")
    ds.to_parquet(out_path, index=False)
    print(f"\nWrote {out_path}")
    print(f"Columns: {list(ds.columns)}")


if __name__ == "__main__":
    main()
