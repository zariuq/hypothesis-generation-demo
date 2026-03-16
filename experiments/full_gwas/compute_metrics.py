"""compute_metrics.py — Compute model metrics on labeled dataset with subset analysis.

Reports metrics on three subsets:
  - All matched loci
  - Candidate-covered: loci with >=1 positive in L2G candidate set
  - Ranking-evaluable: candidate-covered AND >=2 candidates (nontrivial ranking)

Also reports Tier 1 vs Tier 2 breakdown on the ranking-evaluable subset.
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def compute_auroc(labels, scores):
    """AUC-ROC via trapezoidal rule."""
    pairs = sorted(zip(scores, labels), reverse=True)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    tp = fp = 0
    auc = 0.0
    prev_fpr = prev_tpr = 0.0

    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            if pairs[j][1] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        fpr = fp / n_neg
        tpr = tp / n_pos
        auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2.0
        prev_fpr, prev_tpr = fpr, tpr
        i = j
    return auc


def compute_aucpr(labels, scores):
    """AUC-PR via trapezoidal rule."""
    pairs = sorted(zip(scores, labels), reverse=True)
    n_pos = sum(labels)
    if n_pos == 0:
        return float("nan")

    tp = fp = 0
    auc = 0.0
    prev_recall = 0.0
    prev_precision = 1.0

    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            if pairs[j][1] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        recall = tp / n_pos
        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        auc += (recall - prev_recall) * (precision + prev_precision) / 2.0
        prev_recall, prev_precision = recall, precision
        i = j
    return auc


def compute_per_locus_ranking(dataset, score_col):
    """Per-locus gene ranking: MRR, P@1. Skips loci with no positive."""
    mrr_sum = 0.0
    p_at_1_sum = 0
    n_loci = 0

    for _, group in dataset.groupby("studyLocusId"):
        if group["label"].sum() == 0:
            continue
        ranked = group.sort_values(score_col, ascending=False).reset_index(drop=True)
        for rank_idx, row in ranked.iterrows():
            if row["label"] == 1:
                mrr_sum += 1.0 / (rank_idx + 1)
                if rank_idx == 0:
                    p_at_1_sum += 1
                break
        n_loci += 1

    mrr = mrr_sum / n_loci if n_loci > 0 else 0.0
    p_at_1 = p_at_1_sum / n_loci if n_loci > 0 else 0.0
    return {"mrr": mrr, "p_at_1": p_at_1, "n_rankable_loci": n_loci}


def compute_fold_metrics(dataset, score_col):
    """Per-fold AUC-ROC, AUC-PR, MRR, P@1."""
    fold_metrics = {}
    for fold in sorted(dataset["fold"].unique()):
        fd = dataset[dataset["fold"] == fold]
        labels = fd["label"].tolist()
        scores = fd[score_col].tolist()

        auroc = compute_auroc(labels, scores)
        aucpr = compute_aucpr(labels, scores)
        ranking = compute_per_locus_ranking(fd, score_col)

        fold_metrics[int(fold)] = {
            "n_test": len(fd),
            "n_pos": sum(labels),
            "n_neg": len(labels) - sum(labels),
            "n_loci": int(fd["studyLocusId"].nunique()),
            "auroc": auroc,
            "aucpr": aucpr,
            "mrr": ranking["mrr"],
            "p_at_1": ranking["p_at_1"],
            "n_rankable_loci": ranking["n_rankable_loci"],
        }
    return fold_metrics


def aggregate_folds(fold_metrics):
    """Mean ± std across folds."""
    keys = ["auroc", "aucpr", "mrr", "p_at_1"]
    result = {}
    for key in keys:
        vals = [fold_metrics[f][key] for f in sorted(fold_metrics)
                if not np.isnan(fold_metrics[f][key])]
        result[f"mean_{key}"] = float(np.mean(vals)) if vals else float("nan")
        result[f"std_{key}"] = float(np.std(vals)) if vals else float("nan")
    return result


def compute_subset_metrics(dataset, score_col, subset_name, locus_set=None):
    """Compute metrics on a subset of loci."""
    if locus_set is not None:
        sub = dataset[dataset["studyLocusId"].isin(locus_set)]
    else:
        sub = dataset

    n_loci = sub["studyLocusId"].nunique()
    if n_loci == 0:
        return {"subset": subset_name, "n_loci": 0}

    fold_m = compute_fold_metrics(sub, score_col)
    agg = aggregate_folds(fold_m)

    return {
        "subset": subset_name,
        "n_loci": n_loci,
        "n_rows": len(sub),
        "n_positives": int(sub["label"].sum()),
        "n_negatives": int((sub["label"] == 0).sum()),
        "fold_metrics": fold_m,
        **agg,
    }


def classify_loci(dataset):
    """Classify loci into subsets based on candidate count and positive coverage."""
    locus = dataset.groupby("studyLocusId").agg(
        n_candidates=("geneId", "count"),
        n_positives=("label", "sum"),
        match_tier=("match_tier", "min"),
    ).reset_index()
    locus["has_positive"] = locus["n_positives"] > 0
    locus["ranking_evaluable"] = locus["has_positive"] & (locus["n_candidates"] >= 2)

    return {
        "all": set(locus["studyLocusId"]),
        "covered": set(locus[locus["has_positive"]]["studyLocusId"]),
        "evaluable": set(locus[locus["ranking_evaluable"]]["studyLocusId"]),
        "evaluable_tier1": set(locus[locus["ranking_evaluable"] & (locus["match_tier"] == 1)]["studyLocusId"]),
        "evaluable_tier2": set(locus[locus["ranking_evaluable"] & (locus["match_tier"] == 2)]["studyLocusId"]),
        "locus_info": locus,
    }


def print_table(metrics_list):
    """Pretty-print a comparison table."""
    print(f"\n  {'Subset':<30}  {'Loci':>6}  {'Pos':>6}  {'ROC':>12}  {'PR':>12}  {'MRR':>12}  {'P@1':>12}")
    print("  " + "-" * 98)
    for m in metrics_list:
        if m["n_loci"] == 0:
            continue
        print(f"  {m['subset']:<30}  {m['n_loci']:>6}  {m['n_positives']:>6}  "
              f"{m['mean_auroc']:>5.4f}±{m['std_auroc']:.3f}  "
              f"{m['mean_aucpr']:>5.4f}±{m['std_aucpr']:.3f}  "
              f"{m['mean_mrr']:>5.4f}±{m['std_mrr']:.3f}  "
              f"{m['mean_p_at_1']:>5.4f}±{m['std_p_at_1']:.3f}")


def main():
    dataset_path = os.path.join(_THIS_DIR, "labeled_dataset.parquet")
    dataset = pd.read_parquet(dataset_path)
    print(f"Loaded: {len(dataset)} rows, {dataset['studyLocusId'].nunique()} loci")

    score_col = "l2g_score"
    subsets = classify_loci(dataset)
    locus_info = subsets["locus_info"]

    # Coverage report
    print("\n=== Locus Classification ===")
    n_all = len(subsets["all"])
    n_cov = len(subsets["covered"])
    n_eval = len(subsets["evaluable"])
    n_no_pos = n_all - n_cov
    n_single = n_cov - n_eval
    print(f"  All matched:          {n_all}")
    print(f"  No positive candidate: {n_no_pos} ({100*n_no_pos/n_all:.1f}%)")
    print(f"  Candidate-covered:    {n_cov} ({100*n_cov/n_all:.1f}%)")
    print(f"  Single-candidate:     {n_single}")
    print(f"  Ranking-evaluable:    {n_eval} ({100*n_eval/n_all:.1f}%)")

    # Candidate count distribution
    print("\n=== Candidate Count Distribution ===")
    vc = locus_info["n_candidates"].value_counts().sort_index()
    for nc, count in vc.items():
        print(f"  {nc} candidates: {count} loci")

    # Multi-positive
    mp = locus_info[locus_info["n_positives"] > 1]
    print(f"\n  Multi-positive loci: {len(mp)}")

    # Compute metrics on all subsets
    print("\n=== Model A: L2G Baseline ===")
    metrics_all = compute_subset_metrics(dataset, score_col, "All matched", subsets["all"])
    metrics_cov = compute_subset_metrics(dataset, score_col, "Candidate-covered", subsets["covered"])
    metrics_eval = compute_subset_metrics(dataset, score_col, "Ranking-evaluable", subsets["evaluable"])
    metrics_t1 = compute_subset_metrics(dataset, score_col, "Evaluable Tier 1", subsets["evaluable_tier1"])
    metrics_t2 = compute_subset_metrics(dataset, score_col, "Evaluable Tier 2", subsets["evaluable_tier2"])

    all_metrics = [metrics_all, metrics_cov, metrics_eval, metrics_t1, metrics_t2]
    print_table(all_metrics)

    # Save
    out_dir = os.path.join(_THIS_DIR, "results", "model_a_l2g")
    os.makedirs(out_dir, exist_ok=True)

    output = {
        "model": "Model A (L2G)",
        "score_column": score_col,
        "subsets": {m["subset"]: m for m in all_metrics},
        "locus_classification": {
            "all_matched": n_all,
            "no_positive_candidate": n_no_pos,
            "candidate_covered": n_cov,
            "single_candidate": n_single,
            "ranking_evaluable": n_eval,
            "evaluable_tier1": len(subsets["evaluable_tier1"]),
            "evaluable_tier2": len(subsets["evaluable_tier2"]),
            "multi_positive": len(mp),
        },
        "candidate_distribution": vc.to_dict(),
        "primary_subset": "Ranking-evaluable",
        "build_date": datetime.now().isoformat(),
    }

    out_path = os.path.join(out_dir, "metrics.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
