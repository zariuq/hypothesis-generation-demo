"""compute_model_b_metrics.py — Compute Model B (WM-unsupervised) metrics and compare with Model A.

Uses the same three-subset framework as Model A.
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

from compute_metrics import (
    classify_loci,
    compute_subset_metrics,
    print_table,
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    # Load labeled dataset + Model B scores
    dataset = pd.read_parquet(os.path.join(_THIS_DIR, "labeled_dataset.parquet"))
    scores = pd.read_parquet(os.path.join(_THIS_DIR, "results", "model_b_wm", "scores.parquet"))
    print(f"Dataset: {len(dataset)} rows, {dataset['studyLocusId'].nunique()} loci")
    print(f"Scores:  {len(scores)} rows")

    # Merge wm_score into dataset
    dataset = dataset.merge(
        scores[["studyLocusId", "geneId", "wm_score", "coloc_score", "e2g_score", "vep_score", "n_channels"]],
        on=["studyLocusId", "geneId"],
        how="left",
    )
    dataset["wm_score"] = dataset["wm_score"].fillna(0.0)

    subsets = classify_loci(dataset)
    locus_info = subsets["locus_info"]

    # Model B metrics
    print("\n=== Model B: WM-Unsupervised ===")
    metrics_b = [
        compute_subset_metrics(dataset, "wm_score", "All matched", subsets["all"]),
        compute_subset_metrics(dataset, "wm_score", "Candidate-covered", subsets["covered"]),
        compute_subset_metrics(dataset, "wm_score", "Ranking-evaluable", subsets["evaluable"]),
        compute_subset_metrics(dataset, "wm_score", "Evaluable Tier 1", subsets["evaluable_tier1"]),
        compute_subset_metrics(dataset, "wm_score", "Evaluable Tier 2", subsets["evaluable_tier2"]),
    ]
    print_table(metrics_b)

    # Model A metrics for comparison
    print("\n=== Model A: L2G Baseline (for comparison) ===")
    metrics_a = [
        compute_subset_metrics(dataset, "l2g_score", "All matched", subsets["all"]),
        compute_subset_metrics(dataset, "l2g_score", "Candidate-covered", subsets["covered"]),
        compute_subset_metrics(dataset, "l2g_score", "Ranking-evaluable", subsets["evaluable"]),
        compute_subset_metrics(dataset, "l2g_score", "Evaluable Tier 1", subsets["evaluable_tier1"]),
        compute_subset_metrics(dataset, "l2g_score", "Evaluable Tier 2", subsets["evaluable_tier2"]),
    ]
    print_table(metrics_a)

    # Head-to-head on ranking-evaluable subset
    eval_loci = subsets["evaluable"]
    eval_ds = dataset[dataset["studyLocusId"].isin(eval_loci)]
    print(f"\n=== Head-to-Head: Ranking-Evaluable ({len(eval_loci)} loci) ===")

    a_wins = b_wins = ties = 0
    for slid, group in eval_ds.groupby("studyLocusId"):
        if group["label"].sum() == 0:
            continue
        ranked_a = group.sort_values("l2g_score", ascending=False).reset_index(drop=True)
        ranked_b = group.sort_values("wm_score", ascending=False).reset_index(drop=True)
        # Find rank of first positive
        rank_a = rank_b = len(group)
        for idx, row in ranked_a.iterrows():
            if row["label"] == 1:
                rank_a = idx
                break
        for idx, row in ranked_b.iterrows():
            if row["label"] == 1:
                rank_b = idx
                break
        if rank_a < rank_b:
            a_wins += 1
        elif rank_b < rank_a:
            b_wins += 1
        else:
            ties += 1

    total = a_wins + b_wins + ties
    print(f"  Model A wins: {a_wins} ({100*a_wins/total:.1f}%)")
    print(f"  Model B wins: {b_wins} ({100*b_wins/total:.1f}%)")
    print(f"  Ties:         {ties} ({100*ties/total:.1f}%)")

    # Channel contribution analysis
    print("\n=== Channel Contribution (all rows) ===")
    for ch in ["coloc_score", "e2g_score", "vep_score"]:
        has_ch = dataset[dataset[ch] > 0]
        n_rows = len(has_ch)
        n_loci = has_ch["studyLocusId"].nunique()
        print(f"  {ch}: {n_rows} rows ({100*n_rows/len(dataset):.1f}%), {n_loci} loci")

    has_any = dataset[dataset["n_channels"] > 0]
    print(f"  Any channel: {len(has_any)} rows ({100*len(has_any)/len(dataset):.1f}%), {has_any['studyLocusId'].nunique()} loci")

    # Save
    out_dir = os.path.join(_THIS_DIR, "results", "model_b_wm")
    output = {
        "model": "Model B (WM-unsupervised)",
        "score_column": "wm_score",
        "channels": ["colocalisation", "e2g", "variantEffect"],
        "fusion": "noisy-OR",
        "subsets": {m["subset"]: m for m in metrics_b},
        "head_to_head_ranking_evaluable": {
            "model_a_wins": a_wins,
            "model_b_wins": b_wins,
            "ties": ties,
        },
        "build_date": datetime.now().isoformat(),
    }

    out_path = os.path.join(out_dir, "metrics.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
