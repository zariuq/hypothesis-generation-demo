"""run_v1_baselines.py — Phase 1A: Same-information baselines on v1 feature surface.

Seven models using ONLY existing coloc_score, e2g_score, vep_score from Model B.
Answers: "How much does learning help on the current 3-channel feature surface?"

All models evaluated on ranking-evaluable subset (1,097 loci, >=2 candidates, >=1 positive).
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from compute_metrics import (
    classify_loci,
    compute_subset_metrics,
    print_table,
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def load_scores():
    """Load Model B scores (already merged with labels and folds)."""
    path = os.path.join(_THIS_DIR, "results", "model_b_wm", "scores.parquet")
    df = pd.read_parquet(path)
    print(f"Loaded scores: {len(df)} rows, {df['studyLocusId'].nunique()} loci")
    return df


# ---------------------------------------------------------------------------
# Unsupervised baselines (no training)
# ---------------------------------------------------------------------------

def score_single_channel(df, channel):
    return df[channel].values


def score_max_channel(df):
    return np.maximum.reduce([
        df["coloc_score"].values,
        df["e2g_score"].values,
        df["vep_score"].values,
    ])


def score_sum_channel(df):
    return (df["coloc_score"].values
            + df["e2g_score"].values
            + df["vep_score"].values)


def score_mean_nonzero(df):
    coloc = df["coloc_score"].values
    e2g = df["e2g_score"].values
    vep = df["vep_score"].values
    total = coloc + e2g + vep
    count = (coloc > 0).astype(float) + (e2g > 0).astype(float) + (vep > 0).astype(float)
    # Avoid division by zero
    mean = np.where(count > 0, total / count, 0.0)
    return mean


# ---------------------------------------------------------------------------
# Supervised baseline (per-fold train/predict)
# ---------------------------------------------------------------------------

def score_logistic_v1(df):
    """LogisticRegression on [coloc_score, e2g_score, vep_score, has_coloc, has_e2g, has_vep]."""
    feature_cols = ["coloc_score", "e2g_score", "vep_score"]
    df = df.copy()
    df["has_coloc"] = (df["coloc_score"] > 0).astype(float)
    df["has_e2g"] = (df["e2g_score"] > 0).astype(float)
    df["has_vep"] = (df["vep_score"] > 0).astype(float)
    all_features = feature_cols + ["has_coloc", "has_e2g", "has_vep"]

    scores = np.zeros(len(df))
    folds = sorted(df["fold"].unique())

    for test_fold in folds:
        train_mask = df["fold"] != test_fold
        test_mask = df["fold"] == test_fold

        X_train = df.loc[train_mask, all_features].values
        y_train = df.loc[train_mask, "label"].values
        X_test = df.loc[test_mask, all_features].values

        lr = LogisticRegression(max_iter=1000, solver="lbfgs")
        lr.fit(X_train, y_train)
        probs = lr.predict_proba(X_test)[:, 1]
        scores[test_mask] = probs

    return scores


def main():
    df = load_scores()
    subsets = classify_loci(df)

    models = {
        "coloc_only": lambda d: score_single_channel(d, "coloc_score"),
        "e2g_only": lambda d: score_single_channel(d, "e2g_score"),
        "vep_only": lambda d: score_single_channel(d, "vep_score"),
        "max_channel": score_max_channel,
        "sum_channel": score_sum_channel,
        "mean_nonzero": score_mean_nonzero,
        "logistic_v1": score_logistic_v1,
    }

    all_results = {}

    for name, scorer in models.items():
        print(f"\n{'='*60}")
        print(f"  Model: {name}")
        print(f"{'='*60}")

        score_col = f"_score_{name}"
        df[score_col] = scorer(df)

        # Evaluate on all subsets
        metrics = [
            compute_subset_metrics(df, score_col, "All matched", subsets["all"]),
            compute_subset_metrics(df, score_col, "Candidate-covered", subsets["covered"]),
            compute_subset_metrics(df, score_col, "Ranking-evaluable", subsets["evaluable"]),
            compute_subset_metrics(df, score_col, "Evaluable Tier 1", subsets["evaluable_tier1"]),
            compute_subset_metrics(df, score_col, "Evaluable Tier 2", subsets["evaluable_tier2"]),
        ]
        print_table(metrics)

        all_results[name] = {m["subset"]: m for m in metrics}

    # Summary comparison table on ranking-evaluable
    print(f"\n{'='*60}")
    print("  SUMMARY: Ranking-Evaluable Subset")
    print(f"{'='*60}")
    print(f"\n  {'Model':<20}  {'ROC':>12}  {'PR':>12}  {'MRR':>12}  {'P@1':>12}")
    print("  " + "-" * 72)
    for name in models:
        m = all_results[name]["Ranking-evaluable"]
        print(f"  {name:<20}  "
              f"{m['mean_auroc']:>5.4f}\u00b1{m['std_auroc']:.3f}  "
              f"{m['mean_aucpr']:>5.4f}\u00b1{m['std_aucpr']:.3f}  "
              f"{m['mean_mrr']:>5.4f}\u00b1{m['std_mrr']:.3f}  "
              f"{m['mean_p_at_1']:>5.4f}\u00b1{m['std_p_at_1']:.3f}")

    # Also show Model A and B for context
    print("\n  --- Reference models ---")
    with open(os.path.join(_THIS_DIR, "results", "model_a_l2g", "metrics.json")) as f:
        ma = json.load(f)
    with open(os.path.join(_THIS_DIR, "results", "model_b_wm", "metrics.json")) as f:
        mb = json.load(f)

    for label, md in [("Model A (L2G)", ma), ("Model B (WM)", mb)]:
        re = md["subsets"]["Ranking-evaluable"]
        print(f"  {label:<20}  "
              f"{re['mean_auroc']:>5.4f}\u00b1{re['std_auroc']:.3f}  "
              f"{re['mean_aucpr']:>5.4f}\u00b1{re['std_aucpr']:.3f}  "
              f"{re['mean_mrr']:>5.4f}\u00b1{re['std_mrr']:.3f}  "
              f"{re['mean_p_at_1']:>5.4f}\u00b1{re['std_p_at_1']:.3f}")

    # Save
    out_dir = os.path.join(_THIS_DIR, "results", "model_v1_baselines")
    os.makedirs(out_dir, exist_ok=True)

    output = {
        "phase": "1A",
        "description": "Same-information baselines on v1 3-channel feature surface",
        "feature_surface": ["coloc_score", "e2g_score", "vep_score"],
        "models": {},
        "build_date": datetime.now().isoformat(),
    }

    for name in models:
        re = all_results[name]["Ranking-evaluable"]
        output["models"][name] = {
            "ranking_evaluable": re,
            "all_subsets": all_results[name],
        }

    out_path = os.path.join(out_dir, "metrics.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
