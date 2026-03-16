"""run_v2_baselines.py — Phase 2: Baseline ladder on WM-v2 feature table.

Six models on the richer 38-column WM-v2 evidence table.
Answers: "How much does richer information help? How much does flexible learning add?"
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from compute_metrics import (
    classify_loci,
    compute_subset_metrics,
    print_table,
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# Feature groups for different models
DISTANCE_FEATURES = [
    "dist_tss_log", "dist_foot_log", "dist_tss_nbh",
    "gene_count_lte_50k", "gene_count_lte_100k",
    "gene_count_lte_250k", "gene_count_lte_500k",
]

# All WM-v2 features (excluding identifiers, labels, and v1 aggregates)
ALL_V2_FEATURES = [
    # Distance + neighbourhood
    "dist_tss_log", "dist_foot_log", "dist_tss_nbh",
    "gene_count_lte_50k", "gene_count_lte_100k",
    "gene_count_lte_250k", "gene_count_lte_500k",
    # Credible-set confidence
    "credibleset_log10bf", "purity_mean_r2", "log_sample_size",
    "is_susie", "n_95cs_variants",
    # Coloc disaggregated
    "coloc_eqtl_h4", "coloc_pqtl_h4", "coloc_sqtl_h4", "coloc_n_qtl_types",
    # E2G disaggregated
    "e2g_max_score", "e2g_n_intervals", "e2g_datasource_count",
    # VEP disaggregated
    "vep_max_score", "vep_most_severe_score",
    # Tested-vs-missing
    "has_coloc", "has_e2g", "has_vep", "has_distance",
    "tested_no_coloc", "tested_no_e2g",
]

# Family-level summary features for additive/noisy-OR models
FAMILY_SUMMARIES = {
    "distance": "dist_tss_log",
    "coloc": "coloc_eqtl_h4",  # strongest single QTL type
    "e2g": "e2g_max_score",
    "vep": "vep_max_score",
    "credset": "credibleset_log10bf",
}


def load_features():
    path = os.path.join(_THIS_DIR, "results", "model_wm_v2", "features.parquet")
    df = pd.read_parquet(path)
    print(f"Loaded features: {len(df)} rows, {df.shape[1]} columns")
    return df


def impute_missing(df, features):
    """Impute NaN with column-specific defaults."""
    df = df.copy()
    for col in features:
        if col not in df.columns:
            df[col] = 0.0
            continue
        if df[col].isna().any():
            if col in ("dist_tss_log", "dist_foot_log"):
                # Missing distance = very far away
                df[col] = df[col].fillna(df[col].max())
            elif col == "dist_tss_nbh":
                # Missing = worst neighbourhood advantage
                df[col] = df[col].fillna(df[col].min())
            else:
                df[col] = df[col].fillna(0.0)
    return df


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def score_nearest_gene(df):
    """Rank by closest distance to TSS (lower dist = higher score)."""
    # Negate so that closer = higher score (compatible with sort descending)
    dist = df["dist_tss_log"].copy()
    dist = dist.fillna(dist.max())
    return -dist.values


def score_distance_only_lr(df):
    """LogisticRegression on distance + neighbourhood features only."""
    df_imp = impute_missing(df, DISTANCE_FEATURES)
    scores = np.zeros(len(df))
    for fold in sorted(df["fold"].unique()):
        train = df["fold"] != fold
        test = df["fold"] == fold
        X_tr = df_imp.loc[train, DISTANCE_FEATURES].values
        y_tr = df.loc[train, "label"].values
        X_te = df_imp.loc[test, DISTANCE_FEATURES].values
        lr = LogisticRegression(max_iter=1000, solver="lbfgs")
        lr.fit(X_tr, y_tr)
        scores[test] = lr.predict_proba(X_te)[:, 1]
    return scores


def score_additive_sum(df):
    """Rank-percentile-normalized sum across families."""
    df_imp = impute_missing(df, list(FAMILY_SUMMARIES.values()))
    # For each family, compute locus-level rank percentile
    score = np.zeros(len(df))
    for family, col in FAMILY_SUMMARIES.items():
        vals = df_imp[col].values.copy()
        if family == "distance":
            vals = -vals  # closer = higher
        # Global rank percentile
        from scipy.stats import rankdata
        ranked = rankdata(vals, method="average") / len(vals)
        score += ranked
    return score


def score_noisy_or_v2(df):
    """Noisy-OR over family-level top scores including distance."""
    df_imp = impute_missing(df, list(FAMILY_SUMMARIES.values()))
    scores = np.zeros(len(df))

    for idx in range(len(df)):
        channels = []
        # Distance: convert to [0,1] probability-like score
        dist_log = df_imp.iloc[idx]["dist_tss_log"]
        # Heuristic: P(causal | distance) = exp(-dist_log / scale)
        # With scale chosen so that dist_log=0 -> P=1, dist_log=15 -> P~0
        dist_prob = np.exp(-dist_log / 5.0)
        dist_prob = min(dist_prob, 0.99)
        if dist_prob > 0.01:
            channels.append(dist_prob)

        for family, col in FAMILY_SUMMARIES.items():
            if family == "distance":
                continue
            val = df_imp.iloc[idx][col]
            if val > 0:
                channels.append(min(val, 0.99))

        if channels:
            result = 1.0
            for p in channels:
                result *= (1.0 - p)
            scores[idx] = 1.0 - result

    return scores


def score_logistic_all_v2(df):
    """LogisticRegression on all WM-v2 features."""
    df_imp = impute_missing(df, ALL_V2_FEATURES)
    scores = np.zeros(len(df))
    for fold in sorted(df["fold"].unique()):
        train = df["fold"] != fold
        test = df["fold"] == fold
        X_tr = df_imp.loc[train, ALL_V2_FEATURES].values
        y_tr = df.loc[train, "label"].values
        X_te = df_imp.loc[test, ALL_V2_FEATURES].values
        lr = LogisticRegression(max_iter=1000, solver="lbfgs")
        lr.fit(X_tr, y_tr)
        scores[test] = lr.predict_proba(X_te)[:, 1]
    return scores


def score_xgboost_small(df):
    """Small XGBoost on all WM-v2 features."""
    df_imp = impute_missing(df, ALL_V2_FEATURES)
    scores = np.zeros(len(df))
    for fold in sorted(df["fold"].unique()):
        train = df["fold"] != fold
        test = df["fold"] == fold
        X_tr = df_imp.loc[train, ALL_V2_FEATURES].values
        y_tr = df.loc[train, "label"].values
        X_te = df_imp.loc[test, ALL_V2_FEATURES].values
        xgb = XGBClassifier(
            n_estimators=50, max_depth=3, learning_rate=0.1,
            use_label_encoder=False, eval_metric="logloss",
            verbosity=0,
        )
        xgb.fit(X_tr, y_tr)
        scores[test] = xgb.predict_proba(X_te)[:, 1]
    return scores


def main():
    df = load_features()
    subsets = classify_loci(df)

    models = {
        "nearest_gene": score_nearest_gene,
        "distance_only_lr": score_distance_only_lr,
        "additive_sum": score_additive_sum,
        "noisy_or_v2": score_noisy_or_v2,
        "logistic_all_v2": score_logistic_all_v2,
        "xgboost_small": score_xgboost_small,
    }

    all_results = {}

    for name, scorer in models.items():
        print(f"\n{'='*60}")
        print(f"  Model: {name}")
        print(f"{'='*60}")

        score_col = f"_score_{name}"
        df[score_col] = scorer(df)

        metrics = [
            compute_subset_metrics(df, score_col, "All matched", subsets["all"]),
            compute_subset_metrics(df, score_col, "Candidate-covered", subsets["covered"]),
            compute_subset_metrics(df, score_col, "Ranking-evaluable", subsets["evaluable"]),
            compute_subset_metrics(df, score_col, "Evaluable Tier 1", subsets["evaluable_tier1"]),
            compute_subset_metrics(df, score_col, "Evaluable Tier 2", subsets["evaluable_tier2"]),
        ]
        print_table(metrics)
        all_results[name] = {m["subset"]: m for m in metrics}

    # Summary comparison table
    print(f"\n{'='*60}")
    print("  SUMMARY: Ranking-Evaluable Subset")
    print(f"{'='*60}")
    print(f"\n  {'Model':<22}  {'ROC':>12}  {'PR':>12}  {'MRR':>12}  {'P@1':>12}")
    print("  " + "-" * 72)
    for name in models:
        m = all_results[name]["Ranking-evaluable"]
        print(f"  {name:<22}  "
              f"{m['mean_auroc']:>5.4f}\u00b1{m['std_auroc']:.3f}  "
              f"{m['mean_aucpr']:>5.4f}\u00b1{m['std_aucpr']:.3f}  "
              f"{m['mean_mrr']:>5.4f}\u00b1{m['std_mrr']:.3f}  "
              f"{m['mean_p_at_1']:>5.4f}\u00b1{m['std_p_at_1']:.3f}")

    # Reference models
    print("\n  --- Reference models ---")
    with open(os.path.join(_THIS_DIR, "results", "model_a_l2g", "metrics.json")) as f:
        ma = json.load(f)
    with open(os.path.join(_THIS_DIR, "results", "model_b_wm", "metrics.json")) as f:
        mb = json.load(f)
    with open(os.path.join(_THIS_DIR, "results", "model_v1_baselines", "metrics.json")) as f:
        mv1 = json.load(f)

    for label, md in [("Model A (L2G)", ma), ("Model B (WM v1)", mb)]:
        re = md["subsets"]["Ranking-evaluable"]
        print(f"  {label:<22}  "
              f"{re['mean_auroc']:>5.4f}\u00b1{re['std_auroc']:.3f}  "
              f"{re['mean_aucpr']:>5.4f}\u00b1{re['std_aucpr']:.3f}  "
              f"{re['mean_mrr']:>5.4f}\u00b1{re['std_mrr']:.3f}  "
              f"{re['mean_p_at_1']:>5.4f}\u00b1{re['std_p_at_1']:.3f}")

    # V1 logistic for comparison
    v1lr = mv1["models"]["logistic_v1"]["ranking_evaluable"]
    print(f"  {'logistic_v1 (3ch)':<22}  "
          f"{v1lr['mean_auroc']:>5.4f}\u00b1{v1lr['std_auroc']:.3f}  "
          f"{v1lr['mean_aucpr']:>5.4f}\u00b1{v1lr['std_aucpr']:.3f}  "
          f"{v1lr['mean_mrr']:>5.4f}\u00b1{v1lr['std_mrr']:.3f}  "
          f"{v1lr['mean_p_at_1']:>5.4f}\u00b1{v1lr['std_p_at_1']:.3f}")

    # Save
    out_dir = os.path.join(_THIS_DIR, "results", "model_v2_baselines")
    os.makedirs(out_dir, exist_ok=True)

    output = {
        "phase": "2",
        "description": "Baseline ladder on WM-v2 evidence table (38 features, 7 families)",
        "feature_count": len(ALL_V2_FEATURES),
        "models": {},
        "build_date": datetime.now().isoformat(),
    }
    for name in models:
        output["models"][name] = {
            "ranking_evaluable": all_results[name]["Ranking-evaluable"],
            "all_subsets": all_results[name],
        }

    out_path = os.path.join(out_dir, "metrics.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
