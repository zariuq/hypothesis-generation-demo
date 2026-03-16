"""run_full_ladder_vd.py — Step 2: Full model ladder under variant-disjoint folds.

All models re-evaluated on fold_vd from labeled_dataset_variant_disjoint.parquet.
Supervised models use fold-local preprocessing (imputation, scaling).
Output: results_variant_disjoint/
"""

import json
import math
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from compute_metrics import (
    classify_loci,
    compute_auroc,
    compute_aucpr,
    compute_per_locus_ranking,
    compute_subset_metrics,
    print_table,
    compute_fold_metrics,
    aggregate_folds,
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_OUT_DIR = os.path.join(_THIS_DIR, "results_variant_disjoint")

# Feature lists (same as before)
ALL_V2_FEATURES = [
    "dist_tss_log", "dist_foot_log", "dist_tss_nbh",
    "gene_count_lte_50k", "gene_count_lte_100k",
    "gene_count_lte_250k", "gene_count_lte_500k",
    "credibleset_log10bf", "purity_mean_r2", "log_sample_size",
    "is_susie", "n_95cs_variants",
    "coloc_eqtl_h4", "coloc_pqtl_h4", "coloc_sqtl_h4", "coloc_n_qtl_types",
    "e2g_max_score", "e2g_n_intervals", "e2g_datasource_count",
    "vep_max_score", "vep_most_severe_score",
    "has_coloc", "has_e2g", "has_vep", "has_distance",
    "tested_no_coloc", "tested_no_e2g",
]

DISTANCE_FEATURES = [
    "dist_tss_log", "dist_foot_log", "dist_tss_nbh",
    "gene_count_lte_50k", "gene_count_lte_100k",
    "gene_count_lte_250k", "gene_count_lte_500k",
]

FAMILY_SUMMARY_COLS = [
    "dist_tss_log", "dist_tss_nbh", "credibleset_log10bf",
    "coloc_eqtl_h4", "e2g_max_score", "vep_most_severe_score",
    "_evidence_breadth",
]

STACKER_COLS = [
    "l2g_score", "_neg_dist_tss_log", "dist_tss_nbh",
    "credibleset_log10bf", "coloc_eqtl_h4", "e2g_max_score",
    "vep_most_severe_score", "_evidence_breadth",
]

# Imputation defaults (will be overridden by fold-local values for supervised)
IMPUTE_MAX = {"dist_tss_log", "dist_foot_log"}
IMPUTE_MIN = {"dist_tss_nbh"}


def load_data():
    """Load features + variant-disjoint folds."""
    vd = pd.read_parquet(os.path.join(_THIS_DIR, "labeled_dataset_variant_disjoint.parquet"))
    features = pd.read_parquet(os.path.join(_THIS_DIR, "results", "model_wm_v2", "features.parquet"))
    scores_v1 = pd.read_parquet(os.path.join(_THIS_DIR, "results", "model_b_wm", "scores.parquet"))

    # Merge fold_vd into features
    features = features.merge(
        vd[["studyLocusId", "geneId", "fold_vd"]],
        on=["studyLocusId", "geneId"], how="left",
    )
    # Also ensure v1 scores have fold_vd
    scores_v1 = scores_v1.merge(
        vd[["studyLocusId", "geneId", "fold_vd"]],
        on=["studyLocusId", "geneId"], how="left",
    )

    # Add derived columns
    features["_evidence_breadth"] = (
        features["has_coloc"].astype(float) + features["has_e2g"].astype(float)
        + features["has_vep"].astype(float) + features["has_distance"].astype(float)
    )
    features["_neg_dist_tss_log"] = -features["dist_tss_log"].fillna(features["dist_tss_log"].max())

    print(f"Features: {features.shape}, V1 scores: {scores_v1.shape}")
    return features, scores_v1


def impute_fold_local(df_train, df_test, features):
    """Impute missing values using training-fold statistics only."""
    df_train = df_train.copy()
    df_test = df_test.copy()
    for col in features:
        if col not in df_train.columns:
            df_train[col] = 0.0
            df_test[col] = 0.0
            continue
        if col in IMPUTE_MAX:
            fill_val = df_train[col].max()
        elif col in IMPUTE_MIN:
            fill_val = df_train[col].min()
        else:
            fill_val = 0.0
        df_train[col] = df_train[col].fillna(fill_val)
        df_test[col] = df_test[col].fillna(fill_val)
    return df_train, df_test


def run_unsupervised(df, score_col, name):
    """Evaluate a pre-computed score column."""
    return df[score_col].values


def run_per_fold_model(df, features, model_factory, fold_col="fold_vd", scale=False):
    """Train/predict per fold with fold-local imputation and optional scaling."""
    scores = np.zeros(len(df))
    all_weights = []

    for fold in sorted(df[fold_col].unique()):
        train_mask = df[fold_col] != fold
        test_mask = df[fold_col] == fold

        df_tr, df_te = impute_fold_local(
            df.loc[train_mask], df.loc[test_mask], features
        )
        X_tr = df_tr[features].values
        y_tr = df_tr["label"].values
        X_te = df_te[features].values

        if scale:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)

        model = model_factory()
        model.fit(X_tr, y_tr)
        probs = model.predict_proba(X_te)[:, 1]
        scores[test_mask] = probs

        if hasattr(model, "coef_"):
            all_weights.append(model.coef_[0].tolist())

    return scores, all_weights


def compute_brier(y_true, y_prob):
    return float(np.mean((np.array(y_prob) - np.array(y_true)) ** 2))


def evaluate_model(df, score_col, name, subsets, fold_col="fold_vd"):
    """Evaluate on all subsets, return metrics dict."""
    # Drop old fold, rename fold_vd to fold for compute_metrics compatibility
    df_eval = df.drop(columns=["fold"], errors="ignore").rename(columns={fold_col: "fold"})
    metrics = {}
    for subset_name, locus_set in [
        ("Ranking-evaluable", subsets["evaluable"]),
        ("Evaluable Tier 1", subsets["evaluable_tier1"]),
        ("Evaluable Tier 2", subsets["evaluable_tier2"]),
        ("All matched", subsets["all"]),
    ]:
        m = compute_subset_metrics(df_eval, score_col, subset_name, locus_set)
        metrics[subset_name] = m
    return metrics


def main():
    os.makedirs(_OUT_DIR, exist_ok=True)
    features, scores_v1 = load_data()

    # Build subsets using fold_vd
    df_for_subsets = features.drop(columns=["fold"], errors="ignore").rename(columns={"fold_vd": "fold"})
    subsets = classify_loci(df_for_subsets)

    n_eval = len(subsets["evaluable"])
    n_t1 = len(subsets["evaluable_tier1"])
    n_t2 = len(subsets["evaluable_tier2"])
    print(f"\nRanking-evaluable: {n_eval} loci (T1: {n_t1}, T2: {n_t2})")

    all_results = {}

    # ---------------------------------------------------------------
    # UNSUPERVISED / FIXED-SCORE MODELS
    # ---------------------------------------------------------------

    # Model A: L2G
    features["_l2g"] = features["l2g_score"]
    all_results["Model A (L2G)"] = evaluate_model(features, "_l2g", "L2G", subsets)

    # V1 scores (from scores_v1)
    for ch in ["coloc_score", "e2g_score", "vep_score"]:
        features[f"_v1_{ch}"] = scores_v1[ch].values
    features["_v1_wm"] = scores_v1["wm_score"].values
    features["_v1_max"] = np.maximum.reduce([
        features["_v1_coloc_score"].values,
        features["_v1_e2g_score"].values,
        features["_v1_vep_score"].values,
    ])
    features["_v1_sum"] = (features["_v1_coloc_score"]
                           + features["_v1_e2g_score"]
                           + features["_v1_vep_score"])

    for name, col in [
        ("coloc_only", "_v1_coloc_score"),
        ("e2g_only", "_v1_e2g_score"),
        ("vep_only", "_v1_vep_score"),
        ("max_channel", "_v1_max"),
        ("sum_channel", "_v1_sum"),
        ("Model B (noisy-OR)", "_v1_wm"),
    ]:
        all_results[name] = evaluate_model(features, col, name, subsets)

    # Nearest gene (unsupervised)
    features["_nearest"] = -features["dist_tss_log"].fillna(features["dist_tss_log"].max())
    all_results["nearest_gene"] = evaluate_model(features, "_nearest", "nearest_gene", subsets)

    # Noisy-OR v2 (unsupervised)
    nor_scores = np.zeros(len(features))
    for idx in range(len(features)):
        channels = []
        dist_log = features.iloc[idx]["dist_tss_log"]
        if not np.isnan(dist_log):
            dp = min(np.exp(-dist_log / 5.0), 0.99)
            if dp > 0.01:
                channels.append(dp)
        for col in ["coloc_eqtl_h4", "e2g_max_score", "vep_max_score"]:
            v = features.iloc[idx][col]
            if v > 0:
                channels.append(min(v, 0.99))
        if channels:
            r = 1.0
            for p in channels:
                r *= (1 - p)
            nor_scores[idx] = 1 - r
    features["_nor_v2"] = nor_scores
    all_results["noisy_or_v2"] = evaluate_model(features, "_nor_v2", "noisy_or_v2", subsets)

    # Additive sum (unsupervised, rank-percentile)
    from scipy.stats import rankdata
    add_score = np.zeros(len(features))
    for col in ["coloc_eqtl_h4", "e2g_max_score", "vep_max_score", "credibleset_log10bf"]:
        vals = features[col].fillna(0).values
        add_score += rankdata(vals, method="average") / len(vals)
    dist_vals = features["dist_tss_log"].fillna(features["dist_tss_log"].max()).values
    add_score += rankdata(-dist_vals, method="average") / len(dist_vals)
    features["_add_sum"] = add_score
    all_results["additive_sum"] = evaluate_model(features, "_add_sum", "additive_sum", subsets)

    # ---------------------------------------------------------------
    # SUPERVISED MODELS (fold-local preprocessing)
    # ---------------------------------------------------------------

    # Logistic v1 (3 channels)
    v1_feats = ["_v1_coloc_score", "_v1_e2g_score", "_v1_vep_score"]
    features["_has_c"] = (features["_v1_coloc_score"] > 0).astype(float)
    features["_has_e"] = (features["_v1_e2g_score"] > 0).astype(float)
    features["_has_v"] = (features["_v1_vep_score"] > 0).astype(float)
    v1_all = v1_feats + ["_has_c", "_has_e", "_has_v"]
    scores, _ = run_per_fold_model(
        features, v1_all,
        lambda: LogisticRegression(max_iter=1000, solver="lbfgs"),
    )
    features["_lr_v1"] = scores
    all_results["logistic_v1"] = evaluate_model(features, "_lr_v1", "logistic_v1", subsets)

    # Distance-only LR
    scores, _ = run_per_fold_model(
        features, DISTANCE_FEATURES,
        lambda: LogisticRegression(max_iter=1000, solver="lbfgs"),
    )
    features["_lr_dist"] = scores
    all_results["distance_only_lr"] = evaluate_model(features, "_lr_dist", "distance_only_lr", subsets)

    # Logistic all v2
    scores, _ = run_per_fold_model(
        features, ALL_V2_FEATURES,
        lambda: LogisticRegression(max_iter=2000, solver="saga"),
        scale=True,
    )
    features["_lr_v2"] = scores
    all_results["logistic_all_v2"] = evaluate_model(features, "_lr_v2", "logistic_all_v2", subsets)

    # XGBoost small
    scores, _ = run_per_fold_model(
        features, ALL_V2_FEATURES,
        lambda: XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1,
                              random_state=42, use_label_encoder=False,
                              eval_metric="logloss", verbosity=0),
    )
    features["_xgb_v2"] = scores
    all_results["xgboost_small"] = evaluate_model(features, "_xgb_v2", "xgboost_small", subsets)

    # Additive WM (7 family summaries, L1 logistic)
    scores, wm_weights = run_per_fold_model(
        features, FAMILY_SUMMARY_COLS,
        lambda: LogisticRegression(max_iter=2000, solver="saga", l1_ratio=1.0, penalty="elasticnet"),
        scale=True,
    )
    features["_add_wm"] = scores
    all_results["additive_wm"] = evaluate_model(features, "_add_wm", "additive_wm", subsets)

    # LR stacker (L2G + WM families)
    scores, stacker_w = run_per_fold_model(
        features, STACKER_COLS,
        lambda: LogisticRegression(max_iter=2000, solver="saga", l1_ratio=1.0, penalty="elasticnet"),
        scale=True,
    )
    features["_lr_stack"] = scores
    all_results["stacker_lr"] = evaluate_model(features, "_lr_stack", "stacker_lr", subsets)

    # XGB stacker
    scores, _ = run_per_fold_model(
        features, STACKER_COLS,
        lambda: XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1,
                              random_state=42, use_label_encoder=False,
                              eval_metric="logloss", verbosity=0),
        scale=True,
    )
    features["_xgb_stack"] = scores
    all_results["stacker_xgb"] = evaluate_model(features, "_xgb_stack", "stacker_xgb", subsets)

    # Memorization baseline
    features["vg"] = features["variantId"] + "|" + features["geneId"]
    memo_scores = np.zeros(len(features))
    for fold in sorted(features["fold_vd"].unique()):
        train = features[features["fold_vd"] != fold]
        test_mask = features["fold_vd"] == fold
        vg_mean = train.groupby("vg")["label"].mean().to_dict()
        preds = features.loc[test_mask, "vg"].map(vg_mean).fillna(0.5)
        memo_scores[test_mask.values] = preds.values
    features["_memo"] = memo_scores
    all_results["memorization"] = evaluate_model(features, "_memo", "memorization", subsets)

    # ---------------------------------------------------------------
    # SUMMARY TABLE
    # ---------------------------------------------------------------
    print(f"\n{'='*80}")
    print("  VARIANT-DISJOINT RESULTS: Ranking-Evaluable ({} loci)".format(n_eval))
    print(f"{'='*80}")

    # Print by tier
    for tier_name, tier_key in [
        ("Tier 1 (exact study)", "Evaluable Tier 1"),
        ("Tier 2 (variant+disease)", "Evaluable Tier 2"),
        ("All ranking-evaluable", "Ranking-evaluable"),
    ]:
        print(f"\n  --- {tier_name} ---")
        print(f"  {'Model':<25}  {'ROC':>12}  {'PR':>12}  {'MRR':>12}  {'P@1':>12}")
        print("  " + "-" * 76)
        for name in [
            "Model A (L2G)", "Model B (noisy-OR)",
            "coloc_only", "e2g_only", "vep_only",
            "max_channel", "sum_channel",
            "logistic_v1",
            "nearest_gene", "distance_only_lr", "additive_sum", "noisy_or_v2",
            "logistic_all_v2", "xgboost_small",
            "additive_wm",
            "stacker_lr", "stacker_xgb",
            "memorization",
        ]:
            m = all_results[name].get(tier_key)
            if m and m.get("n_loci", 0) > 0:
                print(f"  {name:<25}  "
                      f"{m['mean_auroc']:>5.4f}±{m['std_auroc']:.3f}  "
                      f"{m['mean_aucpr']:>5.4f}±{m['std_aucpr']:.3f}  "
                      f"{m['mean_mrr']:>5.4f}±{m['std_mrr']:.3f}  "
                      f"{m['mean_p_at_1']:>5.4f}±{m['std_p_at_1']:.3f}")

    # Calibration for additive WM and stackers
    print(f"\n  --- Calibration (Brier score, all rows) ---")
    for name, col in [("additive_wm", "_add_wm"), ("stacker_lr", "_lr_stack"),
                       ("stacker_xgb", "_xgb_stack")]:
        brier = compute_brier(features["label"].values, features[col].values)
        print(f"  {name}: Brier={brier:.4f}")

    # ---------------------------------------------------------------
    # SAVE
    # ---------------------------------------------------------------
    output = {
        "split": "variant-disjoint (GroupKFold by variantId, 5 folds)",
        "n_variants": int(features["variantId"].nunique()),
        "n_loci": int(features["studyLocusId"].nunique()),
        "n_ranking_evaluable": n_eval,
        "n_tier1": n_t1,
        "n_tier2": n_t2,
        "models": {},
        "build_date": datetime.now().isoformat(),
    }

    for name, metrics in all_results.items():
        output["models"][name] = {
            k: {kk: vv for kk, vv in v.items() if kk != "fold_metrics"}
            for k, v in metrics.items()
        }

    # Add calibration
    output["calibration"] = {}
    for name, col in [("additive_wm", "_add_wm"), ("stacker_lr", "_lr_stack"),
                       ("stacker_xgb", "_xgb_stack")]:
        output["calibration"][name] = compute_brier(features["label"].values, features[col].values)

    if wm_weights:
        output["additive_wm_weights"] = wm_weights
    if stacker_w:
        output["stacker_lr_weights"] = stacker_w

    metrics_path = os.path.join(_OUT_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nWrote {metrics_path}")


if __name__ == "__main__":
    main()
