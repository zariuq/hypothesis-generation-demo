"""audit_v2_results.py — Audit bundle for WM-v2 results before paper claims.

1. Tier 1 / Tier 2 breakdown for all key models
2. XGBoost seed stability (5 seeds)
3. Drop-one-family ablation
4. Leakage check: confirm l2g_score NOT in Phase 2 features
5. Feature importance (permutation-based)
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from compute_metrics import (
    classify_loci,
    compute_subset_metrics,
    print_table,
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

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

FAMILY_GROUPS = {
    "distance": ["dist_tss_log", "dist_foot_log", "dist_tss_nbh",
                  "gene_count_lte_50k", "gene_count_lte_100k",
                  "gene_count_lte_250k", "gene_count_lte_500k"],
    "credset": ["credibleset_log10bf", "purity_mean_r2", "log_sample_size",
                "is_susie", "n_95cs_variants"],
    "coloc": ["coloc_eqtl_h4", "coloc_pqtl_h4", "coloc_sqtl_h4", "coloc_n_qtl_types"],
    "e2g": ["e2g_max_score", "e2g_n_intervals", "e2g_datasource_count"],
    "vep": ["vep_max_score", "vep_most_severe_score"],
    "tested_flags": ["has_coloc", "has_e2g", "has_vep", "has_distance",
                     "tested_no_coloc", "tested_no_e2g"],
}


def load_features():
    path = os.path.join(_THIS_DIR, "results", "model_wm_v2", "features.parquet")
    df = pd.read_parquet(path)
    return df


def impute(df, features):
    df = df.copy()
    for col in features:
        if col not in df.columns:
            df[col] = 0.0
        elif df[col].isna().any():
            if col in ("dist_tss_log", "dist_foot_log"):
                df[col] = df[col].fillna(df[col].max())
            elif col == "dist_tss_nbh":
                df[col] = df[col].fillna(df[col].min())
            else:
                df[col] = df[col].fillna(0.0)
    return df


def run_xgb(df, features, seed=42):
    """Run XGBoost with given seed, return scores."""
    df_imp = impute(df, features)
    scores = np.zeros(len(df))
    for fold in sorted(df["fold"].unique()):
        train = df["fold"] != fold
        test = df["fold"] == fold
        X_tr = df_imp.loc[train, features].values
        y_tr = df.loc[train, "label"].values
        X_te = df_imp.loc[test, features].values
        xgb = XGBClassifier(
            n_estimators=50, max_depth=3, learning_rate=0.1,
            random_state=seed, use_label_encoder=False,
            eval_metric="logloss", verbosity=0,
        )
        xgb.fit(X_tr, y_tr)
        scores[test] = xgb.predict_proba(X_te)[:, 1]
    return scores


def main():
    df = load_features()
    subsets = classify_loci(df)
    results = {}

    # ---------------------------------------------------------------
    # 1. LEAKAGE CHECK
    # ---------------------------------------------------------------
    print("=" * 60)
    print("  AUDIT 1: Leakage Check")
    print("=" * 60)
    assert "l2g_score" not in ALL_V2_FEATURES, "LEAKAGE: l2g_score in Phase 2 features!"
    print("  PASS: l2g_score is NOT in ALL_V2_FEATURES")
    print(f"  Phase 2 features ({len(ALL_V2_FEATURES)}): {ALL_V2_FEATURES}")
    results["leakage_check"] = "PASS"

    # ---------------------------------------------------------------
    # 2. SEED STABILITY (5 seeds)
    # ---------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  AUDIT 2: XGBoost Seed Stability")
    print("=" * 60)

    seeds = [42, 123, 456, 789, 2026]
    seed_metrics = []
    for seed in seeds:
        scores = run_xgb(df, ALL_V2_FEATURES, seed=seed)
        df[f"_xgb_s{seed}"] = scores
        m = compute_subset_metrics(df, f"_xgb_s{seed}", f"seed={seed}", subsets["evaluable"])
        seed_metrics.append(m)
        print(f"  seed={seed}: ROC={m['mean_auroc']:.4f}±{m['std_auroc']:.3f}  "
              f"PR={m['mean_aucpr']:.4f}±{m['std_aucpr']:.3f}  "
              f"P@1={m['mean_p_at_1']:.4f}±{m['std_p_at_1']:.3f}")

    rocs = [m["mean_auroc"] for m in seed_metrics]
    print(f"\n  Across seeds: ROC mean={np.mean(rocs):.4f}, std={np.std(rocs):.4f}, "
          f"range=[{np.min(rocs):.4f}, {np.max(rocs):.4f}]")
    results["seed_stability"] = {
        "seeds": seeds,
        "auroc_mean": float(np.mean(rocs)),
        "auroc_std": float(np.std(rocs)),
        "auroc_range": [float(np.min(rocs)), float(np.max(rocs))],
        "per_seed": [{k: v for k, v in m.items() if k != "fold_metrics"} for m in seed_metrics],
    }

    # ---------------------------------------------------------------
    # 3. DROP-ONE-FAMILY ABLATION
    # ---------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  AUDIT 3: Drop-One-Family Ablation")
    print("=" * 60)

    # Full model baseline
    full_scores = run_xgb(df, ALL_V2_FEATURES, seed=42)
    df["_xgb_full"] = full_scores
    full_m = compute_subset_metrics(df, "_xgb_full", "full", subsets["evaluable"])
    print(f"  Full ({len(ALL_V2_FEATURES)} features): ROC={full_m['mean_auroc']:.4f}")

    ablation_results = {}
    for family, cols in FAMILY_GROUPS.items():
        remaining = [f for f in ALL_V2_FEATURES if f not in cols]
        ablation_scores = run_xgb(df, remaining, seed=42)
        df[f"_xgb_no_{family}"] = ablation_scores
        m = compute_subset_metrics(df, f"_xgb_no_{family}", f"no_{family}", subsets["evaluable"])
        delta = m["mean_auroc"] - full_m["mean_auroc"]
        print(f"  Drop {family:<15} ({len(cols)} feats): ROC={m['mean_auroc']:.4f}  "
              f"delta={delta:+.4f}")
        ablation_results[family] = {
            "n_dropped": len(cols),
            "remaining_features": len(remaining),
            "auroc": float(m["mean_auroc"]),
            "delta_auroc": float(delta),
        }

    results["ablation"] = ablation_results

    # ---------------------------------------------------------------
    # 4. TIER 1 vs TIER 2 for key models
    # ---------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  AUDIT 4: Tier 1 vs Tier 2 Breakdown")
    print("=" * 60)

    # Recompute key model scores
    key_models = {
        "xgboost_v2": ("_xgb_full", None),
    }

    # Also need stacker scores
    stacker_cols = ["l2g_score", "dist_tss_log", "dist_tss_nbh",
                    "credibleset_log10bf", "coloc_eqtl_h4", "e2g_max_score",
                    "vep_most_severe_score"]
    df_imp = impute(df, stacker_cols + ["has_coloc", "has_e2g", "has_vep", "has_distance"])
    df_imp["_neg_dist"] = -df_imp["dist_tss_log"]
    df_imp["_evbr"] = (df_imp["has_coloc"] + df_imp["has_e2g"] +
                       df_imp["has_vep"] + df_imp["has_distance"]).astype(float)
    stacker_feats = ["l2g_score", "_neg_dist", "dist_tss_nbh",
                     "credibleset_log10bf", "coloc_eqtl_h4", "e2g_max_score",
                     "vep_most_severe_score", "_evbr"]

    # XGB stacker
    stacker_scores = np.zeros(len(df))
    for fold in sorted(df["fold"].unique()):
        train = df["fold"] != fold
        test = df["fold"] == fold
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(df_imp.loc[train, stacker_feats].values)
        X_te = scaler.transform(df_imp.loc[test, stacker_feats].values)
        y_tr = df.loc[train, "label"].values
        xgb = XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1,
                            random_state=42, use_label_encoder=False,
                            eval_metric="logloss", verbosity=0)
        xgb.fit(X_tr, y_tr)
        stacker_scores[test] = xgb.predict_proba(X_te)[:, 1]
    df["_stacker_xgb"] = stacker_scores

    tier_results = {}
    for model_name, score_col in [("L2G", "l2g_score"), ("XGB_v2", "_xgb_full"),
                                   ("Stacker_XGB", "_stacker_xgb")]:
        t1 = compute_subset_metrics(df, score_col, "Tier 1", subsets["evaluable_tier1"])
        t2 = compute_subset_metrics(df, score_col, "Tier 2", subsets["evaluable_tier2"])
        re = compute_subset_metrics(df, score_col, "Ranking-eval", subsets["evaluable"])
        print(f"\n  {model_name}:")
        print(f"    Tier 1 ({t1['n_loci']} loci): ROC={t1['mean_auroc']:.4f}±{t1['std_auroc']:.3f}  P@1={t1['mean_p_at_1']:.4f}")
        print(f"    Tier 2 ({t2['n_loci']} loci): ROC={t2['mean_auroc']:.4f}±{t2['std_auroc']:.3f}  P@1={t2['mean_p_at_1']:.4f}")
        print(f"    All eval ({re['n_loci']} loci): ROC={re['mean_auroc']:.4f}±{re['std_auroc']:.3f}  P@1={re['mean_p_at_1']:.4f}")
        tier_results[model_name] = {
            "tier1": {k: v for k, v in t1.items() if k != "fold_metrics"},
            "tier2": {k: v for k, v in t2.items() if k != "fold_metrics"},
            "all_eval": {k: v for k, v in re.items() if k != "fold_metrics"},
        }

    results["tier_breakdown"] = tier_results

    # ---------------------------------------------------------------
    # 5. PERMUTATION IMPORTANCE (top 10)
    # ---------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  AUDIT 5: Permutation Importance (XGBoost v2)")
    print("=" * 60)

    from compute_metrics import compute_auroc
    df_imp_full = impute(df, ALL_V2_FEATURES)

    # Baseline AUC on full test set (all folds combined)
    baseline_roc = compute_auroc(df["label"].tolist(), df["_xgb_full"].tolist())

    perm_importance = {}
    rng = np.random.RandomState(42)
    n_repeats = 5

    for feat in ALL_V2_FEATURES:
        drops = []
        for _ in range(n_repeats):
            df_perm = df_imp_full.copy()
            df_perm[feat] = rng.permutation(df_perm[feat].values)
            perm_scores = run_xgb(df_perm, ALL_V2_FEATURES, seed=42)
            perm_roc = compute_auroc(df["label"].tolist(), perm_scores.tolist())
            drops.append(baseline_roc - perm_roc)
        mean_drop = float(np.mean(drops))
        perm_importance[feat] = mean_drop

    # Sort by importance
    sorted_imp = sorted(perm_importance.items(), key=lambda x: x[1], reverse=True)
    print(f"\n  Baseline AUC-ROC: {baseline_roc:.4f}")
    print(f"\n  Top 15 by permutation importance (mean ROC drop over {n_repeats} repeats):")
    for feat, drop in sorted_imp[:15]:
        print(f"    {feat:<30} {drop:+.4f}")
    print(f"  ...")
    for feat, drop in sorted_imp[-5:]:
        print(f"    {feat:<30} {drop:+.4f}")

    results["permutation_importance"] = {feat: float(drop) for feat, drop in sorted_imp}

    # ---------------------------------------------------------------
    # SAVE
    # ---------------------------------------------------------------
    out_path = os.path.join(_THIS_DIR, "results", "audit_v2_20260315.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
