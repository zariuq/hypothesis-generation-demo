"""train_l2g_wm_stacker.py — Phase 4: L2G + WM stacker (performance lane).

Combines l2g_score with WM-v2 family summaries.
The clincher: if stacker > L2G alone, WM adds complementary signal.

Also includes Brier score and calibration (per Codex amendment #5).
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

# Family summaries (same as Phase 3) + l2g_score
FAMILY_FEATURES = {
    "distance": "dist_tss_log",
    "neighbourhood": "dist_tss_nbh",
    "credset_confidence": "credibleset_log10bf",
    "coloc": "coloc_eqtl_h4",
    "e2g": "e2g_max_score",
    "vep": "vep_most_severe_score",
    "evidence_breadth": "_evidence_breadth",
}


def load_features():
    path = os.path.join(_THIS_DIR, "results", "model_wm_v2", "features.parquet")
    df = pd.read_parquet(path)
    print(f"Loaded features: {len(df)} rows")
    return df


def prepare_stacker_features(df):
    """Build stacker input: l2g_score + 7 WM-v2 family summaries."""
    df = df.copy()

    # Evidence breadth
    df["_evidence_breadth"] = (
        df["has_coloc"].astype(float)
        + df["has_e2g"].astype(float)
        + df["has_vep"].astype(float)
        + df["has_distance"].astype(float)
    )

    # Impute
    df["dist_tss_log"] = df["dist_tss_log"].fillna(df["dist_tss_log"].max())
    df["dist_tss_nbh"] = df["dist_tss_nbh"].fillna(df["dist_tss_nbh"].min())
    df["credibleset_log10bf"] = df["credibleset_log10bf"].fillna(0.0)

    # Negate distance
    df["_neg_dist_tss_log"] = -df["dist_tss_log"]

    stacker_cols = ["l2g_score", "_neg_dist_tss_log", "dist_tss_nbh",
                    "credibleset_log10bf", "coloc_eqtl_h4", "e2g_max_score",
                    "vep_most_severe_score", "_evidence_breadth"]

    return df, stacker_cols


def compute_brier_score(y_true, y_prob):
    return float(np.mean((y_prob - y_true) ** 2))


def compute_calibration_curve(y_true, y_prob, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    result = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if hi == 1.0:
            mask |= (y_prob == 1.0)
        n = mask.sum()
        if n > 0:
            result.append({
                "bin_lo": float(lo), "bin_hi": float(hi), "n": int(n),
                "mean_predicted": float(y_prob[mask].mean()),
                "mean_observed": float(y_true[mask].mean()),
            })
    return result


def run_stacker(df, stacker_cols, name, model_factory):
    """Run a stacker model with per-fold train/predict."""
    scores = np.zeros(len(df))
    all_weights = []

    for fold in sorted(df["fold"].unique()):
        train = df["fold"] != fold
        test = df["fold"] == fold

        X_tr = df.loc[train, stacker_cols].values
        y_tr = df.loc[train, "label"].values
        X_te = df.loc[test, stacker_cols].values

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        model = model_factory()
        model.fit(X_tr_s, y_tr)
        probs = model.predict_proba(X_te_s)[:, 1]
        scores[test] = probs

        # Extract weights if logistic
        if hasattr(model, "coef_"):
            unscaled_coef = model.coef_[0] / scaler.scale_
            fold_w = {col: float(w) for col, w in zip(stacker_cols, unscaled_coef)}
            all_weights.append(fold_w)

    return scores, all_weights


def main():
    df = load_features()
    df, stacker_cols = prepare_stacker_features(df)
    subsets = classify_loci(df)

    # Stacker 1: Logistic regression (L2G + WM families)
    print(f"\n{'='*60}")
    print("  Stacker 1: Logistic (L2G + WM-v2)")
    print(f"{'='*60}")

    lr_scores, lr_weights = run_stacker(
        df, stacker_cols, "lr_stacker",
        lambda: LogisticRegression(max_iter=2000, solver="saga", penalty="l1", C=1.0),
    )
    df["stacker_lr_score"] = lr_scores

    metrics_lr = [
        compute_subset_metrics(df, "stacker_lr_score", "All matched", subsets["all"]),
        compute_subset_metrics(df, "stacker_lr_score", "Candidate-covered", subsets["covered"]),
        compute_subset_metrics(df, "stacker_lr_score", "Ranking-evaluable", subsets["evaluable"]),
        compute_subset_metrics(df, "stacker_lr_score", "Evaluable Tier 1", subsets["evaluable_tier1"]),
        compute_subset_metrics(df, "stacker_lr_score", "Evaluable Tier 2", subsets["evaluable_tier2"]),
    ]
    print_table(metrics_lr)

    brier_lr = compute_brier_score(df["label"].values, lr_scores)
    cal_lr = compute_calibration_curve(df["label"].values, lr_scores)
    print(f"\n  Brier score: {brier_lr:.4f}")

    if lr_weights:
        avg_w = {col: np.mean([w[col] for w in lr_weights]) for col in stacker_cols}
        print(f"\n  Average weights (unscaled):")
        for col, w in sorted(avg_w.items(), key=lambda x: abs(x[1]), reverse=True):
            print(f"    {col:<30} {w:+.4f}")

    # Stacker 2: XGBoost (L2G + WM families)
    print(f"\n{'='*60}")
    print("  Stacker 2: XGBoost (L2G + WM-v2)")
    print(f"{'='*60}")

    xgb_scores, _ = run_stacker(
        df, stacker_cols, "xgb_stacker",
        lambda: XGBClassifier(
            n_estimators=50, max_depth=3, learning_rate=0.1,
            use_label_encoder=False, eval_metric="logloss", verbosity=0,
        ),
    )
    df["stacker_xgb_score"] = xgb_scores

    metrics_xgb = [
        compute_subset_metrics(df, "stacker_xgb_score", "All matched", subsets["all"]),
        compute_subset_metrics(df, "stacker_xgb_score", "Candidate-covered", subsets["covered"]),
        compute_subset_metrics(df, "stacker_xgb_score", "Ranking-evaluable", subsets["evaluable"]),
        compute_subset_metrics(df, "stacker_xgb_score", "Evaluable Tier 1", subsets["evaluable_tier1"]),
        compute_subset_metrics(df, "stacker_xgb_score", "Evaluable Tier 2", subsets["evaluable_tier2"]),
    ]
    print_table(metrics_xgb)

    brier_xgb = compute_brier_score(df["label"].values, xgb_scores)
    cal_xgb = compute_calibration_curve(df["label"].values, xgb_scores)
    print(f"\n  Brier score: {brier_xgb:.4f}")

    # Summary comparison
    print(f"\n{'='*60}")
    print("  SUMMARY: All Models on Ranking-Evaluable")
    print(f"{'='*60}")
    print(f"\n  {'Model':<28}  {'ROC':>12}  {'PR':>12}  {'MRR':>12}  {'P@1':>12}")
    print("  " + "-" * 80)

    # Load references
    with open(os.path.join(_THIS_DIR, "results", "model_a_l2g", "metrics.json")) as f:
        ma = json.load(f)["subsets"]["Ranking-evaluable"]
    with open(os.path.join(_THIS_DIR, "results", "model_b_wm", "metrics.json")) as f:
        mb = json.load(f)["subsets"]["Ranking-evaluable"]
    with open(os.path.join(_THIS_DIR, "results", "model_v2_baselines", "metrics.json")) as f:
        v2 = json.load(f)

    refs = [
        ("Model A (L2G)", ma),
        ("Model B (WM v1 unsup)", mb),
        ("xgboost_small (WM-v2)", v2["models"]["xgboost_small"]["ranking_evaluable"]),
    ]

    stacker_results = [
        ("Stacker LR (L2G+WM)", {m["subset"]: m for m in metrics_lr}["Ranking-evaluable"]),
        ("Stacker XGB (L2G+WM)", {m["subset"]: m for m in metrics_xgb}["Ranking-evaluable"]),
    ]

    for label, m in refs + stacker_results:
        print(f"  {label:<28}  "
              f"{m['mean_auroc']:>5.4f}\u00b1{m['std_auroc']:.3f}  "
              f"{m['mean_aucpr']:>5.4f}\u00b1{m['std_aucpr']:.3f}  "
              f"{m['mean_mrr']:>5.4f}\u00b1{m['std_mrr']:.3f}  "
              f"{m['mean_p_at_1']:>5.4f}\u00b1{m['std_p_at_1']:.3f}")

    # Save
    out_dir = os.path.join(_THIS_DIR, "results", "model_l2g_wm_stacker")
    os.makedirs(out_dir, exist_ok=True)

    output = {
        "phase": "4",
        "description": "L2G + WM-v2 stackers: logistic and XGBoost",
        "stacker_features": stacker_cols,
        "models": {
            "lr_stacker": {
                "ranking_evaluable": {m["subset"]: m for m in metrics_lr}["Ranking-evaluable"],
                "all_subsets": {m["subset"]: m for m in metrics_lr},
                "calibration": {"brier_score": brier_lr, "calibration_curve": cal_lr},
            },
            "xgb_stacker": {
                "ranking_evaluable": {m["subset"]: m for m in metrics_xgb}["Ranking-evaluable"],
                "all_subsets": {m["subset"]: m for m in metrics_xgb},
                "calibration": {"brier_score": brier_xgb, "calibration_curve": cal_xgb},
            },
        },
        "build_date": datetime.now().isoformat(),
    }

    if lr_weights:
        output["stacker_weights"] = {
            "per_fold": lr_weights,
            "average": avg_w,
        }

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nWrote {os.path.join(out_dir, 'metrics.json')}")


if __name__ == "__main__":
    main()
