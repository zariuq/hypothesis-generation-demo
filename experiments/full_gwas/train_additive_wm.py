"""train_additive_wm.py — Phase 3: Interpretable additive WM (scientific lane).

Strictly additive: one scalar contribution per feature family, no interactions.
L1-penalized logistic regression on 7 family-level summaries.
Per-locus explanations: total score + per-family contributions.

Also includes Brier score and calibration curve (per Codex amendment #5).
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from compute_metrics import (
    classify_loci,
    compute_subset_metrics,
    print_table,
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# Frozen family summaries: one scalar per family, monotone-transformed
# These are the ONLY inputs to the additive model — no interactions.
FAMILY_DEFINITIONS = {
    "distance": {
        "feature": "dist_tss_log",
        "transform": "negate",  # closer = higher
        "description": "log(|distanceFromTss| + 1), negated",
    },
    "neighbourhood": {
        "feature": "dist_tss_nbh",
        "transform": "identity",  # already: 0 = closest, negative = farther
        "description": "neighbourhood-relative TSS advantage",
    },
    "credset_confidence": {
        "feature": "credibleset_log10bf",
        "transform": "identity",
        "description": "credible-set log10 Bayes factor",
    },
    "coloc": {
        "feature": "coloc_eqtl_h4",  # strongest single QTL type
        "transform": "identity",
        "description": "max H4 from eQTL colocalisation",
    },
    "e2g": {
        "feature": "e2g_max_score",
        "transform": "identity",
        "description": "max E2G enhancer-to-gene score",
    },
    "vep": {
        "feature": "vep_most_severe_score",
        "transform": "identity",
        "description": "most severe consequence score",
    },
    "evidence_breadth": {
        "feature": "_evidence_breadth",
        "transform": "identity",
        "description": "sum(has_coloc + has_e2g + has_vep + has_distance)",
    },
}


def load_features():
    path = os.path.join(_THIS_DIR, "results", "model_wm_v2", "features.parquet")
    df = pd.read_parquet(path)
    print(f"Loaded features: {len(df)} rows")
    return df


def prepare_family_features(df):
    """Build the 7-column family summary matrix."""
    df = df.copy()

    # Evidence breadth (composite)
    df["_evidence_breadth"] = (
        df["has_coloc"].astype(float)
        + df["has_e2g"].astype(float)
        + df["has_vep"].astype(float)
        + df["has_distance"].astype(float)
    )

    family_cols = []
    for family, defn in FAMILY_DEFINITIONS.items():
        col = defn["feature"]
        vals = df[col].copy()

        # Impute missing
        if vals.isna().any():
            if defn["transform"] == "negate":
                vals = vals.fillna(vals.max())  # missing distance = very far
            else:
                vals = vals.fillna(0.0)

        # Apply transform
        if defn["transform"] == "negate":
            vals = -vals

        df[f"_fam_{family}"] = vals
        family_cols.append(f"_fam_{family}")

    return df, family_cols


def compute_brier_score(y_true, y_prob):
    """Brier score: mean squared error of probabilistic predictions."""
    return float(np.mean((y_prob - y_true) ** 2))


def compute_calibration_curve(y_true, y_prob, n_bins=10):
    """Simple calibration curve: bin predictions, compute mean predicted vs observed."""
    bins = np.linspace(0, 1, n_bins + 1)
    result = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if hi == 1.0:
            mask |= (y_prob == 1.0)
        n = mask.sum()
        if n > 0:
            result.append({
                "bin_lo": float(lo),
                "bin_hi": float(hi),
                "n": int(n),
                "mean_predicted": float(y_prob[mask].mean()),
                "mean_observed": float(y_true[mask].mean()),
            })
    return result


def main():
    df = load_features()
    df, family_cols = prepare_family_features(df)
    subsets = classify_loci(df)

    family_names = list(FAMILY_DEFINITIONS.keys())

    # Per-fold train/predict
    scores = np.zeros(len(df))
    all_weights = []  # per-fold weights for reporting

    for fold in sorted(df["fold"].unique()):
        train = df["fold"] != fold
        test = df["fold"] == fold

        X_train = df.loc[train, family_cols].values
        y_train = df.loc[train, "label"].values
        X_test = df.loc[test, family_cols].values

        # Scale for convergence
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        # L1-penalized logistic: sparse, interpretable
        lr = LogisticRegression(penalty="l1", C=1.0, max_iter=2000, solver="saga")
        lr.fit(X_train_s, y_train)

        probs = lr.predict_proba(X_test_s)[:, 1]
        scores[test] = probs

        # Record weights (unscaled: coef / scale)
        unscaled_coef = lr.coef_[0] / scaler.scale_
        unscaled_intercept = lr.intercept_[0] - np.sum(lr.coef_[0] * scaler.mean_ / scaler.scale_)
        fold_weights = {name: float(w) for name, w in zip(family_names, unscaled_coef)}
        fold_weights["intercept"] = float(unscaled_intercept)
        all_weights.append(fold_weights)
        print(f"  Fold {fold}: intercept={unscaled_intercept:.3f}, "
              + ", ".join(f"{n}={w:.3f}" for n, w in zip(family_names, unscaled_coef)))

    # Store scores
    df["additive_wm_score"] = scores

    # Evaluate
    print(f"\n{'='*60}")
    print("  Additive WM — Evaluation")
    print(f"{'='*60}")

    metrics = [
        compute_subset_metrics(df, "additive_wm_score", "All matched", subsets["all"]),
        compute_subset_metrics(df, "additive_wm_score", "Candidate-covered", subsets["covered"]),
        compute_subset_metrics(df, "additive_wm_score", "Ranking-evaluable", subsets["evaluable"]),
        compute_subset_metrics(df, "additive_wm_score", "Evaluable Tier 1", subsets["evaluable_tier1"]),
        compute_subset_metrics(df, "additive_wm_score", "Evaluable Tier 2", subsets["evaluable_tier2"]),
    ]
    print_table(metrics)

    # Calibration (all rows)
    y_true = df["label"].values
    y_prob = df["additive_wm_score"].values
    brier = compute_brier_score(y_true, y_prob)
    cal_curve = compute_calibration_curve(y_true, y_prob)
    print(f"\n  Brier score (all): {brier:.4f}")
    print(f"  Calibration curve (10 bins):")
    for b in cal_curve:
        print(f"    [{b['bin_lo']:.1f}, {b['bin_hi']:.1f}): n={b['n']:>4}, "
              f"pred={b['mean_predicted']:.3f}, obs={b['mean_observed']:.3f}")

    # Per-locus explanations
    print(f"\n--- Building per-locus explanations ---")
    explanations = df[["studyLocusId", "geneId", "label", "additive_wm_score"]].copy()

    # Average weights across folds for explanation
    avg_weights = {}
    for name in family_names:
        avg_weights[name] = np.mean([w[name] for w in all_weights])
    avg_intercept = np.mean([w["intercept"] for w in all_weights])

    for name in family_names:
        col = f"_fam_{name}"
        explanations[f"contrib_{name}"] = df[col].values * avg_weights[name]

    # Top supporting and counter-supporting families
    contrib_cols = [f"contrib_{name}" for name in family_names]
    top_support = []
    top_counter = []
    for _, row in explanations.iterrows():
        contribs = {name: row[f"contrib_{name}"] for name in family_names}
        sorted_fams = sorted(contribs.items(), key=lambda x: x[1], reverse=True)
        top_support.append(sorted_fams[0][0] if sorted_fams[0][1] > 0 else "none")
        top_counter.append(sorted_fams[-1][0] if sorted_fams[-1][1] < 0 else "none")
    explanations["top_supporting_family"] = top_support
    explanations["top_counter_family"] = top_counter

    # Save
    out_dir = os.path.join(_THIS_DIR, "results", "model_wm_v2_additive")
    os.makedirs(out_dir, exist_ok=True)

    explanations.to_parquet(os.path.join(out_dir, "locus_explanations.parquet"), index=False)
    print(f"  Wrote locus_explanations.parquet ({len(explanations)} rows)")

    # Model weights
    weights_output = {
        "family_definitions": {k: v["description"] for k, v in FAMILY_DEFINITIONS.items()},
        "per_fold_weights": all_weights,
        "average_weights": {**avg_weights, "intercept": float(avg_intercept)},
    }
    with open(os.path.join(out_dir, "model_weights.json"), "w") as f:
        json.dump(weights_output, f, indent=2)
    print(f"  Wrote model_weights.json")

    # Metrics
    re = {m["subset"]: m for m in metrics}
    output = {
        "phase": "3",
        "description": "Interpretable additive WM: L1 logistic on 7 family summaries",
        "model_type": "L1 LogisticRegression (saga solver, C=1.0)",
        "n_features": len(family_names),
        "features": family_names,
        "ranking_evaluable": re["Ranking-evaluable"],
        "all_subsets": re,
        "calibration": {
            "brier_score": brier,
            "calibration_curve": cal_curve,
        },
        "build_date": datetime.now().isoformat(),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"  Wrote metrics.json")

    # Print top 10 explanations for positive genes
    print(f"\n--- Top 10 positive-gene explanations (highest additive WM score) ---")
    pos_expl = explanations[explanations["label"] == 1].nlargest(10, "additive_wm_score")
    for _, row in pos_expl.iterrows():
        contribs = [(name, row[f"contrib_{name}"]) for name in family_names if abs(row[f"contrib_{name}"]) > 0.01]
        contribs.sort(key=lambda x: x[1], reverse=True)
        contrib_str = ", ".join(f"{n}={v:+.2f}" for n, v in contribs[:3])
        print(f"  {row['geneId'][:15]:<15} score={row['additive_wm_score']:.3f}  {contrib_str}")


if __name__ == "__main__":
    main()
