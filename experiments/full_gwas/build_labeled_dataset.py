"""build_labeled_dataset.py — Match gold standards to Platform 25.12 registry and build labeled dataset.

Two-tier matching:
  Tier 1: gold standard otg_id == registry studyId (exact study match)
  Tier 2: gold standard variantId == registry variantId + disease ontology overlap

Gold standard sources (frozen):
  - genetics-gold-standards/gwas_gold_standards.191108.json (2,435 entries)
  - genetics-gold-standards/otg_gs_230511.json (1,279 entries, JSONL)

Labels:
  - Positive: curated causal gene at matched locus
  - Negative: all other L2G candidate genes at that locus
"""

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_GS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(_THIS_DIR)),
    "..", "lean-projects", "mettapedia", "data",
    "gwas_benchmark_sources", "genetics-gold-standards",
)
_GS_DIR = os.path.normpath(os.path.join(_THIS_DIR, _GS_DIR))
_PLATFORM_DIR = os.path.join(
    os.path.dirname(os.path.dirname(_THIS_DIR)),
    "..", "lean-projects", "mettapedia", "data",
    "gwas_benchmark_sources", "opentargets_platform_25.12",
)
_PLATFORM_DIR = os.path.normpath(os.path.join(_THIS_DIR, _PLATFORM_DIR))


def git_show(repo_dir, path):
    """Read a file from the git repo without checking it out."""
    result = subprocess.run(
        ["git", "show", f"HEAD:{path}"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def load_gold_standards():
    """Load and merge both gold standard files, filter High+Medium."""
    # Older file (JSON array)
    raw1 = git_show(_GS_DIR, "gold_standards/processed/gwas_gold_standards.191108.json")
    gs1 = json.loads(raw1)

    # Newer file (JSONL)
    raw2 = git_show(_GS_DIR, "gold_standards/processed/otg_gs_230511.json")
    gs2 = [json.loads(line) for line in raw2.strip().split("\n") if line.strip()]

    print(f"Gold standards loaded: {len(gs1)} (191108) + {len(gs2)} (230511)")

    entries = []
    for source_tag, gs_list in [("191108", gs1), ("230511", gs2)]:
        for g in gs_list:
            conf = g.get("gold_standard_info", {}).get("highest_confidence", "")
            if conf not in ("High", "Medium"):
                continue

            sv = g.get("sentinel_variant", {})
            loc = sv.get("locus_GRCh38", {})
            alleles = sv.get("alleles", {})
            ai = g.get("association_info", {})
            ti = g.get("trait_info", {})
            gsi = g.get("gold_standard_info", {})

            chromosome = str(loc.get("chromosome", ""))
            position = loc.get("position")
            ref = alleles.get("reference", "")
            alt = alleles.get("alternative", "")

            if not chromosome or not position or not ref or not alt:
                continue

            # Construct variantId in Platform format
            variant_id = f"{chromosome}_{position}_{ref}_{alt}"
            variant_id_flipped = f"{chromosome}_{position}_{alt}_{ref}"

            entries.append({
                "gs_source": source_tag,
                "otg_id": ai.get("otg_id", ""),
                "gwas_catalog_id": ai.get("gwas_catalog_id", ""),
                "rsid": sv.get("rsid", ""),
                "variant_id": variant_id,
                "variant_id_flipped": variant_id_flipped,
                "chromosome": chromosome,
                "position": position,
                "gene_id": gsi.get("gene_id", ""),
                "confidence": conf,
                "ontology_ids": ti.get("ontology", []),
                "reported_trait": ti.get("reported_trait_name", ""),
            })

    gs_df = pd.DataFrame(entries)
    print(f"After High+Medium filter: {len(gs_df)} entries")
    print(f"  Unique variants: {gs_df['variant_id'].nunique()}")
    print(f"  Unique genes: {gs_df['gene_id'].nunique()}")
    return gs_df


def load_registry():
    """Load the GWAS registry from Step 1."""
    path = os.path.join(_THIS_DIR, "registry.parquet")
    df = pd.read_parquet(path)
    print(f"Registry loaded: {len(df)} GWAS loci")
    return df


def load_l2g_predictions():
    """Load all L2G predictions."""
    l2g_dir = os.path.join(_PLATFORM_DIR, "l2g_prediction")
    files = sorted(f for f in os.listdir(l2g_dir) if f.endswith(".parquet"))
    print(f"Reading {len(files)} l2g_prediction partitions...")

    dfs = []
    for i, fname in enumerate(files):
        t = pq.read_table(
            os.path.join(l2g_dir, fname),
            columns=["studyLocusId", "geneId", "score"],
        ).to_pandas()
        dfs.append(t)
        if (i + 1) % 50 == 0:
            print(f"  ... {i + 1}/{len(files)} partitions read")

    l2g = pd.concat(dfs, ignore_index=True)
    print(f"Total L2G predictions: {len(l2g)}")
    return l2g


def load_rsid_to_variantid(needed_rsids):
    """Load variant table's rsId → variantId mapping only for needed rsids.

    Only scans variant partitions if there are rsid-only gold standard entries
    that couldn't be matched by constructed variantId.
    """
    if not needed_rsids:
        print("No rsId lookups needed — skipping variant table scan")
        return {}

    var_dir = os.path.join(_PLATFORM_DIR, "variant")
    files = sorted(f for f in os.listdir(var_dir) if f.endswith(".parquet"))
    print(f"Reading {len(files)} variant partitions for {len(needed_rsids)} rsId lookups...")

    needed = set(needed_rsids)
    mapping = {}
    for fname in files:
        if not needed:
            break
        t = pq.read_table(
            os.path.join(var_dir, fname),
            columns=["variantId", "rsIds"],
        ).to_pandas()
        for _, row in t.iterrows():
            rs_list = row.get("rsIds")
            if rs_list is not None and hasattr(rs_list, '__len__') and len(rs_list) > 0:
                for rsid in rs_list:
                    if rsid in needed:
                        mapping[rsid] = row["variantId"]
                        needed.discard(rsid)

    print(f"rsId→variantId mapping: {len(mapping)} resolved, {len(needed)} still unresolved")
    return mapping


def match_gold_standards(gs_df, registry, rsid_map):
    """Two-tier matching of gold standards to registry.

    Uses vectorized pandas joins instead of row-by-row iteration to handle
    1.4M+ registry rows within memory limits.
    """
    # Build compact registry lookup tables (avoid copying full rows)
    print("Building registry lookup indices...")
    reg_study_variant = registry[["studyLocusId", "studyId", "variantId", "diseaseIds"]].copy()

    # --- Tier 1: exact study + variant match ---
    # Gold standard has otg_id which should match studyId.
    # otg_id may have suffix (GCST000324_3); Platform studyId may be the same or base GCST.
    # Also try flipped alleles.

    # Build gs join keys
    gs_keys = gs_df[["otg_id", "variant_id", "variant_id_flipped", "gene_id",
                      "gs_source", "confidence", "rsid", "ontology_ids"]].copy()
    # Also construct base_otg_id (strip trailing _N suffix)
    gs_keys["base_otg_id"] = gs_keys["otg_id"].str.replace(r'_\d+$', '', regex=True)

    # Tier 1a: join otg_id == studyId AND variant_id == variantId
    t1a = gs_keys.merge(
        reg_study_variant,
        left_on=["otg_id", "variant_id"],
        right_on=["studyId", "variantId"],
        how="inner",
    )
    # Tier 1b: join otg_id == studyId AND variant_id_flipped == variantId
    t1b = gs_keys.merge(
        reg_study_variant,
        left_on=["otg_id", "variant_id_flipped"],
        right_on=["studyId", "variantId"],
        how="inner",
    )
    # Tier 1c: join base_otg_id == studyId AND variant_id == variantId
    t1c = gs_keys[gs_keys["base_otg_id"] != gs_keys["otg_id"]].merge(
        reg_study_variant,
        left_on=["base_otg_id", "variant_id"],
        right_on=["studyId", "variantId"],
        how="inner",
    )
    # Tier 1d: join base_otg_id == studyId AND variant_id_flipped == variantId
    t1d = gs_keys[gs_keys["base_otg_id"] != gs_keys["otg_id"]].merge(
        reg_study_variant,
        left_on=["base_otg_id", "variant_id_flipped"],
        right_on=["studyId", "variantId"],
        how="inner",
    )

    tier1 = pd.concat([t1a, t1b, t1c, t1d], ignore_index=True)
    tier1 = tier1.drop_duplicates(subset=["studyLocusId", "gene_id"])
    tier1["match_tier"] = 1
    tier1_slids = set(tier1["studyLocusId"])

    print(f"  Tier 1 matches: {len(tier1)} (exact study+variant)")

    # --- Tier 2: variant match + disease compatibility ---
    # For gs entries NOT matched in tier 1
    tier1_gs_keys = set(zip(tier1["otg_id"], tier1["gene_id"]))
    gs_unmatched = gs_keys[
        ~gs_keys.apply(lambda r: (r["otg_id"], r["gene_id"]) in tier1_gs_keys, axis=1)
    ]

    # Join on variant_id
    t2a = gs_unmatched.merge(
        reg_study_variant,
        left_on="variant_id",
        right_on="variantId",
        how="inner",
    )
    t2b = gs_unmatched.merge(
        reg_study_variant,
        left_on="variant_id_flipped",
        right_on="variantId",
        how="inner",
    )
    tier2_raw = pd.concat([t2a, t2b], ignore_index=True)
    tier2_raw = tier2_raw[~tier2_raw["studyLocusId"].isin(tier1_slids)]
    tier2_raw = tier2_raw.drop_duplicates(subset=["studyLocusId", "gene_id"])

    # Disease compatibility filter
    def disease_compatible(row):
        gs_ont = row.get("ontology_ids")
        study_dis = row.get("diseaseIds")
        # Handle various null/empty representations
        if gs_ont is None or study_dis is None:
            return True
        try:
            gs_set = set(gs_ont) if hasattr(gs_ont, '__iter__') and not isinstance(gs_ont, str) else set()
            dis_set = set(study_dis) if hasattr(study_dis, '__iter__') and not isinstance(study_dis, str) else set()
        except (TypeError, ValueError):
            return True
        if not gs_set or not dis_set:
            return True
        return bool(gs_set & dis_set)

    if len(tier2_raw) > 0:
        tier2_mask = tier2_raw.apply(disease_compatible, axis=1)
        tier2 = tier2_raw[tier2_mask].copy()
    else:
        tier2 = tier2_raw.copy()
    tier2["match_tier"] = 2

    print(f"  Tier 2 matches: {len(tier2)} (variant+disease)")

    # Combine
    match_cols = ["studyLocusId", "gene_id", "match_tier", "gs_source", "confidence",
                  "otg_id", "variant_id"]
    matches = pd.concat([
        tier1[match_cols],
        tier2[match_cols],
    ], ignore_index=True)
    matches = matches.drop_duplicates(subset=["studyLocusId", "gene_id"])

    # Find unmatched
    matched_gs_keys = set(zip(matches["otg_id"], matches["gene_id"]))
    unmatched = []
    for _, gs in gs_df.iterrows():
        if (gs["otg_id"], gs["gene_id"]) not in matched_gs_keys:
            unmatched.append({
                "otg_id": gs["otg_id"],
                "variant_id": gs["variant_id"],
                "rsid": gs["rsid"],
                "gene_id": gs["gene_id"],
                "gs_source": gs["gs_source"],
                "confidence": gs["confidence"],
                "reason": "no_registry_match",
            })

    print(f"\nGold standard matching summary:")
    print(f"  Tier 1 (exact study): {len(tier1)}")
    print(f"  Tier 2 (variant+disease): {len(tier2)}")
    print(f"  Total matched: {len(matches)}")
    print(f"  Unmatched: {len(unmatched)}")
    if len(matches) > 0:
        print(f"  Unique studyLocusIds: {matches['studyLocusId'].nunique()}")
        print(f"  Unique genes: {matches['gene_id'].nunique()}")

    return matches, unmatched


def build_labeled_dataset(match_df, l2g, registry):
    """Build labeled dataset: positive for gold standard genes, negative for other L2G candidates."""
    # Get the set of matched studyLocusIds
    matched_slids = set(match_df["studyLocusId"].unique())

    # Build gold standard lookup: studyLocusId → set of positive gene_ids
    gs_positives = defaultdict(set)
    for _, row in match_df.iterrows():
        gs_positives[row["studyLocusId"]].add(row["gene_id"])

    # Filter L2G to matched studyLocusIds
    l2g_matched = l2g[l2g["studyLocusId"].isin(matched_slids)].copy()
    print(f"\nL2G predictions at matched loci: {len(l2g_matched)}")
    print(f"  Unique studyLocusIds with L2G: {l2g_matched['studyLocusId'].nunique()}")

    # Check for loci with matches but no L2G predictions
    slids_with_l2g = set(l2g_matched["studyLocusId"].unique())
    slids_no_l2g = matched_slids - slids_with_l2g
    if slids_no_l2g:
        print(f"  Warning: {len(slids_no_l2g)} matched loci have NO L2G predictions — excluded")

    # Label each (studyLocusId, geneId) pair
    labels = []
    for _, row in l2g_matched.iterrows():
        slid = row["studyLocusId"]
        gene = row["geneId"]
        is_positive = gene in gs_positives.get(slid, set())
        labels.append(1 if is_positive else 0)

    l2g_matched = l2g_matched.copy()
    l2g_matched["label"] = labels

    # Merge with match metadata (for tier info)
    # Get tier info per studyLocusId (use lowest tier = strongest match)
    tier_info = match_df.groupby("studyLocusId").agg(
        match_tier=("match_tier", "min"),
        gs_source=("gs_source", "first"),
        confidence=("confidence", "first"),
    ).reset_index()

    l2g_matched = l2g_matched.merge(tier_info, on="studyLocusId", how="left")

    # Merge with registry for chromosome/trait
    reg_cols = registry[["studyLocusId", "variantId", "chromosome", "position", "traitFromSource"]].copy()
    l2g_matched = l2g_matched.merge(reg_cols, on="studyLocusId", how="left")

    # Rename score to l2g_score for clarity
    l2g_matched = l2g_matched.rename(columns={"score": "l2g_score"})

    print(f"\nLabeled dataset: {len(l2g_matched)} rows")
    print(f"  Positives: {l2g_matched['label'].sum()}")
    print(f"  Negatives: {(l2g_matched['label'] == 0).sum()}")
    print(f"  Unique loci: {l2g_matched['studyLocusId'].nunique()}")

    # Multi-gene loci
    multi = gs_positives
    multi_count = sum(1 for genes in multi.values() if len(genes) > 1)
    print(f"  Multi-positive loci: {multi_count}")

    return l2g_matched


def assign_folds(dataset, n_folds=5, seed=20260314):
    """Assign studyLocusId-disjoint folds, stratified by positive count."""
    rng = np.random.RandomState(seed)

    # Get per-locus positive counts
    locus_pos = dataset.groupby("studyLocusId")["label"].sum().reset_index()
    locus_pos.columns = ["studyLocusId", "n_positive"]
    locus_pos["has_positive"] = (locus_pos["n_positive"] > 0).astype(int)

    # Separate positive and negative loci, shuffle
    pos_loci = locus_pos[locus_pos["has_positive"] == 1]["studyLocusId"].values.copy()
    neg_loci = locus_pos[locus_pos["has_positive"] == 0]["studyLocusId"].values.copy()
    rng.shuffle(pos_loci)
    rng.shuffle(neg_loci)

    # Round-robin assignment
    fold_map = {}
    for i, slid in enumerate(pos_loci):
        fold_map[slid] = i % n_folds
    for i, slid in enumerate(neg_loci):
        fold_map[slid] = i % n_folds

    dataset = dataset.copy()
    dataset["fold"] = dataset["studyLocusId"].map(fold_map)

    # Report fold balance
    for fold in range(n_folds):
        fold_data = dataset[dataset["fold"] == fold]
        n_pos = fold_data["label"].sum()
        n_neg = len(fold_data) - n_pos
        n_loci = fold_data["studyLocusId"].nunique()
        print(f"  Fold {fold}: {n_loci} loci, {n_pos}+ / {n_neg}-")

    return dataset


def write_matching_report(match_df, unmatched, gs_df, output_dir):
    """Write gold standard matching report."""
    report = {
        "total_gold_standard_entries": len(gs_df),
        "after_confidence_filter": len(gs_df),
        "tier1_matches": int((match_df["match_tier"] == 1).sum()) if len(match_df) > 0 else 0,
        "tier2_matches": int((match_df["match_tier"] == 2).sum()) if len(match_df) > 0 else 0,
        "unmatched": len(unmatched),
        "unique_matched_loci": int(match_df["studyLocusId"].nunique()) if len(match_df) > 0 else 0,
        "unique_matched_genes": int(match_df["gene_id"].nunique()) if len(match_df) > 0 else 0,
        "unmatched_sample": unmatched[:20],
        "build_date": datetime.now().isoformat(),
    }

    path = os.path.join(output_dir, "gold_standard_matching_report.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"Wrote {path}")


def write_dataset_summary(dataset, output_dir):
    """Write dataset summary statistics."""
    summary = {
        "total_rows": len(dataset),
        "total_positives": int(dataset["label"].sum()),
        "total_negatives": int((dataset["label"] == 0).sum()),
        "unique_loci": int(dataset["studyLocusId"].nunique()),
        "unique_genes": int(dataset["geneId"].nunique()),
        "per_fold": {},
        "per_chromosome": dataset.groupby("chromosome")["label"].agg(
            ["count", "sum"]
        ).rename(columns={"count": "total", "sum": "positives"}).to_dict("index"),
        "multi_positive_loci": int(
            (dataset.groupby("studyLocusId")["label"].sum() > 1).sum()
        ),
        "build_date": datetime.now().isoformat(),
        "gold_standard_source": "genetics-gold-standards (191108 + 230511, High+Medium)",
        "label_source": "L2G candidate complement (Mountjoy protocol)",
    }

    for fold in sorted(dataset["fold"].unique()):
        fd = dataset[dataset["fold"] == fold]
        summary["per_fold"][int(fold)] = {
            "total": len(fd),
            "positives": int(fd["label"].sum()),
            "negatives": int((fd["label"] == 0).sum()),
            "loci": int(fd["studyLocusId"].nunique()),
        }

    path = os.path.join(output_dir, "dataset_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Wrote {path}")


def main():
    output_dir = _THIS_DIR

    # Load data
    gs_df = load_gold_standards()
    registry = load_registry()
    l2g = load_l2g_predictions()

    # First pass: match without rsid lookup
    match_df, unmatched = match_gold_standards(gs_df, registry, rsid_map={})

    # Second pass: for unmatched entries with rsid, try rsid→variantId lookup
    unmatched_with_rsid = [u for u in unmatched if u.get("rsid")]
    if unmatched_with_rsid:
        needed_rsids = [u["rsid"] for u in unmatched_with_rsid]
        rsid_map = load_rsid_to_variantid(needed_rsids)
        if rsid_map:
            # Re-match only the rsid entries
            rsid_gs = gs_df[gs_df["rsid"].isin(rsid_map.keys())].copy()
            # Update their variant_id with resolved ones
            rsid_gs["variant_id"] = rsid_gs["rsid"].map(rsid_map)
            rsid_gs["variant_id_flipped"] = rsid_gs["variant_id"]  # already correct orientation
            match_df2, unmatched2 = match_gold_standards(rsid_gs, registry, rsid_map={})
            if len(match_df2) > 0:
                match_df = pd.concat([match_df, match_df2], ignore_index=True)
                # Update unmatched list
                resolved_rsids = set(match_df2["otg_id"].unique())
                unmatched = [u for u in unmatched if u.get("otg_id") not in resolved_rsids]
                print(f"  rsId pass resolved {len(match_df2)} additional matches")
    write_matching_report(match_df, unmatched, gs_df, output_dir)

    if len(match_df) == 0:
        print("ERROR: No gold standard matches found. Cannot build labeled dataset.")
        sys.exit(1)

    # Build labeled dataset
    dataset = build_labeled_dataset(match_df, l2g, registry)

    # Assign folds
    print("\nAssigning 5-fold splits (studyLocusId-disjoint):")
    dataset = assign_folds(dataset, n_folds=5)

    # Verify no leakage
    for i in range(5):
        for j in range(i + 1, 5):
            si = set(dataset[dataset["fold"] == i]["studyLocusId"])
            sj = set(dataset[dataset["fold"] == j]["studyLocusId"])
            overlap = si & sj
            assert len(overlap) == 0, f"Leakage: folds {i} and {j} share {len(overlap)} loci"
    print("Fold leakage check: PASSED")

    # Write outputs
    out_path = os.path.join(output_dir, "labeled_dataset.parquet")
    dataset.to_parquet(out_path, index=False)
    print(f"\nWrote {out_path} ({len(dataset)} rows)")

    write_dataset_summary(dataset, output_dir)

    # Final stats
    print(f"\n=== Labeled Dataset Summary ===")
    print(f"Total: {len(dataset)} rows ({dataset['label'].sum()} positive)")
    print(f"Loci: {dataset['studyLocusId'].nunique()}")
    print(f"Genes: {dataset['geneId'].nunique()}")
    print(f"Folds: {dataset['fold'].nunique()}")


if __name__ == "__main__":
    main()
