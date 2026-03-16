"""build_wm_evidence.py — Build Model B (WM-unsupervised) evidence from Platform 25.12.

Three independent evidence channels:
  1. Colocalisation: GWAS locus colocalises with eQTL/pQTL for gene
     Join: coloc.rightStudyLocusId → credible_set.studyLocusId → study.geneId
  2. E2G: 95% credible set variant falls in enhancer-to-gene interval
  3. VEP: lead variant has coding/regulatory consequence for gene

Fusion: noisy-OR across channels.
"""

import json
import os
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PLATFORM_DIR = os.path.normpath(os.path.join(
    _THIS_DIR, "..", "..",
    "..", "lean-projects", "mettapedia", "data",
    "gwas_benchmark_sources", "opentargets_platform_25.12",
))


def load_labeled_dataset():
    """Load the labeled dataset from Step 2."""
    ds = pd.read_parquet(os.path.join(_THIS_DIR, "labeled_dataset.parquet"))
    print(f"Labeled dataset: {len(ds)} rows, {ds['studyLocusId'].nunique()} loci")
    return ds


# ---------------------------------------------------------------------------
# Channel 1: Colocalisation
# ---------------------------------------------------------------------------

def build_coloc_gene_map():
    """Build rightStudyLocusId → geneId mapping via credible_set → study.

    For QTL credible sets, the studyId encodes the gene (study.geneId).
    """
    print("\n--- Building coloc gene map ---")

    # Load study geneId for QTL types
    study_dir = os.path.join(_PLATFORM_DIR, "study")
    sf = [f for f in os.listdir(study_dir) if f.endswith(".parquet")][0]
    study = pq.read_table(
        os.path.join(study_dir, sf),
        columns=["studyId", "studyType", "geneId"],
    ).to_pandas()
    qtl_study = study[study["studyType"].isin(["eqtl", "pqtl", "sqtl"])]
    study_to_gene = dict(zip(qtl_study["studyId"], qtl_study["geneId"]))
    print(f"  QTL study→gene map: {len(study_to_gene)} entries")

    # Load credible_set studyLocusId → studyId for QTL types
    cs_dir = os.path.join(_PLATFORM_DIR, "credible_set")
    files = sorted(f for f in os.listdir(cs_dir) if f.endswith(".parquet"))
    slid_to_gene = {}

    for i, fname in enumerate(files):
        t = pq.read_table(
            os.path.join(cs_dir, fname),
            columns=["studyLocusId", "studyId", "studyType"],
        ).to_pandas()
        qtl = t[t["studyType"].isin(["eqtl", "pqtl", "sqtl"])]
        for slid, sid in zip(qtl["studyLocusId"], qtl["studyId"]):
            gene = study_to_gene.get(sid)
            if gene:
                slid_to_gene[slid] = gene
        del t, qtl
        if (i + 1) % 50 == 0:
            print(f"  ... {i+1}/{len(files)} credible_set partitions")

    print(f"  rightStudyLocusId→gene map: {len(slid_to_gene)} entries")
    return slid_to_gene


def build_coloc_evidence(labeled_slids, slid_to_gene):
    """Extract colocalisation evidence for labeled loci.

    Returns dict: (leftStudyLocusId, geneId) → max H4 score.
    """
    print("\n--- Extracting colocalisation evidence ---")
    coloc_dir = os.path.join(_PLATFORM_DIR, "colocalisation")
    files = sorted(f for f in os.listdir(coloc_dir) if f.endswith(".parquet"))

    evidence = defaultdict(float)  # (slid, geneId) → max H4
    n_records = 0
    n_matched = 0

    for i, fname in enumerate(files):
        t = pq.read_table(
            os.path.join(coloc_dir, fname),
            columns=["leftStudyLocusId", "rightStudyLocusId", "rightStudyType", "h4"],
        ).to_pandas()
        # Filter to our GWAS loci
        t = t[t["leftStudyLocusId"].isin(labeled_slids)]
        # Filter to QTL right-hand side
        t = t[t["rightStudyType"].isin(["eqtl", "pqtl", "sqtl"])]
        n_records += len(t)

        for _, row in t.iterrows():
            gene = slid_to_gene.get(row["rightStudyLocusId"])
            if gene:
                key = (row["leftStudyLocusId"], gene)
                h4 = row.get("h4", 0.0) or 0.0
                evidence[key] = max(evidence[key], h4)
                n_matched += 1

        if (i + 1) % 5 == 0:
            print(f"  ... {i+1}/{len(files)} coloc partitions, {n_matched} matches")

    print(f"  Coloc: {n_records} QTL records at our loci, {len(evidence)} (locus,gene) pairs with evidence")
    return dict(evidence)


# ---------------------------------------------------------------------------
# Channel 2: E2G (enhancer-to-gene)
# ---------------------------------------------------------------------------

def load_credset_variants(labeled_slids):
    """Load 95% credible set variant positions for labeled loci.

    Returns dict: studyLocusId → list of (chromosome, position) for 95% CS variants.
    """
    print("\n--- Loading 95% credible set variants ---")
    cs_dir = os.path.join(_PLATFORM_DIR, "credible_set")
    files = sorted(f for f in os.listdir(cs_dir) if f.endswith(".parquet"))

    slid_variants = defaultdict(list)  # slid → [(chr, pos), ...]

    for i, fname in enumerate(files):
        # Use pyarrow directly to avoid pandas memory explosion on nested structs
        table = pq.read_table(
            os.path.join(cs_dir, fname),
            columns=["studyLocusId", "chromosome", "locus"],
        )
        # Filter to our loci using pyarrow compute
        slid_col = table.column("studyLocusId")
        chr_col = table.column("chromosome")
        locus_col = table.column("locus")

        for row_idx in range(len(table)):
            slid = slid_col[row_idx].as_py()
            if slid not in labeled_slids:
                continue
            chrom = chr_col[row_idx].as_py()
            locus_val = locus_col[row_idx].as_py()
            if not locus_val:
                continue
            for variant in locus_val:
                if variant and variant.get("is95CredibleSet"):
                    vid = variant.get("variantId", "")
                    parts = vid.split("_")
                    if len(parts) >= 2:
                        try:
                            pos = int(parts[1])
                            slid_variants[slid].append((chrom, pos))
                        except ValueError:
                            pass
        del table
        if (i + 1) % 50 == 0:
            print(f"  ... {i+1}/{len(files)} credible_set partitions")

    n_total = sum(len(v) for v in slid_variants.values())
    print(f"  95% CS variants: {n_total} across {len(slid_variants)} loci")
    return dict(slid_variants)


def build_e2g_evidence(labeled_slids, slid_variants):
    """Extract E2G evidence: does any 95% CS variant fall in an E2G interval?

    Streaming approach: process E2G partitions in small batches, check overlaps
    on-the-fly against a per-chromosome variant index. Never load full E2G into memory.

    Returns dict: (studyLocusId, geneId) → max E2G score.
    """
    print("\n--- Extracting E2G evidence ---")
    e2g_dir = os.path.join(_PLATFORM_DIR, "enhancer_to_gene")
    files = sorted(f for f in os.listdir(e2g_dir) if f.endswith(".parquet"))

    # Build chrom → sorted list of (pos, slid) for fast overlap checking
    variants_by_chrom = defaultdict(list)  # chrom → [(pos, slid)]
    for slid, variants in slid_variants.items():
        for chrom, pos in variants:
            variants_by_chrom[chrom].append((pos, slid))
    for chrom in variants_by_chrom:
        variants_by_chrom[chrom].sort()
    needed_chroms = set(variants_by_chrom.keys())
    print(f"  Need chromosomes: {sorted(needed_chroms)}")
    print(f"  Variant index: {sum(len(v) for v in variants_by_chrom.values())} entries")

    evidence = defaultdict(float)
    n_hits = 0

    # Stream E2G partitions in batches of 10k rows
    print(f"  Streaming {len(files)} E2G partitions...")
    for i, fname in enumerate(files):
        pf = pq.ParquetFile(os.path.join(e2g_dir, fname))
        for batch in pf.iter_batches(
            batch_size=10000,
            columns=["chromosome", "start", "end", "geneId", "score"],
        ):
            chroms = batch.column("chromosome").to_pylist()
            starts = batch.column("start").to_pylist()
            ends = batch.column("end").to_pylist()
            genes = batch.column("geneId").to_pylist()
            scores_col = batch.column("score").to_pylist()
            for j in range(len(chroms)):
                chrom = chroms[j]
                if chrom not in needed_chroms:
                    continue
                start = starts[j]
                end = ends[j]
                gene_id = genes[j]
                score = scores_col[j] or 0.0
                # Check all CS variants on this chromosome in [start, end]
                # Binary search for first variant >= start
                import bisect
                var_list = variants_by_chrom[chrom]
                lo = bisect.bisect_left(var_list, (start,))
                for k in range(lo, len(var_list)):
                    pos, slid = var_list[k]
                    if pos > end:
                        break
                    key = (slid, gene_id)
                    evidence[key] = max(evidence[key], score)
                    n_hits += 1
        del pf
        if (i + 1) % 20 == 0 or i == len(files) - 1:
            print(f"  ... {i+1}/{len(files)} E2G partitions, {len(evidence)} pairs, {n_hits} hits")

    print(f"  E2G: {len(evidence)} (locus,gene) pairs with evidence, {n_hits} interval hits")
    return dict(evidence)


# ---------------------------------------------------------------------------
# Channel 3: VEP (variant effect prediction)
# ---------------------------------------------------------------------------

def build_vep_evidence(dataset):
    """Extract VEP evidence from variant.variantEffect for lead variants.

    Uses variantEffect (compact) instead of transcriptConsequences (huge nested struct).
    Returns dict: (variantId, geneId) → max normalised score.
    """
    print("\n--- Extracting VEP evidence ---")
    var_dir = os.path.join(_PLATFORM_DIR, "variant")
    files = sorted(f for f in os.listdir(var_dir) if f.endswith(".parquet"))

    needed_variants = set(dataset["variantId"].unique())
    print(f"  Need {len(needed_variants)} unique variantIds")

    evidence = {}  # (variantId, geneId) → max score

    for i, fname in enumerate(files):
        table = pq.read_table(
            os.path.join(var_dir, fname),
            columns=["variantId", "variantEffect"],
        )
        vid_col = table.column("variantId")
        ve_col = table.column("variantEffect")
        for row_idx in range(len(table)):
            vid = vid_col[row_idx].as_py()
            if vid not in needed_variants:
                continue
            effects = ve_col[row_idx].as_py()
            if not effects:
                continue
            for eff in effects:
                if eff is None:
                    continue
                gene = eff.get("targetId")
                score = eff.get("normalisedScore", 0.0) or 0.0
                if gene and score > 0:
                    key = (vid, gene)
                    evidence[key] = max(evidence.get(key, 0.0), score)
        del table
        if (i + 1) % 5 == 0 or i == len(files) - 1:
            print(f"  ... {i+1}/{len(files)} variant partitions, {len(evidence)} pairs")

    print(f"  VEP: {len(evidence)} (variant,gene) pairs with consequence scores")
    return evidence


# ---------------------------------------------------------------------------
# Fusion and scoring
# ---------------------------------------------------------------------------

def noisy_or(probs):
    """Noisy-OR fusion: P = 1 - prod(1 - p_i)."""
    result = 1.0
    for p in probs:
        result *= (1.0 - p)
    return 1.0 - result


def score_model_b(dataset, coloc_ev, e2g_ev, vep_ev):
    """Score each (studyLocusId, geneId) pair using noisy-OR fusion."""
    print("\n--- Scoring Model B ---")

    scores = []
    channel_hits = {"coloc": 0, "e2g": 0, "vep": 0, "any": 0}

    for _, row in dataset.iterrows():
        slid = row["studyLocusId"]
        gene = row["geneId"]
        vid = row["variantId"]

        # Channel scores (capped at 0.99 to avoid log(0) issues)
        coloc_score = min(coloc_ev.get((slid, gene), 0.0), 0.99)
        e2g_score = min(e2g_ev.get((slid, gene), 0.0), 0.99)
        vep_score = min(vep_ev.get((vid, gene), 0.0), 0.99)

        channels = []
        if coloc_score > 0:
            channels.append(coloc_score)
            channel_hits["coloc"] += 1
        if e2g_score > 0:
            channels.append(e2g_score)
            channel_hits["e2g"] += 1
        if vep_score > 0:
            channels.append(vep_score)
            channel_hits["vep"] += 1

        if channels:
            channel_hits["any"] += 1
            fused = noisy_or(channels)
        else:
            fused = 0.0

        scores.append({
            "studyLocusId": slid,
            "geneId": gene,
            "coloc_score": coloc_score,
            "e2g_score": e2g_score,
            "vep_score": vep_score,
            "wm_score": fused,
            "n_channels": len(channels),
        })

    scores_df = pd.DataFrame(scores)

    print(f"\n  Channel coverage (row-level):")
    print(f"    Coloc: {channel_hits['coloc']}/{len(dataset)} ({100*channel_hits['coloc']/len(dataset):.1f}%)")
    print(f"    E2G:   {channel_hits['e2g']}/{len(dataset)} ({100*channel_hits['e2g']/len(dataset):.1f}%)")
    print(f"    VEP:   {channel_hits['vep']}/{len(dataset)} ({100*channel_hits['vep']/len(dataset):.1f}%)")
    print(f"    Any:   {channel_hits['any']}/{len(dataset)} ({100*channel_hits['any']/len(dataset):.1f}%)")

    # Per-locus coverage
    locus_any = scores_df[scores_df["n_channels"] > 0]["studyLocusId"].nunique()
    n_loci = scores_df["studyLocusId"].nunique()
    print(f"  Locus coverage: {locus_any}/{n_loci} ({100*locus_any/n_loci:.1f}%)")

    return scores_df


def _cache_path(name):
    return os.path.join(_THIS_DIR, "results", "model_b_wm", f"_cache_{name}.json")


def _save_cache(name, ev_dict):
    os.makedirs(os.path.dirname(_cache_path(name)), exist_ok=True)
    # Keys are tuples — serialize as list of [key_parts..., value]
    rows = [[*k, v] for k, v in ev_dict.items()]
    with open(_cache_path(name), "w") as f:
        json.dump(rows, f)
    print(f"  Cached {name}: {len(rows)} entries")


def _load_cache(name, key_len=2):
    path = _cache_path(name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = json.load(f)
    ev = {tuple(r[:key_len]): r[key_len] for r in rows}
    print(f"  Loaded cached {name}: {len(ev)} entries")
    return ev


def main():
    import gc
    dataset = load_labeled_dataset()
    labeled_slids = set(dataset["studyLocusId"].unique())

    # Channel 1: Colocalisation (cached)
    coloc_ev = _load_cache("coloc")
    if coloc_ev is None:
        slid_to_gene = build_coloc_gene_map()
        coloc_ev = build_coloc_evidence(labeled_slids, slid_to_gene)
        _save_cache("coloc", coloc_ev)
        del slid_to_gene
    gc.collect()

    # Channel 2: E2G (cached)
    e2g_ev = _load_cache("e2g")
    if e2g_ev is None:
        slid_variants = load_credset_variants(labeled_slids)
        e2g_ev = build_e2g_evidence(labeled_slids, slid_variants)
        _save_cache("e2g", e2g_ev)
        del slid_variants
    gc.collect()

    # Channel 3: VEP (cached)
    vep_ev = _load_cache("vep")
    if vep_ev is None:
        vep_ev = build_vep_evidence(dataset)
        _save_cache("vep", vep_ev)
    gc.collect()

    # Score
    scores = score_model_b(dataset, coloc_ev, e2g_ev, vep_ev)

    # Merge with labeled dataset
    result = dataset.merge(
        scores[["studyLocusId", "geneId", "coloc_score", "e2g_score", "vep_score", "wm_score", "n_channels"]],
        on=["studyLocusId", "geneId"],
        how="left",
    )
    result["wm_score"] = result["wm_score"].fillna(0.0)

    # Save scores
    out_dir = os.path.join(_THIS_DIR, "results", "model_b_wm")
    os.makedirs(out_dir, exist_ok=True)

    scores_path = os.path.join(out_dir, "scores.parquet")
    result.to_parquet(scores_path, index=False)
    print(f"\nWrote {scores_path}")

    # Save coverage report
    coverage = {
        "total_rows": len(dataset),
        "total_loci": int(dataset["studyLocusId"].nunique()),
        "coloc_pairs": len(coloc_ev),
        "e2g_pairs": len(e2g_ev),
        "vep_pairs": len(vep_ev),
        "row_coverage": {
            "coloc": int((result["coloc_score"] > 0).sum()),
            "e2g": int((result["e2g_score"] > 0).sum()),
            "vep": int((result["vep_score"] > 0).sum()),
            "any": int((result["n_channels"] > 0).sum()),
        },
        "locus_coverage": {
            "coloc": int(result[result["coloc_score"] > 0]["studyLocusId"].nunique()),
            "e2g": int(result[result["e2g_score"] > 0]["studyLocusId"].nunique()),
            "vep": int(result[result["vep_score"] > 0]["studyLocusId"].nunique()),
            "any": int(result[result["n_channels"] > 0]["studyLocusId"].nunique()),
        },
        "build_date": datetime.now().isoformat(),
    }
    cov_path = os.path.join(out_dir, "coverage.json")
    with open(cov_path, "w") as f:
        json.dump(coverage, f, indent=2)
    print(f"Wrote {cov_path}")


if __name__ == "__main__":
    main()
