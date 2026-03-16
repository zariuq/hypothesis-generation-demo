"""build_v2_features.py — Phase 1B: Build WM-v2 evidence table with 7 feature families.

Extends the v1 3-channel evidence with distance, neighbourhood, credible-set confidence,
disaggregated coloc/E2G/VEP, and tested-vs-missing flags.

All extractions stream Platform partitions within 6GB memory using the same caching
pattern as build_wm_evidence.py.

Feature families and semantics are frozen in results/model_wm_v2/feature_manifest.json.
"""

import json
import math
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
    ds = pd.read_parquet(os.path.join(_THIS_DIR, "labeled_dataset.parquet"))
    print(f"Labeled dataset: {len(ds)} rows, {ds['studyLocusId'].nunique()} loci")
    return ds


def _cache_dir():
    d = os.path.join(_THIS_DIR, "results", "model_wm_v2")
    os.makedirs(d, exist_ok=True)
    return d


def _cache_path(name):
    return os.path.join(_cache_dir(), f"_cache_{name}.json")


def _save_cache(name, data):
    with open(_cache_path(name), "w") as f:
        json.dump(data, f)
    print(f"  Cached {name}: {len(data)} entries")


def _load_cache(name):
    path = _cache_path(name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    print(f"  Loaded cached {name}: {len(data)} entries")
    return data


# ---------------------------------------------------------------------------
# Family 1 + 2: Distance + Neighbourhood
# ---------------------------------------------------------------------------

def build_distance_features(dataset):
    """Extract distance-to-TSS and distance-to-footprint from variant.transcriptConsequences.

    Also extracts all gene distances per variant for neighbourhood features.
    Returns:
      dist_ev: dict (variantId, geneId) -> {dist_tss, dist_foot, consequence_score}
      all_genes_per_variant: dict variantId -> [(geneId, dist_tss, dist_foot)]
    """
    cached = _load_cache("distance")
    if cached is not None:
        dist_ev = {tuple(k.split("|")): v for k, v in cached["dist_ev"].items()}
        all_genes = cached["all_genes"]
        return dist_ev, all_genes

    print("\n--- Extracting distance features from variant.transcriptConsequences ---")
    var_dir = os.path.join(_PLATFORM_DIR, "variant")
    files = sorted(f for f in os.listdir(var_dir) if f.endswith(".parquet"))

    needed_variants = set(dataset["variantId"].unique())
    print(f"  Need {len(needed_variants)} unique variantIds")

    dist_ev = {}  # (variantId, geneId) -> {dist_tss, dist_foot, consequence_score}
    all_genes_per_variant = {}  # variantId -> [(geneId, dist_tss, dist_foot)]

    for i, fname in enumerate(files):
        fpath = os.path.join(var_dir, fname)
        pf = pq.ParquetFile(fpath)
        for batch in pf.iter_batches(
            batch_size=100,
            columns=["variantId", "transcriptConsequences"],
        ):
            vids = batch.column("variantId").to_pylist()
            if not any(v in needed_variants for v in vids):
                continue
            tcs_col = batch.column("transcriptConsequences").to_pylist()

            for row_idx in range(len(vids)):
                vid = vids[row_idx]
                if vid not in needed_variants:
                    continue
                tcs = tcs_col[row_idx]
                if not tcs:
                    continue

                genes_at_variant = []
                seen_genes = set()

                for tc in tcs:
                    if tc is None:
                        continue
                    gene = tc.get("targetId")
                    if not gene:
                        continue

                    dist_tss = tc.get("distanceFromTss")
                    dist_foot = tc.get("distanceFromFootprint")
                    cscore = tc.get("consequenceScore", 0.0) or 0.0

                    if dist_tss is None:
                        dist_tss = 999999999
                    if dist_foot is None:
                        dist_foot = 0  # inside gene body

                    dist_tss = abs(dist_tss)
                    dist_foot = abs(dist_foot)

                    key = (vid, gene)
                    if key not in dist_ev or cscore > dist_ev[key].get("consequence_score", 0):
                        dist_ev[key] = {
                            "dist_tss": dist_tss,
                            "dist_foot": dist_foot,
                            "consequence_score": cscore,
                        }

                    if gene not in seen_genes:
                        genes_at_variant.append((gene, dist_tss, dist_foot))
                        seen_genes.add(gene)

                if genes_at_variant:
                    if vid in all_genes_per_variant:
                        existing_genes = {g[0] for g in all_genes_per_variant[vid]}
                        for g in genes_at_variant:
                            if g[0] not in existing_genes:
                                all_genes_per_variant[vid].append(g)
                    else:
                        all_genes_per_variant[vid] = genes_at_variant
        del pf
        if (i + 1) % 5 == 0 or i == len(files) - 1:
            print(f"  ... {i+1}/{len(files)} variant partitions, {len(dist_ev)} (var,gene) pairs")

    print(f"  Distance: {len(dist_ev)} (variant,gene) pairs, {len(all_genes_per_variant)} variants with gene lists")

    # Cache
    cache_data = {
        "dist_ev": {f"{k[0]}|{k[1]}": v for k, v in dist_ev.items()},
        "all_genes": {vid: genes for vid, genes in all_genes_per_variant.items()},
    }
    _save_cache("distance", cache_data)

    return dist_ev, all_genes_per_variant


def compute_neighbourhood_features(dataset, dist_ev, all_genes_per_variant):
    """Compute neighbourhood-relative distance and gene counts.

    Returns DataFrame with columns:
      dist_tss_log, dist_foot_log, dist_tss_nbh,
      gene_count_lte_50k, gene_count_lte_100k, gene_count_lte_250k, gene_count_lte_500k
    """
    print("\n--- Computing neighbourhood features ---")
    rows = []

    for _, row in dataset.iterrows():
        vid = row["variantId"]
        gene = row["geneId"]

        info = dist_ev.get((vid, gene))
        all_genes = all_genes_per_variant.get(vid, [])

        if info:
            dist_tss = info["dist_tss"]
            dist_foot = info["dist_foot"]
            dist_tss_log = math.log(dist_tss + 1)
            dist_foot_log = math.log(dist_foot + 1)

            # Gene counts at distance thresholds
            gc_50k = sum(1 for _, _, df in all_genes if df <= 50000)
            gc_100k = sum(1 for _, _, df in all_genes if df <= 100000)
            gc_250k = sum(1 for _, _, df in all_genes if df <= 250000)
            gc_500k = sum(1 for _, _, df in all_genes if df <= 500000)

            # Neighbourhood-relative: how much closer is this gene than the closest?
            if all_genes:
                min_tss = min(t for _, t, _ in all_genes)
                dist_tss_nbh = math.log(min_tss + 1) - dist_tss_log
                # Positive means this gene IS the closest; negative means another gene is closer
            else:
                dist_tss_nbh = 0.0
        else:
            dist_tss_log = float("nan")
            dist_foot_log = float("nan")
            gc_50k = gc_100k = gc_250k = gc_500k = 0
            dist_tss_nbh = float("nan")

        rows.append({
            "studyLocusId": row["studyLocusId"],
            "geneId": gene,
            "dist_tss_log": dist_tss_log,
            "dist_foot_log": dist_foot_log,
            "dist_tss_nbh": dist_tss_nbh,
            "gene_count_lte_50k": gc_50k,
            "gene_count_lte_100k": gc_100k,
            "gene_count_lte_250k": gc_250k,
            "gene_count_lte_500k": gc_500k,
        })

    df = pd.DataFrame(rows)
    n_with_dist = df["dist_tss_log"].notna().sum()
    print(f"  Distance coverage: {n_with_dist}/{len(df)} rows ({100*n_with_dist/len(df):.1f}%)")
    return df


# ---------------------------------------------------------------------------
# Family 3: Credible-set confidence
# ---------------------------------------------------------------------------

def build_credset_confidence(dataset):
    """Extract credible-set scalar features: log10BF, purityMeanR2, sampleSize, finemappingMethod, n_95cs_variants."""
    cached = _load_cache("credset_conf")
    if cached is not None:
        return {k: v for k, v in cached.items()}

    print("\n--- Extracting credible-set confidence features ---")
    cs_dir = os.path.join(_PLATFORM_DIR, "credible_set")
    files = sorted(f for f in os.listdir(cs_dir) if f.endswith(".parquet"))
    labeled_slids = set(dataset["studyLocusId"].unique())

    # Scalar features per studyLocusId
    conf = {}  # studyLocusId -> {log10bf, purity, sample_size, is_susie}

    for i, fname in enumerate(files):
        table = pq.read_table(
            os.path.join(cs_dir, fname),
            columns=["studyLocusId", "credibleSetlog10BF", "purityMeanR2",
                      "sampleSize", "finemappingMethod", "locus"],
        )
        slid_col = table.column("studyLocusId")
        bf_col = table.column("credibleSetlog10BF")
        pur_col = table.column("purityMeanR2")
        ss_col = table.column("sampleSize")
        fm_col = table.column("finemappingMethod")
        locus_col = table.column("locus")

        for row_idx in range(len(table)):
            slid = slid_col[row_idx].as_py()
            if slid not in labeled_slids:
                continue
            if slid in conf:
                continue  # First match wins (one CS per studyLocusId)

            bf = bf_col[row_idx].as_py()
            pur = pur_col[row_idx].as_py()
            ss = ss_col[row_idx].as_py()
            fm = fm_col[row_idx].as_py() or ""

            # Count 95% CS variants
            locus_val = locus_col[row_idx].as_py()
            n_95cs = 0
            if locus_val:
                for v in locus_val:
                    if v and v.get("is95CredibleSet"):
                        n_95cs += 1

            conf[slid] = {
                "credibleset_log10bf": bf if bf is not None else float("nan"),
                "purity_mean_r2": pur if pur is not None else float("nan"),
                "log_sample_size": math.log(ss + 1) if ss is not None else float("nan"),
                "is_susie": 1 if "susie" in fm.lower() else 0,
                "n_95cs_variants": n_95cs,
            }

        del table
        if (i + 1) % 50 == 0 or i == len(files) - 1:
            print(f"  ... {i+1}/{len(files)} CS partitions, {len(conf)} loci matched")

    print(f"  Credible-set confidence: {len(conf)} loci")
    _save_cache("credset_conf", conf)
    return conf


# ---------------------------------------------------------------------------
# Family 4: Coloc disaggregated by QTL type
# ---------------------------------------------------------------------------

def build_coloc_disaggregated(dataset):
    """Extract per-QTL-type max H4 and count of QTL types."""
    cached = _load_cache("coloc_disagg")
    if cached is not None:
        return {tuple(k.split("|")): v for k, v in cached.items()}

    print("\n--- Extracting disaggregated colocalisation evidence ---")
    labeled_slids = set(dataset["studyLocusId"].unique())

    # Need slid_to_gene map (reuse from build_wm_evidence pattern)
    from build_wm_evidence import build_coloc_gene_map
    slid_to_gene = build_coloc_gene_map()

    coloc_dir = os.path.join(_PLATFORM_DIR, "colocalisation")
    files = sorted(f for f in os.listdir(coloc_dir) if f.endswith(".parquet"))

    # (leftStudyLocusId, geneId) -> {eqtl: maxH4, pqtl: maxH4, sqtl: maxH4}
    evidence = defaultdict(lambda: {"eqtl": 0.0, "pqtl": 0.0, "sqtl": 0.0})

    for i, fname in enumerate(files):
        pf = pq.ParquetFile(os.path.join(coloc_dir, fname))
        for batch in pf.iter_batches(
            batch_size=50000,
            columns=["leftStudyLocusId", "rightStudyLocusId", "rightStudyType", "h4"],
        ):
            lslids = batch.column("leftStudyLocusId").to_pylist()
            rslids = batch.column("rightStudyLocusId").to_pylist()
            rtypes = batch.column("rightStudyType").to_pylist()
            h4s = batch.column("h4").to_pylist()

            for j in range(len(lslids)):
                if lslids[j] not in labeled_slids:
                    continue
                rtype = rtypes[j]
                if rtype not in ("eqtl", "pqtl", "sqtl"):
                    continue
                gene = slid_to_gene.get(rslids[j])
                if not gene:
                    continue
                key = (lslids[j], gene)
                h4 = h4s[j] or 0.0
                evidence[key][rtype] = max(evidence[key][rtype], h4)

        del pf
        if (i + 1) % 5 == 0 or i == len(files) - 1:
            print(f"  ... {i+1}/{len(files)} coloc partitions, {len(evidence)} pairs")

    result = {}
    for k, v in evidence.items():
        result[k] = {
            "coloc_eqtl_h4": v["eqtl"],
            "coloc_pqtl_h4": v["pqtl"],
            "coloc_sqtl_h4": v["sqtl"],
            "coloc_n_qtl_types": sum(1 for x in v.values() if x > 0),
        }

    del slid_to_gene
    print(f"  Coloc disaggregated: {len(result)} (locus,gene) pairs")
    cache_data = {f"{k[0]}|{k[1]}": v for k, v in result.items()}
    _save_cache("coloc_disagg", cache_data)
    return result


# ---------------------------------------------------------------------------
# Family 5: E2G disaggregated
# ---------------------------------------------------------------------------

def build_e2g_disaggregated(dataset):
    """Extract E2G with interval count and datasource count."""
    cached = _load_cache("e2g_disagg")
    if cached is not None:
        return {tuple(k.split("|")): v for k, v in cached.items()}

    print("\n--- Extracting disaggregated E2G evidence ---")
    import bisect
    labeled_slids = set(dataset["studyLocusId"].unique())

    # Load 95% CS variant positions (reuse from build_wm_evidence)
    from build_wm_evidence import load_credset_variants
    slid_variants = load_credset_variants(labeled_slids)

    # Build chrom -> sorted list of (pos, slid)
    variants_by_chrom = defaultdict(list)
    for slid, variants in slid_variants.items():
        for chrom, pos in variants:
            variants_by_chrom[chrom].append((pos, slid))
    for chrom in variants_by_chrom:
        variants_by_chrom[chrom].sort()
    needed_chroms = set(variants_by_chrom.keys())

    e2g_dir = os.path.join(_PLATFORM_DIR, "enhancer_to_gene")
    files = sorted(f for f in os.listdir(e2g_dir) if f.endswith(".parquet"))

    # (slid, geneId) -> {max_score, n_intervals, datasources: set}
    evidence = defaultdict(lambda: {"max_score": 0.0, "n_intervals": 0, "datasources": set()})

    for i, fname in enumerate(files):
        pf = pq.ParquetFile(os.path.join(e2g_dir, fname))
        for batch in pf.iter_batches(
            batch_size=10000,
            columns=["chromosome", "start", "end", "geneId", "score", "datasourceId"],
        ):
            chroms = batch.column("chromosome").to_pylist()
            starts = batch.column("start").to_pylist()
            ends = batch.column("end").to_pylist()
            genes = batch.column("geneId").to_pylist()
            scores_col = batch.column("score").to_pylist()
            dsids = batch.column("datasourceId").to_pylist()

            for j in range(len(chroms)):
                chrom = chroms[j]
                if chrom not in needed_chroms:
                    continue
                start = starts[j]
                end = ends[j]
                gene_id = genes[j]
                score = scores_col[j] or 0.0
                dsid = dsids[j] or ""

                var_list = variants_by_chrom[chrom]
                lo = bisect.bisect_left(var_list, (start,))
                for k in range(lo, len(var_list)):
                    pos, slid = var_list[k]
                    if pos > end:
                        break
                    key = (slid, gene_id)
                    ev = evidence[key]
                    ev["max_score"] = max(ev["max_score"], score)
                    ev["n_intervals"] += 1
                    if dsid:
                        ev["datasources"].add(dsid)
        del pf
        if (i + 1) % 20 == 0 or i == len(files) - 1:
            print(f"  ... {i+1}/{len(files)} E2G partitions, {len(evidence)} pairs")

    result = {}
    for k, v in evidence.items():
        result[k] = {
            "e2g_max_score": v["max_score"],
            "e2g_n_intervals": v["n_intervals"],
            "e2g_datasource_count": len(v["datasources"]),
        }

    print(f"  E2G disaggregated: {len(result)} (locus,gene) pairs")
    cache_data = {f"{k[0]}|{k[1]}": v for k, v in result.items()}
    _save_cache("e2g_disagg", cache_data)
    del slid_variants
    return result


# ---------------------------------------------------------------------------
# Family 6: VEP disaggregated
# ---------------------------------------------------------------------------

def build_vep_disaggregated(dataset):
    """Extract VEP scores split by method + most severe consequence score."""
    cached = _load_cache("vep_disagg")
    if cached is not None:
        return {tuple(k.split("|")): v for k, v in cached.items()}

    print("\n--- Extracting disaggregated VEP evidence ---")
    var_dir = os.path.join(_PLATFORM_DIR, "variant")
    files = sorted(f for f in os.listdir(var_dir) if f.endswith(".parquet"))
    needed_variants = set(dataset["variantId"].unique())

    # (variantId, geneId) -> {vep_max, most_severe_consequence_score}
    vep_ev = {}
    # Per-variant most severe score (not gene-specific)
    variant_mscs = {}

    for i, fname in enumerate(files):
        fpath = os.path.join(var_dir, fname)
        pf = pq.ParquetFile(fpath)
        for batch in pf.iter_batches(
            batch_size=100,
            columns=["variantId", "variantEffect", "transcriptConsequences"],
        ):
            vids = batch.column("variantId").to_pylist()
            if not any(v in needed_variants for v in vids):
                continue
            ves = batch.column("variantEffect").to_pylist()
            tcs_list = batch.column("transcriptConsequences").to_pylist()

            for row_idx in range(len(vids)):
                vid = vids[row_idx]
                if vid not in needed_variants:
                    continue

                effects = ves[row_idx]
                if effects:
                    for eff in effects:
                        if eff is None:
                            continue
                        gene = eff.get("targetId")
                        score = eff.get("normalisedScore", 0.0) or 0.0
                        if not gene or score <= 0:
                            continue
                        key = (vid, gene)
                        if key not in vep_ev:
                            vep_ev[key] = {"vep_max_score": 0.0}
                        vep_ev[key]["vep_max_score"] = max(vep_ev[key]["vep_max_score"], score)

                tcs = tcs_list[row_idx]
                if tcs:
                    for tc in tcs:
                        if tc is None:
                            continue
                        gene = tc.get("targetId")
                        cscore = tc.get("consequenceScore", 0.0) or 0.0
                        if gene and cscore > 0:
                            key = (vid, gene)
                            if key not in vep_ev:
                                vep_ev[key] = {"vep_max_score": 0.0}
                            vep_ev[key]["vep_most_severe_score"] = max(
                                vep_ev[key].get("vep_most_severe_score", 0.0), cscore
                            )
        del pf
        if (i + 1) % 5 == 0 or i == len(files) - 1:
            print(f"  ... {i+1}/{len(files)} variant partitions, {len(vep_ev)} pairs")

    print(f"  VEP disaggregated: {len(vep_ev)} (variant,gene) pairs")
    cache_data = {f"{k[0]}|{k[1]}": v for k, v in vep_ev.items()}
    _save_cache("vep_disagg", cache_data)
    return vep_ev


# ---------------------------------------------------------------------------
# Merge all families
# ---------------------------------------------------------------------------

def merge_all_features(dataset, dist_ev, all_genes, credset_conf,
                       coloc_disagg, e2g_disagg, vep_disagg):
    """Merge all feature families into a single DataFrame keyed on (studyLocusId, geneId)."""
    print("\n--- Merging all feature families ---")

    # Start with distance + neighbourhood
    nbh_df = compute_neighbourhood_features(dataset, dist_ev, all_genes)

    # Load v1 scores for existing channels
    scores_v1 = pd.read_parquet(
        os.path.join(_THIS_DIR, "results", "model_b_wm", "scores.parquet"),
        columns=["studyLocusId", "geneId", "coloc_score", "e2g_score", "vep_score", "wm_score"],
    )

    # Start building feature table
    features = dataset[["studyLocusId", "geneId", "variantId", "label", "fold",
                         "l2g_score", "match_tier"]].copy()

    # Merge distance/neighbourhood
    features = features.merge(
        nbh_df[["studyLocusId", "geneId", "dist_tss_log", "dist_foot_log",
                 "dist_tss_nbh", "gene_count_lte_50k", "gene_count_lte_100k",
                 "gene_count_lte_250k", "gene_count_lte_500k"]],
        on=["studyLocusId", "geneId"],
        how="left",
    )

    # Merge v1 scores
    features = features.merge(scores_v1, on=["studyLocusId", "geneId"], how="left")
    for col in ["coloc_score", "e2g_score", "vep_score", "wm_score"]:
        features[col] = features[col].fillna(0.0)

    # Merge credible-set confidence (keyed on studyLocusId only) — vectorized
    cs_rows = []
    for slid in features["studyLocusId"].unique():
        conf = credset_conf.get(slid, {})
        cs_rows.append({
            "studyLocusId": slid,
            "credibleset_log10bf": conf.get("credibleset_log10bf", float("nan")),
            "purity_mean_r2": conf.get("purity_mean_r2", float("nan")),
            "log_sample_size": conf.get("log_sample_size", float("nan")),
            "is_susie": conf.get("is_susie", 0),
            "n_95cs_variants": conf.get("n_95cs_variants", 0),
        })
    cs_df = pd.DataFrame(cs_rows)
    features = features.merge(cs_df, on="studyLocusId", how="left")

    # Merge coloc disaggregated — vectorized via DataFrame
    coloc_rows = [{"studyLocusId": k[0], "geneId": k[1], **v} for k, v in coloc_disagg.items()]
    if coloc_rows:
        coloc_df = pd.DataFrame(coloc_rows)
        features = features.merge(coloc_df, on=["studyLocusId", "geneId"], how="left")
    for col in ["coloc_eqtl_h4", "coloc_pqtl_h4", "coloc_sqtl_h4", "coloc_n_qtl_types"]:
        if col not in features.columns:
            features[col] = 0.0
        features[col] = features[col].fillna(0.0)

    # Merge E2G disaggregated — vectorized
    e2g_rows = [{"studyLocusId": k[0], "geneId": k[1], **v} for k, v in e2g_disagg.items()]
    if e2g_rows:
        e2g_df = pd.DataFrame(e2g_rows)
        features = features.merge(e2g_df, on=["studyLocusId", "geneId"], how="left")
    for col in ["e2g_max_score", "e2g_n_intervals", "e2g_datasource_count"]:
        if col not in features.columns:
            features[col] = 0.0
        features[col] = features[col].fillna(0.0)

    # Merge VEP disaggregated — vectorized (keyed on variantId, geneId)
    vep_rows = [{"variantId": k[0], "geneId": k[1], **v} for k, v in vep_disagg.items()]
    if vep_rows:
        vep_df = pd.DataFrame(vep_rows)
        features = features.merge(vep_df, on=["variantId", "geneId"], how="left")
    for col in ["vep_max_score", "vep_most_severe_score"]:
        if col not in features.columns:
            features[col] = 0.0
        features[col] = features[col].fillna(0.0)

    # Family 7: Tested-vs-missing flags
    features["has_coloc"] = (features["coloc_score"] > 0).astype(int)
    features["has_e2g"] = (features["e2g_score"] > 0).astype(int)
    features["has_vep"] = (features["vep_score"] > 0).astype(int)
    features["has_distance"] = features["dist_tss_log"].notna().astype(int)

    # tested_no_coloc: ANY coloc evidence at this locus for OTHER genes, but not THIS gene
    locus_has_coloc = features.groupby("studyLocusId")["has_coloc"].max()
    features["_locus_has_coloc"] = features["studyLocusId"].map(locus_has_coloc)
    features["tested_no_coloc"] = ((features["_locus_has_coloc"] == 1) & (features["has_coloc"] == 0)).astype(int)
    features.drop(columns=["_locus_has_coloc"], inplace=True)

    # tested_no_e2g: similar
    locus_has_e2g = features.groupby("studyLocusId")["has_e2g"].max()
    features["_locus_has_e2g"] = features["studyLocusId"].map(locus_has_e2g)
    features["tested_no_e2g"] = ((features["_locus_has_e2g"] == 1) & (features["has_e2g"] == 0)).astype(int)
    features.drop(columns=["_locus_has_e2g"], inplace=True)

    print(f"\n  Final feature table: {features.shape}")
    return features


def print_coverage_report(features):
    """Print coverage statistics for each feature family."""
    print("\n=== Feature Coverage Report ===")

    families = {
        "Distance": ["dist_tss_log", "dist_foot_log"],
        "Neighbourhood": ["dist_tss_nbh", "gene_count_lte_50k"],
        "Credible-set": ["credibleset_log10bf", "purity_mean_r2", "n_95cs_variants"],
        "Coloc disagg": ["coloc_eqtl_h4", "coloc_pqtl_h4", "coloc_sqtl_h4"],
        "E2G disagg": ["e2g_max_score", "e2g_n_intervals", "e2g_datasource_count"],
        "VEP disagg": ["vep_max_score", "vep_most_severe_score"],
        "Tested flags": ["has_coloc", "has_e2g", "has_vep", "has_distance",
                         "tested_no_coloc", "tested_no_e2g"],
    }

    n = len(features)
    for family, cols in families.items():
        print(f"\n  {family}:")
        for col in cols:
            if col not in features.columns:
                print(f"    {col}: MISSING")
                continue
            if features[col].dtype == float:
                non_null = features[col].notna().sum()
                nonzero = (features[col].fillna(0) > 0).sum()
                print(f"    {col}: {non_null}/{n} non-null ({100*non_null/n:.1f}%), "
                      f"{nonzero}/{n} > 0 ({100*nonzero/n:.1f}%)")
            else:
                nonzero = (features[col] > 0).sum()
                print(f"    {col}: {nonzero}/{n} > 0 ({100*nonzero/n:.1f}%)")


def main():
    import gc
    dataset = load_labeled_dataset()

    # Family 1+2: Distance + Neighbourhood
    dist_ev, all_genes = build_distance_features(dataset)
    gc.collect()

    # Family 3: Credible-set confidence
    credset_conf = build_credset_confidence(dataset)
    gc.collect()

    # Family 4: Coloc disaggregated
    coloc_disagg = build_coloc_disaggregated(dataset)
    gc.collect()

    # Family 5: E2G disaggregated
    e2g_disagg = build_e2g_disaggregated(dataset)
    gc.collect()

    # Family 6: VEP disaggregated
    vep_disagg = build_vep_disaggregated(dataset)
    gc.collect()

    # Merge all
    features = merge_all_features(
        dataset, dist_ev, all_genes, credset_conf,
        coloc_disagg, e2g_disagg, vep_disagg,
    )

    # Coverage report
    print_coverage_report(features)

    # Verify
    assert len(features) == 4939, f"Expected 4939 rows, got {len(features)}"
    assert features[["studyLocusId", "geneId"]].duplicated().sum() == 0, "Duplicate rows!"

    # Save
    out_path = os.path.join(_cache_dir(), "features.parquet")
    features.to_parquet(out_path, index=False)
    print(f"\nWrote {out_path}")
    print(f"Shape: {features.shape}")
    print(f"Columns: {list(features.columns)}")


if __name__ == "__main__":
    main()
