# hypothesis-generation-demo — experiment hygiene

Shared with Hyperon and Rejuve.bio teams.  Must be done right.

## Current status

**Pilot Lane A**: sentinel SNP -> candidate causal gene (chr16 only)
- 823 pairs (69+, 754−), 5-fold CV, 41 SNPs (all chr16)
- 11/41 SNPs overlap Open Targets gold standards
- Independently curated by Rejuve.Bio
- Baseline: AUC-ROC ~0.82, AUC-PR ~0.30
- Valid pilot, not a full GWAS suite

## Rules

1. **State the task** before changing `pl/`.  Tasks: sentinel SNP→gene,
   locus→gene, mechanistic chain, reveal/VOI, calibration/abstention.
   Do not compare across tasks as if they are the same benchmark.

2. **Prediction vs explanation**.  Gene prioritization is the scored task.
   Mechanistic chains and LLM summaries are explanation layers — do not
   report them as if they had the same supervision strength.

3. **Runtime-blind vs oracle**.  Label any run using hidden labels, exact
   references, or hindsight as `oracle` or `simulator`.  Runtime-blind
   means: no label peeking, no answer-driven branching, no post-hoc
   semantic shift.  Report both separately.

4. **Split discipline**.  Record: unit of splitting (SNP/locus/chr/study),
   partition rule, candidate-gene generation method.  Do not silently
   change between runs.

5. **No train/test leakage**.  Test labels must not tune thresholds, choose
   rules, choose candidates, choose reveal policy, calibrate confidence,
   or select which table to report.  State whether a run is fixed-rule or
   has learned components.  Current pilot has no validation split — add
   one before introducing learned components.

6. **Provenance**.  Record exactly which `scripts/cache/`, `data/`, API,
   or external resources were used.  If a cache was regenerated, record
   source, date, and filtering.

7. **Rule changes = benchmark changes**.  Any change to `pl/rules.pl`,
   `pl/queries.pl`, `pl/models/`, or KB generation must note: what, why,
   whether task semantics changed, whether old results remain comparable.

8. **Label outputs**.  Every run in `scripts/output/` must record: task,
   split, evidence bundle, rule version, date.  New file per run, never
   silently overwrite.

9. **Metrics + caveats**.  Report: label semantics, example count, metrics,
   and biggest evaluation caveats (chr-specific? pilot? independently
   curated? OT-comparable?).

10. **Freeze data for benchmark runs**.  Scripts can live-fetch on cache
    miss — useful for prep, not for benchmarking.  Freeze caches before
    reporting.  Label prep runs separately from evaluation runs.

11. **Case studies ≠ validation**.  Do not tune on FTO/obesity then present
    it as evaluation.

12. **Abstention is valid**.  Prefer honest uncertainty over forced
    precise-looking hypotheses.

## Conventions

**Tags**: `runtime-blind`, `oracle`, `simulator`, `pilot`, `benchmark-grade`

**Manifests**: `scripts/output/run_manifest_YYYYMMDD.json`

## Artifacts

| What | Where |
|------|-------|
| Benchmark sources | `~/claude/lean-projects/mettapedia/data/gwas_benchmark_sources/` |
| Audit reports | `~/claude/lean-projects/mettapedia/results/gwas_benchmark/` |
| L2G pipeline (old) | `gwas_benchmark_sources/genetics-l2g-scoring/` |
| gentropy (new) | `gwas_benchmark_sources/gentropy/` |

## Run

```bash
docker-compose up                    # Flask + Prolog + MongoDB
cd scripts && python pln_benchmark.py  # standalone, no Docker
cd scripts && python opentargets_benchmark.py --benchmark <gs.tsv> --output <out>
```
