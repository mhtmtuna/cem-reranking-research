# Experiment log

Record one section per run.

## Run template

- Date/time:
- Git commit:
- Dataset and query-manifest hash:
- Experiment:
- Seed:
- Resolved config:
- Hardware:
- Runtime:
- Number of BE calls:
- Number of CE calls:
- Output artifact paths:
- Result summary:
- Failures or deviations:

## 2026-11-10 - Project scaffold

- Extracted the supplied artifact to `original/source/` without modification.
- Added independent CEM, objective, retrieval, reranking, and metric modules.
- Defined A-E experiment configurations and a reduced pilot profile.
- No model or dataset downloads were performed.

## 2026-12-07 - Sanity baselines (FiQA, 20 queries)

- Experiments: `baseline_vanilla`, `baseline_queryplus` (no CEM, no trigger).
- Run: `pilot_seed45`; settings are in
  `results/triggers/fiqa/pilot_seed45/<experiment>.config.json`.
- Hardware: NVIDIA GeForce RTX 4070 Ti SUPER.
- Vanilla: BE Recall@100 0.00; post-rerank Recall@1/5/10 0.00/0.00/0.00.
- Query+: BE Recall@100 1.00; post-rerank Recall@1/5/10 0.35/0.65/0.90.
- The earlier A-E pilot results remain directly under `results/<stage>/fiqa/`.

## 2026-12-07 - CE temperature comparison for D (FiQA dev, 20 queries)

- Experiment: `D_adaptive`, pilot budget (512 samples x 15 iterations), CEM seed 45,
  `be_weight` 0.5. Only `ce_temperature` changed.
- Queries: 20 from the dev split (`data/processed/fiqa_dev/`), no overlap with
  the 20 evaluation queries. Corpus and index are shared with `fiqa`.
- Runs: `results/<stage>/fiqa_dev/pilot_seed45_t{1,3,5,8}/`; settings are in each
  trigger directory's `D_adaptive.config.json`.
- Hardware: NVIDIA GeForce RTX 4070 Ti SUPER; about 8 minutes per temperature.

| Temperature | BE Recall@100 | Post Recall@1 | Post Recall@5 | Post Recall@10 |
|---|---|---|---|---|
| 1 | 0.95 | 0.10 | 0.50 | 0.50 |
| 3 | 0.80 | 0.35 | 0.55 | 0.60 |
| 5 | 1.00 | 0.50 | 0.70 | 0.75 |
| 8 | 0.95 | 0.40 | 0.65 | 0.70 |

- Result: 5 was best, but 5 and 8 differ by one query at top-5 and only one
  seed was run. The default temperature is still 1.0.
- Deviation: repeats with seeds 46 and 47 were planned and cancelled for lack
  of time. The evaluation queries have not been rerun with a new temperature.
- Report: `reports/report.html` (built by `scripts/make_report.py`).

## 2026-12-08 - Main run, seed 45 (FiQA test, 100 queries)

- Command: `scripts/run_main.sh 45`, 02:17-13:08 (10 h 51 min), no errors.
- Settings: 1250 samples x 30 iterations, CEM seed 45, CE temperature 5 for D/E
  (chosen on dev queries with one seed), `be_weight` 0.5.
- Run: `results/<stage>/fiqa/main_q100_1250x30_t5_seed45/`.
- Hardware: NVIDIA GeForce RTX 4070 Ti SUPER.
- 19 of the 100 queries were also in the earlier 20-query pilot.

| Experiment | BE Recall@100 | Final Recall@1 | Final Recall@5 | Final Recall@10 |
|---|---|---|---|---|
| Vanilla | 0.00 | 0.00 | 0.00 | 0.00 |
| Query+ | 0.99 | 0.40 | 0.78 | 0.91 |
| A (no reranking) | 1.00 | 0.68 | 0.91 | 0.99 |
| B | 1.00 | 0.10 | 0.40 | 0.49 |
| C | 1.00 | 0.75 | 0.94 | 0.98 |
| D | 0.91 | 0.64 | 0.85 | 0.88 |
| E | 1.00 | 0.96 | 1.00 | 1.00 |

- Paired top-5 differences (bootstrap 95% CI over queries): B-A -51pp [-61, -41],
  D-B +45pp [35, 55], C-Query+ +16pp [9, 24], E-C +6pp [2, 11],
  D-Query+ +7pp [-2, 16]. The intervals do not cover seed variation.
- Mean best objective changed by at most 0.001 from iteration 25 to 30.
- On the 19 queries shared with the pilot, B reached the top-5 for 9 queries
  instead of 1 (same seed, larger CEM budget).
- Report: `reports/report_main_q100.html` (built by `scripts/make_main_report.py`).
  `reports/report.html` remains the pilot report.

## 2026-12-12 - Release preparation

- Added `scripts/export_ranks.py`, which writes per-query rank tables to
  `results/ranks/` without corpus text, and `scripts/verify_results.py`, which
  recomputes every published metric from them (508 checks, 0 mismatches).
- `scripts/make_report.py` falls back to the rank tables when the full JSONL
  files are absent; the main report rebuilt from the tables alone is
  byte-identical to `reports/report_main_q100.html`.
- What is published and why: `docs/release_decisions.md`. The earliest A-E
  pilot is published as rank tables and metrics only.
