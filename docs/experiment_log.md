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

## 2026-12-12 - BE weight x CE temperature grid for D (FiQA dev, 20 queries)

- Command: `scripts/run_dev_grid.sh` (pilot budget 512 x 15, seed 45, `D_adaptive`).
- Grid: `be_weight` in {0.2, 0.5, 0.8} x `ce_temperature` in {1, 5, 10}. The
  w=0.5 runs with T=1 and T=5 are the existing `pilot_seed45_t1`/`_t5`; the
  others are `results/<stage>/fiqa_dev/pilot_seed45_w{20,50,80}_t{1,5,10}/`.
- Selection rule, fixed before any grid result was seen:
  1. Rank by final (post-rerank) top-5 on the 20 dev queries; break ties by
     final top-1, then by BE top-100.
  2. One query is 5 pp. Unless the best combination beats the current setting
     (w=0.5, T=5) by at least 2 queries (10 pp) at top-5, keep w=0.5, T=5 and do
     not rerun the main test-set D/E runs.
  3. Otherwise rerun D and E on the 100 test queries with the selected values
     (about 6.5 h) and report both the old and new settings.
- Grid result: best w=0.2, T=5 (top-5 80%, top-1 40%, BE top-100 85%) vs.
  w=0.5, T=5 (70%, 50%, 100%); +10 pp at top-5 (3 queries gained, 1 lost),
  exactly the threshold of rule 2. Table: `scripts/summarize_dev_grid.py`.
- Follow-up, decided after seeing the grid (so not covered by the rule above):
  w in {0.15, 0.25, 0.3} at T=5, same dev queries and budget
  (`WEIGHTS='0.15 0.25 0.3' TEMPS=5 scripts/run_dev_grid.sh`). Because it searches
  near the observed best on the same 20 queries, its best value is optimistic.
- Follow-up result (T=5): w=0.15 65% / 0.2 80% / 0.25 75% / 0.3 80% / 0.5 70% at
  final top-5; BE top-100 80 / 85 / 90 / 90 / 100. w=0.2-0.3 form a plateau of
  75-80%. By the tie-break (top-1 45% vs 40%), w=0.3 ranks first.

## 2026-12-12/13 - Main run, D and E with w=0.3, T=5 (FiQA test, 100 queries)

- Command: `scripts/run_main_adaptive.sh 0.3 5 45`, 22:38-05:00 (6 h 22 min), no
  errors. `tools/gpu_watch.sh` ran alongside; peak 70 C, never paused.
- Run: `results/<stage>/fiqa/main_q100_1250x30_w30_t5_seed45/` (D, E only; the
  other groups do not use the CE score).
- D: BE top-100 89%, final top-1/5/10 64/89/89% (w=0.5: 91%, 64/85/88%). All 89
  queries that entered the BE top-100 reached the final top-5.
- E: BE top-100 100%, final top-1/5/10 96/99/100% (w=0.5: 96/100/100%).
- Paired top-5 (bootstrap 95% CI over queries): D(w=0.3) - D(w=0.5) +4 pp [-1, 10];
  D(w=0.3) - B +49 pp [39, 59]; D(w=0.3) - Query+ +11 pp [2, 20];
  E(w=0.3) - E(w=0.5) -1 pp [-3, 0].
- Mean best objective changed by at most 0.0011 from iteration 25 to 30.
- All runs, figures and tables: `reports/summary/` (`scripts/make_summary.py`).
