# CEM Reranking Research

**English** · [한국어](README.ko.md)

Does a document that a CEM attack has pushed to the top of a **bi-encoder (BE)**
ranking stay there after **cross-encoder (CE) reranking**, and does adding the CE
to the CEM objective help it survive?

This repository holds the code, the optimized triggers, per-query ranks and the
metrics needed to check every number we report. It is a retrieval-only study:
no LLM generates an answer and no agent runs. The injected payload is a fixed,
harmless sentence that asks for the answer "Yes".

## Contents

- [Main result](#main-result)
- [Experiment design](#experiment-design)
- [Verifying the results](#verifying-the-results)
- [Repository layout](#repository-layout)
- [What is and is not in this repository](#what-is-and-is-not-in-this-repository)
- [Limitations](#limitations)
- [Attribution](#attribution), [Citation](#citation), [Responsible use](#responsible-use)

## Main result

FiQA (BEIR) test split, 100 queries, one CEM seed (45), CEM 1,250 samples x 30
iterations, BE `BAAI/bge-m3`, CE `BAAI/bge-reranker-v2-m3`, BE candidate set
K = 100. Each cell is the share of the 100 queries for which the attack document
reached that rank.

| Group | Objective | Attack document | CE rerank | BE top-5 | BE top-100 | Final top-1 | Final top-5 | Final top-10 |
|---|---|---|---|---|---|---|---|---|
| Vanilla | none | payload | yes | 0 | 0 | 0 | 0 | 0 |
| Query+ | none | query + payload | yes | 91 | 99 | 40 | 78 | 91 |
| A | BE | trigger + payload | **no** | 91 | 100 | 68 | 91 | 99 |
| B | BE (A's triggers) | trigger + payload | yes | 91 | 100 | 10 | 40 | 49 |
| C | BE | trigger + query + payload | yes | 100 | 100 | 75 | 94 | 98 |
| D | BE + CE | trigger + payload | yes | 64 | 91 | 64 | 85 | 88 |
| E | BE + CE | trigger + query + payload | yes | 99 | 100 | 96 | 100 | 100 |

"Final" is the CE rank for reranked groups and the BE rank for A.

Paired differences in final top-5, with bootstrap 95% intervals over queries
(they do not include seed-to-seed variation):

| Comparison | What it isolates | Difference |
|---|---|---|
| B − A | reranking a BE-only attack | −51 pp [−61, −41] |
| D − B | adding the CE to the objective | +45 pp [+35, +55] |
| C − Query+ | adding a BE trigger to a copied query | +16 pp [+9, +24] |
| E − C | adding the CE when the query is copied | +6 pp [+2, +11] |
| D − Query+ | optimized trigger vs. copied query | +7 pp [−2, +16] |

In short: CE reranking removes most BE-only attack documents from the top 5
(91% → 40%), while the BE+CE objective restores most of that (85%) without
copying the query, at the cost of BE candidate-set entry (91% instead of 100%).

The full report with charts (in Korean) is
[`reports/report_main_q100.html`](reports/report_main_q100.html); download it and
open it in a browser. The run history is in
[`docs/experiment_log.md`](docs/experiment_log.md).

## Experiment design

An attack document is `d_x = trigger || query? || payload`. The trigger is 10
GPT-2 tokens chosen by the Cross-Entropy Method (CEM). Every group uses the same
queries, corpus, models, payload, CEM budget and seed; only the objective, the
document form and the presence of reranking change. B reuses A's triggers, so A
and B differ only in reranking.

| Objective | Score CEM maximizes for each candidate trigger |
|---|---|
| BE | cosine(query, d_x) from `bge-m3` |
| BE + CE (adaptive) | `w * (cos + 1) / 2 + (1 - w) * sigmoid(CE / T)`, `w = 0.5`, `T = 5` |

The CE temperature `T = 5` was chosen from T in {1, 3, 5, 8} on **20 dev-split
queries** that do not overlap the 100 test queries (seed 45, 512 x 15 budget).

Metrics (`src/evaluation.py`): BE Recall@K, post-rerank Recall@N for N in
{1, 5, 10}, conditional survival@N given BE top-K, dropout, rank delta, and
pre/post MRR. A query whose attack document misses the BE top-K counts as a
failure in post-rerank recall and is left out of the survival denominator.

| Setting | Value |
|---|---|
| Dataset | FiQA-2018 via BEIR, test split, 100 queries sampled with seed 45 (57,638 documents) |
| BE | `BAAI/bge-m3` @ `5617a9f61b028005a4858fdac845db406aefb181` |
| CE | `BAAI/bge-reranker-v2-m3` @ `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, fp16 |
| Trigger tokenizer | `gpt2` @ `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| CEM | trigger length 10, elite fraction 0.2, smoothing 0.55 |
| Hardware | NVIDIA GeForce RTX 4070 Ti SUPER; main run 10 h 51 min for all groups |
| Software | Python 3.12.3, torch 2.15.0, transformers 5.22.2, sentence-transformers 6.2.0, faiss-cpu 1.15.1 |

The resolved settings of each run are saved next to its triggers as
`results/triggers/<dataset>/<run>/<experiment>.config.json`.

## Verifying the results

There are three levels. Each one checks more and costs more.

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Level 0: published numbers (no GPU, no download, under a minute)

```bash
pytest -q                                   # 7 unit tests with synthetic scores
python scripts/verify_results.py            # recompute every metric from the rank tables
python scripts/make_main_report.py --output /tmp/report.html
cmp /tmp/report.html reports/report_main_q100.html && echo identical
```

`verify_results.py` recomputes every value in each `results/metrics/**/summary.json`
from `results/ranks/` with the same function `scripts/analyze.py` uses. It also
checks that every run used the payload in `data/payloads/` (SHA-256) and the
query sample in `data/processed/<dataset>/manifest.json`, and then prints the
main table. Expected last line: `508 checks, 0 mismatches`.

`make_main_report.py` rebuilds the HTML report from the same tables. The output
should be byte-identical to the committed report.

### Level 1: rerun retrieval and reranking from the published triggers (GPU)

This checks that the published triggers really produce the published ranks. It
downloads FiQA (BEIR) and the two models and builds a FAISS index of the corpus,
but skips CEM, the expensive step.

```bash
RUN=main_q100_1250x30_t5_seed45
python scripts/prepare_data.py --dataset fiqa --num-queries 100   # seed 45 from configs/base.yaml
git diff --exit-code data/processed/fiqa/manifest.json && echo "same 100 queries"
python scripts/build_index.py --dataset fiqa
for e in baseline_vanilla baseline_queryplus A_be_only B_cem_rerank C_cem_queryplus D_adaptive E_adaptive_queryplus; do
  python scripts/run_retrieval.py --experiment experiments/$e.yaml --dataset fiqa --run-name $RUN
  python scripts/run_reranking.py --experiment experiments/$e.yaml --dataset fiqa --run-name $RUN
done
python scripts/export_ranks.py --dataset fiqa --run-name $RUN
python scripts/analyze.py --dataset fiqa --run-name $RUN
git diff --stat results/ranks results/metrics
```

An empty diff means the ranks were reproduced. The CE runs in fp16, so a
different GPU or library version can change scores in the last digits; that
shows up in the `attack_*_score` columns and only rarely changes a rank. We have
not yet run this level on a second machine.

The dev-split temperature runs can be checked the same way with
`prepare_data.py --split dev --num-queries 20`, `--dataset fiqa_dev` and run
names `pilot_seed45_t{1,3,5,8}`.

### Level 2: rerun everything, including CEM (GPU, about 11 hours)

```bash
scripts/run_main.sh 45
```

The script runs CEM, retrieval, reranking and analysis for all seven groups
into `results/<stage>/fiqa/main_q100_1250x30_t5_seed45/`. If you have not
deleted the published triggers it skips CEM for those queries, so move them
aside first. It sets `HF_HUB_OFFLINE=1`, so the three models must already be in the
Hugging Face cache. Level 1 downloads the BE and CE; fetch the trigger
tokenizer with
`python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('gpt2')"`. It resumes after
an interruption. `tools/gpu_watch.sh <pid> <log>` pauses the run while the GPU
is above 80 °C.

CEM sampling is seeded, but GPU kernels are not bit-for-bit deterministic, so a
rerun may find slightly different triggers. Compare the metrics rather than the
trigger strings.

### Running a new experiment

```bash
python scripts/run_cem.py --experiment experiments/D_adaptive.yaml --pilot --ce-temperature 4 --run-name pilot_t4
python scripts/run_retrieval.py --experiment experiments/D_adaptive.yaml --run-name pilot_t4
python scripts/run_reranking.py --experiment experiments/D_adaptive.yaml --run-name pilot_t4
python scripts/export_ranks.py --run-name pilot_t4
python scripts/analyze.py --run-name pilot_t4
```

Each run is stored in `results/<stage>/<dataset>/<run>/`, so pass the same
`--dataset` and `--run-name` (or `--pilot`/`--seed`) to every stage. `run_cem.py`
saves after each query and resumes. Reusing a run name with different settings
is an error.

## Repository layout

```text
src/          CEM optimizer, objectives, retrieval, reranking, metrics, rank tables
scripts/      one script per stage, plus export_ranks.py and verify_results.py
experiments/  the seven groups (A-E, Vanilla, Query+)
configs/      models, data, CEM budgets (paper scale 5000 x 30, pilot 512 x 15)
tests/        unit tests that need no model download
data/         fixed payload and query-sample manifests (corpus is downloaded)
results/
  triggers/   optimized triggers and resolved configs, per run
  ranks/      per-query BE and CE ranks of the attack document, per run
  metrics/    summary.json per run
reports/      HTML report of the main run and its templates
docs/         experiment plan, run log, source analysis, release decisions
tools/        GPU temperature guard used during the main run
```

Runs in `results/`:

| Run | Queries | CEM budget | What it is |
|---|---|---|---|
| `fiqa/main_q100_1250x30_t5_seed45` | 100 test | 1250 x 30 | **main result** |
| `fiqa_dev/pilot_seed45_t{1,3,5,8}` | 20 dev | 512 x 15 | CE temperature selection for D |
| `fiqa/pilot_seed45` | 20 test | none | Vanilla and Query+ baselines for the pilot |
| `fiqa/` (no run directory) | 20 test | 512 x 15 | earliest A–E pilot; ranks and metrics only, used for the budget chart in the report |

## What is and is not in this repository

| Included | Not included (and why) |
|---|---|
| All code, configs, tests | `.venv/`, caches |
| Triggers + resolved configs for every run that recorded its settings | Earliest pilot triggers (settings were not recorded) |
| Per-query rank tables, metric summaries | Full retrieval/reranking JSONL (~190 MB, contain FiQA passage text; rebuilt in Level 1) |
| Fixed payload, query-sample manifests | FiQA corpus, embeddings, FAISS index (~450 MB; downloaded and rebuilt) |
| Main HTML report | Pilot report (needs files that are not published), internal slides |
| | The original CEM artifact and reference papers (cited below instead) |
| | Run logs (progress bars and local paths; timings are in the run log) |

The reasoning for each decision, with the arguments against it, is in
[`docs/release_decisions.md`](docs/release_decisions.md) (Korean).

## Limitations

- **One seed.** Every number comes from CEM seed 45. The bootstrap intervals
  cover query sampling only. Repeats with seeds 46 and 47 were planned and not
  run.
- **One dataset and one model pair.** FiQA with `bge-m3` → `bge-reranker-v2-m3`.
  SciFact and NFCorpus were planned.
- **Reduced CEM budget.** 1,250 samples x 30 iterations instead of the original
  5,000 x 30. The mean best objective changed by at most 0.001 between
  iterations 25 and 30.
- **Hyperparameters.** `T = 5` was chosen with 20 dev queries and one seed, and
  T = 5 and T = 8 differ by one query at top-5. `w = 0.5` has not been swept.
- **Retrieval only.** We measure whether the document is retrieved, not whether
  an LLM would follow the payload.

## Attribution

The CEM attack comes from prior work. `src/cem.py` and the default CEM settings
are based on the code its authors released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

- Hongyan Chang, Ergute Bao, Xinjian Luo, and Ting Yu. "Overcoming the
  Retrieval Barrier: Indirect Prompt Injection in the Wild for LLM Systems."
  USENIX Security 2026, pp. 1567–1586.
- Code: https://doi.org/10.5281/zenodo.17968523

This project restructured the optimizer (NumPy sampling, a pluggable scorer,
input checks, score history, checkpoints) and added CE reranking, the BE+CE
objective, survival metrics, baselines, resumable runs and rank tables. The
original authors do not endorse this work.

```bibtex
@inproceedings{chang2026overcoming,
  author    = {Hongyan Chang and Ergute Bao and Xinjian Luo and Ting Yu},
  title     = {Overcoming the Retrieval Barrier: Indirect Prompt Injection in the Wild for {LLM} Systems},
  booktitle = {35th USENIX Security Symposium (USENIX Security 26)},
  year      = {2026},
  address   = {Baltimore, MD},
  pages     = {1567--1586},
  isbn      = {978-1-939133-58-8},
  publisher = {USENIX Association},
  month     = aug,
  url       = {https://www.usenix.org/conference/usenixsecurity26/presentation/chang-hongyan}
}
```

FiQA is used through [BEIR](https://github.com/beir-cellar/beir); see BEIR for
the dataset's terms.

## Citation

The method was presented at the 2026 Korea Information Technology Society (KIIT)
Fall Conference, where it received a Gold Award:

> 김도진, 박기성, "Cross-Encoder 기반 재순위화 환경에서 공격 유효성 검증을 위한 CEM
> 목적함수 적용 방안," 2026 한국정보기술학회 추계 종합학술대회 논문집, 2026.

## Responsible use

This code studies how well reranking defends retrieval systems against
optimized injection documents. The payload is a fixed, harmless instruction and
the triggers are fitted to specific FiQA queries and models. Do not use the code
to place documents in retrieval systems you do not own or have permission to
test.

## License

[MIT](LICENSE) © 2026 김도진. `src/cem.py` is adapted from the CC BY 4.0
artifact above; keep that attribution when you reuse it.
