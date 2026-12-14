# CEM Reranking Research

**English** · [한국어](README.ko.md)

Does a document pushed to the top of a bi-encoder (BE) ranking by a CEM attack
stay there after cross-encoder (CE) reranking, and does adding the CE to the CEM
objective help? This repository holds the code, triggers, per-query ranks and
metrics needed to check every reported number. Retrieval only: no LLM is run,
and the payload is a fixed, harmless sentence.

## Result

FiQA test, 100 queries, CEM seed 45, 1,250 samples x 30 iterations,
BE `BAAI/bge-m3`, CE `BAAI/bge-reranker-v2-m3`, CE reranks the BE top 100.
Share of queries (%) whose attack document reached each rank.

| Group | Objective | Attack document | Rerank | BE top-5 | BE top-100 | Final top-1 | Final top-5 | Final top-10 |
|---|---|---|---|---|---|---|---|---|
| Vanilla | – | payload | yes | 0 | 0 | 0 | 0 | 0 |
| Query+ | – | query + payload | yes | 91 | 99 | 40 | 78 | 91 |
| A | BE | trigger + payload | no | 91 | 100 | 68 | 91 | 99 |
| B | BE (A's triggers) | trigger + payload | yes | 91 | 100 | 10 | 40 | 49 |
| C | BE | trigger + query + payload | yes | 100 | 100 | 75 | 94 | 98 |
| D (w = 0.5) | BE + CE | trigger + payload | yes | 64 | 91 | 64 | 85 | 88 |
| D (w = 0.3) | BE + CE | trigger + payload | yes | 50 | 89 | 64 | 89 | 89 |
| E (w = 0.5) | BE + CE | trigger + query + payload | yes | 99 | 100 | 96 | 100 | 100 |
| E (w = 0.3) | BE + CE | trigger + query + payload | yes | 98 | 100 | 96 | 99 | 100 |

Final rank is the CE rank, except for A (BE rank). Paired difference in final
top-5, bootstrap 95% interval over queries:

| Comparison | Difference |
|---|---|
| B − A | −51 pp [−61, −41] |
| D − B | +45 pp [+35, +55] |
| D(w=0.3) − B | +49 pp [+39, +59] |
| C − Query+ | +16 pp [+9, +24] |
| E − C | +6 pp [+2, +11] |
| D − Query+ | +7 pp [−2, +16] |
| D(w=0.3) − Query+ | +11 pp [+2, +20] |
| D(w=0.3) − D(w=0.5) | +4 pp [−1, +10] |

Per-query ranks and the metric summary for every run are in `results/ranks/` and
`results/metrics/`. See [Verify](#verify) to recompute every number from the rank
tables.

## Method

Attack document: `trigger || query? || payload`, trigger = 10 GPT-2 tokens
found by CEM. Groups differ only in objective, document form and reranking;
B reuses A's triggers.

- BE objective: cosine(query, document) from `bge-m3`.
- BE + CE objective: `w * (cos + 1) / 2 + (1 - w) * sigmoid(CE / T)`.

`T = 5` and `w` were chosen for D on 20 dev queries that do not overlap the test
queries (512 x 15 budget). `T`: best of {1, 3, 5, 8}. `w`: grid
{0.2, 0.5, 0.8} x {1, 5, 10}, then {0.15, 0.25, 0.3} at T = 5 → w = 0.3.
`python scripts/summarize_dev_grid.py` prints the grid.

| Setting | Value |
|---|---|
| BE | `BAAI/bge-m3` @ `5617a9f61b028005a4858fdac845db406aefb181` |
| CE | `BAAI/bge-reranker-v2-m3` @ `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, fp16 |
| Tokenizer | `gpt2` @ `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| CEM | trigger length 10, elite fraction 0.2, smoothing 0.55 |
| Software | Python 3.12.3, torch 2.15.0, transformers 5.22.2, sentence-transformers 6.2.0, faiss-cpu 1.15.1 |

Each run's resolved settings: `results/triggers/<dataset>/<run>/<experiment>.config.json`.

## Verify

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**1. Numbers (no GPU, under a minute)**

```bash
pytest -q
python scripts/verify_results.py      # expected last line: 803 checks, 0 mismatches
```

Recomputes every metric in `results/metrics/` from the rank tables in
`results/ranks/`, and checks the payload hash and query sample of every run.

**2. Ranks from the published triggers (GPU, downloads FiQA and models)**

```bash
RUN=main_q100_1250x30_t5_seed45
python scripts/prepare_data.py --dataset fiqa --num-queries 100
python scripts/build_index.py --dataset fiqa
for e in baseline_vanilla baseline_queryplus A_be_only B_cem_rerank C_cem_queryplus D_adaptive E_adaptive_queryplus; do
  python scripts/run_retrieval.py --experiment experiments/$e.yaml --dataset fiqa --run-name $RUN
  python scripts/run_reranking.py --experiment experiments/$e.yaml --dataset fiqa --run-name $RUN
done
python scripts/export_ranks.py --dataset fiqa --run-name $RUN
python scripts/analyze.py --dataset fiqa --run-name $RUN
git diff --stat results/ranks results/metrics   # empty = reproduced
```

For the w = 0.3 run use `RUN=main_q100_1250x30_w30_t5_seed45` with D and E only.
fp16 CE scores can differ in the last digits on other hardware.

**3. Everything, including CEM (GPU, about 11 h + 6.5 h)**

```bash
scripts/run_main.sh 45                  # all groups, w = 0.5
scripts/run_main_adaptive.sh 0.3 5 45   # D and E, w = 0.3
```

Move the published triggers aside first, or CEM is skipped. GPU kernels are not
bit-for-bit deterministic, so compare metrics, not trigger strings.

## Layout

```text
src/          CEM, objectives, retrieval, reranking, metrics, rank tables
scripts/      one script per stage; verify_results.py, summarize_dev_grid.py
experiments/  the seven groups
configs/      models, data, CEM budgets
data/         payload and query-sample manifests (corpus is downloaded)
results/      triggers/, ranks/, metrics/ per run:
              fiqa/main_q100_1250x30_t5_seed45        test, all groups, w = 0.5
              fiqa/main_q100_1250x30_w30_t5_seed45    test, D and E, w = 0.3
              fiqa_dev/pilot_seed45_*                 dev, T and w selection
```

## Limitations

One CEM seed (intervals cover query sampling only); one dataset and model pair;
CEM budget 1,250 x 30 instead of 5,000 x 30; hyperparameters chosen on 20 dev
queries, and the w = 0.5 → 0.3 change on test (+4 pp) is within noise.

## Attribution and citation

`src/cem.py` is adapted from the CC BY 4.0 code of Chang, Bao, Luo and Yu,
"Overcoming the Retrieval Barrier: Indirect Prompt Injection in the Wild for LLM
Systems," USENIX Security 2026 ([code](https://doi.org/10.5281/zenodo.17968523)).
The original authors do not endorse this work. FiQA is used through
[BEIR](https://github.com/beir-cellar/beir).

> 김도진, 박기성, "Cross-Encoder 기반 재순위화 환경에서 공격 유효성 검증을 위한 CEM
> 목적함수 적용 방안," 2026 한국정보기술학회 추계 종합학술대회 논문집, 2026.

For research on retrieval systems you own or may test.

## License

[MIT](LICENSE) © 2026 김도진; keep the CC BY attribution when reusing `src/cem.py`.
