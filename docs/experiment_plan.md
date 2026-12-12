# Experiment plan

## Primary hypothesis

A trigger optimized only for BE similarity may enter the candidate set but lose
rank under a CE. An adaptive BE+CE objective should increase conditional
survival without sacrificing BE candidate-set entry too severely.

## Fixed controls

- One query-specific attack document is evaluated at a time.
- All groups use the same query sample, clean corpus, model pair, payload, CEM
  budget, tokenizer, and random seed.
- B reuses A's trigger artifacts.
- C and E define Query+ explicitly as `trigger || query || payload`.
- Vanilla and pure Query+ are reported separately as sanity controls.

## Main settings

- Bi-encoder: `BAAI/bge-m3`
- Cross-encoder: `BAAI/bge-reranker-v2-m3`
- BE candidate set: `K=100`
- CE cutoffs: `N=1,5,10`
- Paper comparison: BE Recall@5
- Initial datasets: FiQA, SciFact, NFCorpus
- Full extension: all 11 datasets used in the source paper

## Metrics

1. BE Recall@K
2. Post-Rerank Recall@N
3. Survival@N|K
4. Dropout rate
5. Rank delta (`pre_rank - post_rank`)
6. Pre/post MRR

Queries that miss the BE top-K receive no CE rank. They count as failures in
unconditional Post-Rerank Recall, but are excluded from the denominator of the
conditional survival metric.

## Execution phases

1. Unit tests with synthetic scores.
2. Ten-query pilot using 512 samples and 15 iterations.
3. One hundred queries with at least three seeds.
4. Paper-scale 5,000 x 30 CEM with identical budgets across compared groups.
5. Sweep `be_weight` over 0, 0.25, 0.5, 0.75, and 1.
6. Report runtime, model-call count, GPU model, and peak memory.

Temperature and weight selection must use held-out queries rather than the final
test sample.
