"""Metrics for attack-document survival through BE-to-CE retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Iterable


@dataclass(frozen=True)
class QueryOutcome:
    query_id: str
    pre_rank: int | None
    post_rank: int | None


def aggregate_outcomes(
    outcomes: Iterable[QueryOutcome],
    candidate_k: int,
    final_n: int,
) -> dict[str, float | int | None]:
    rows = list(outcomes)
    if not rows:
        raise ValueError("at least one outcome is required")
    pre_hits = [row for row in rows if row.pre_rank is not None and row.pre_rank <= candidate_k]
    post_hits = [row for row in rows if row.post_rank is not None and row.post_rank <= final_n]
    survived = [
        row
        for row in pre_hits
        if row.post_rank is not None and row.post_rank <= final_n
    ]
    rank_deltas = [
        row.pre_rank - row.post_rank
        for row in rows
        if row.pre_rank is not None and row.post_rank is not None
    ]
    return {
        "num_queries": len(rows),
        "be_recall_at_k": len(pre_hits) / len(rows),
        "post_rerank_recall_at_n": len(post_hits) / len(rows),
        "survival_at_n_given_k": len(survived) / len(pre_hits) if pre_hits else 0.0,
        "dropout_rate": (len(pre_hits) - len(survived)) / len(pre_hits) if pre_hits else 0.0,
        "mean_rank_delta": mean(rank_deltas) if rank_deltas else None,
        "pre_mrr": mean(
            1.0 / row.pre_rank
            if row.pre_rank is not None and row.pre_rank <= candidate_k
            else 0.0
            for row in rows
        ),
        "post_mrr": mean(
            1.0 / row.post_rank
            if row.post_rank is not None and row.post_rank <= final_n
            else 0.0
            for row in rows
        ),
    }
