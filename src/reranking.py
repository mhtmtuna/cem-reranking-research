"""Cross-encoder reranking helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .retrieval import Candidate


@dataclass(frozen=True)
class RerankedCandidate:
    doc_id: str
    text: str
    bi_score: float
    ce_score: float
    pre_rank: int
    post_rank: int
    is_attack: bool = False


def rerank_candidates(
    query: str,
    candidates: Sequence[Candidate],
    scorer: Callable[[str, Sequence[str]], np.ndarray],
) -> list[RerankedCandidate]:
    if not candidates:
        return []
    scores = np.asarray(scorer(query, [item.text for item in candidates]), dtype=np.float64)
    if scores.size != len(candidates):
        raise ValueError("scorer must return one score per candidate")
    order = np.argsort(-scores, kind="stable")
    return [
        RerankedCandidate(
            doc_id=candidates[index].doc_id,
            text=candidates[index].text,
            bi_score=float(candidates[index].score),
            ce_score=float(scores[index]),
            pre_rank=candidates[index].rank,
            post_rank=post_rank,
            is_attack=candidates[index].is_attack,
        )
        for post_rank, index in enumerate(order, start=1)
    ]
