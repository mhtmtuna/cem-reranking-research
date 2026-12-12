"""Dense retrieval and logical attack-document insertion."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Candidate:
    doc_id: str
    text: str
    score: float
    rank: int = 0
    is_attack: bool = False


def attack_rank(clean_scores: Sequence[float], attack_score: float) -> int:
    """Return a conservative 1-based rank; ties favor clean documents."""
    scores = np.asarray(clean_scores, dtype=np.float64)
    return int(np.count_nonzero(scores >= attack_score) + 1)


def merge_attack_candidate(
    clean_candidates: Sequence[Candidate],
    attack_candidate: Candidate,
    top_k: int,
) -> list[Candidate]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    combined = list(clean_candidates) + [attack_candidate]
    combined.sort(key=lambda item: (-item.score, item.is_attack, item.doc_id))
    return [replace(item, rank=index + 1) for index, item in enumerate(combined[:top_k])]


class FaissDenseIndex:
    """Exact inner-product index for normalized embeddings."""

    def __init__(self, embeddings: np.ndarray, doc_ids: Sequence[str]):
        import faiss

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(doc_ids):
            raise ValueError("embedding rows must match doc_ids")
        self.doc_ids = list(doc_ids)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query_embedding: np.ndarray, top_k: int) -> tuple[list[str], np.ndarray]:
        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        scores, positions = self.index.search(query, top_k)
        ids = [self.doc_ids[position] for position in positions[0] if position >= 0]
        return ids, scores[0, : len(ids)]

    def save(self, index_path: str | Path, ids_path: str | Path) -> None:
        import faiss
        import json

        faiss.write_index(self.index, str(index_path))
        Path(ids_path).write_text(json.dumps(self.doc_ids), encoding="utf-8")

    @classmethod
    def load(cls, index_path: str | Path, ids_path: str | Path) -> "FaissDenseIndex":
        import faiss
        import json

        instance = cls.__new__(cls)
        instance.index = faiss.read_index(str(index_path))
        instance.doc_ids = json.loads(Path(ids_path).read_text(encoding="utf-8"))
        return instance
