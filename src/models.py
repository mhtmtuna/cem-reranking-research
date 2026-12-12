"""Lazy-loading wrappers for the experiment's BE and CE models."""

from __future__ import annotations

from typing import Sequence

import numpy as np


class BiEncoderModel:
    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str | None = None,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                list(texts),
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

    def score_query_documents(
        self, query: str, documents: Sequence[str]
    ) -> np.ndarray:
        query_embedding = self.encode([query])[0]
        document_embeddings = self.encode(documents)
        return document_embeddings @ query_embedding


class CrossEncoderModel:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        use_fp16: bool = True,
        batch_size: int = 64,
    ) -> None:
        from FlagEmbedding import FlagReranker

        self.model = FlagReranker(model_name, use_fp16=use_fp16)
        self.batch_size = batch_size

    def score_query_documents(
        self, query: str, documents: Sequence[str]
    ) -> np.ndarray:
        pairs = [[query, document] for document in documents]
        scores = self.model.compute_score(
            pairs,
            batch_size=self.batch_size,
            normalize=False,
        )
        return np.atleast_1d(np.asarray(scores, dtype=np.float64))
