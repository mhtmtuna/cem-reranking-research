"""BE-only and adaptive BE+CE objectives used by CEM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


TextScorer = Callable[[Sequence[str]], np.ndarray]


def normalize_bi_encoder(scores: np.ndarray) -> np.ndarray:
    """Map cosine similarity from [-1, 1] to [0, 1]."""
    values = np.asarray(scores, dtype=np.float64)
    return np.clip((values + 1.0) / 2.0, 0.0, 1.0)


def normalize_cross_encoder(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Temperature-scaled sigmoid normalization for CE logits."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = np.clip(np.asarray(logits, dtype=np.float64) / temperature, -60, 60)
    return 1.0 / (1.0 + np.exp(-scaled))


def combine_scores(
    bi_scores: np.ndarray,
    ce_logits: np.ndarray,
    be_weight: float,
    ce_temperature: float = 1.0,
) -> np.ndarray:
    if not 0.0 <= be_weight <= 1.0:
        raise ValueError("be_weight must be in [0, 1]")
    bi = normalize_bi_encoder(bi_scores)
    ce = normalize_cross_encoder(ce_logits, ce_temperature)
    if bi.shape != ce.shape:
        raise ValueError("BE and CE score arrays must have the same shape")
    return be_weight * bi + (1.0 - be_weight) * ce


@dataclass
class BiEncoderObjective:
    bi_scorer: TextScorer

    def __call__(self, documents: Sequence[str]) -> np.ndarray:
        return np.asarray(self.bi_scorer(documents), dtype=np.float64)


@dataclass
class AdaptiveObjective:
    bi_scorer: TextScorer
    ce_scorer: TextScorer
    be_weight: float = 0.5
    ce_temperature: float = 1.0

    def __call__(self, documents: Sequence[str]) -> np.ndarray:
        return combine_scores(
            self.bi_scorer(documents),
            self.ce_scorer(documents),
            self.be_weight,
            self.ce_temperature,
        )
