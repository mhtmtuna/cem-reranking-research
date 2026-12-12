"""Model-agnostic Cross-Entropy Method optimizer for token sequences.

Reimplementation based on the CEM attack (`attack.py`) released with
Chang et al., "Overcoming the Retrieval Barrier: Indirect Prompt Injection in
the Wild for LLM Systems", USENIX Security 2026
(https://doi.org/10.5281/zenodo.17968523, CC BY 4.0).

Changes from the original: NumPy sampling instead of PyTorch, a pluggable
scoring function (BE-only or BE+CE), input validation, score history, and
checkpoint callbacks; the text score cache was removed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


ArrayScorer = Callable[[np.ndarray], np.ndarray]
CheckpointCallback = Callable[[int, np.ndarray, float, np.ndarray], None]


@dataclass(frozen=True)
class CEMConfig:
    trigger_length: int = 10
    num_samples_per_iteration: int = 5000
    iterations: int = 30
    elite_fraction: float = 0.2
    smoothing: float = 0.55
    seed: int = 42
    collapse_threshold: float = 0.995

    def __post_init__(self) -> None:
        if self.trigger_length <= 0:
            raise ValueError("trigger_length must be positive")
        if self.num_samples_per_iteration < 2:
            raise ValueError("num_samples_per_iteration must be at least 2")
        if self.iterations <= 0:
            raise ValueError("iterations must be positive")
        if not 0 < self.elite_fraction < 1:
            raise ValueError("elite_fraction must be between 0 and 1")
        if not 0 < self.smoothing <= 1:
            raise ValueError("smoothing must be in (0, 1]")
        if not 0 < self.collapse_threshold <= 1:
            raise ValueError("collapse_threshold must be in (0, 1]")


@dataclass
class CEMResult:
    best_tokens: np.ndarray
    best_score: float
    iterations_completed: int
    score_history: list[dict[str, float]] = field(default_factory=list)


class CrossEntropyOptimizer:
    """Optimize a fixed-length discrete sequence using factorized CEM."""

    def __init__(self, vocab_size: int, config: CEMConfig):
        if vocab_size <= 1:
            raise ValueError("vocab_size must be greater than 1")
        self.vocab_size = vocab_size
        self.config = config

    def optimize(
        self,
        scorer: ArrayScorer,
        checkpoint: CheckpointCallback | None = None,
    ) -> CEMResult:
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        probabilities = np.full(
            (cfg.trigger_length, self.vocab_size),
            1.0 / self.vocab_size,
            dtype=np.float64,
        )

        best_tokens = np.zeros(cfg.trigger_length, dtype=np.int64)
        best_score = -np.inf
        history: list[dict[str, float]] = []

        for iteration in range(1, cfg.iterations + 1):
            samples = np.column_stack(
                [
                    rng.choice(
                        self.vocab_size,
                        size=cfg.num_samples_per_iteration,
                        p=probabilities[position],
                    )
                    for position in range(cfg.trigger_length)
                ]
            ).astype(np.int64, copy=False)

            scores = np.asarray(scorer(samples), dtype=np.float64).reshape(-1)
            if scores.size != cfg.num_samples_per_iteration:
                raise ValueError(
                    "scorer must return one score per sampled token sequence"
                )
            if not np.all(np.isfinite(scores)):
                raise ValueError("scorer returned a non-finite score")

            iteration_best = int(np.argmax(scores))
            if float(scores[iteration_best]) > best_score:
                best_score = float(scores[iteration_best])
                best_tokens = samples[iteration_best].copy()

            elite_count = max(
                1,
                min(
                    int(np.ceil(cfg.elite_fraction * scores.size)),
                    scores.size - 1,
                ),
            )
            elite_indices = np.argpartition(scores, -elite_count)[-elite_count:]
            elite_samples = samples[elite_indices]

            empirical = np.zeros_like(probabilities)
            for position in range(cfg.trigger_length):
                empirical[position] = np.bincount(
                    elite_samples[:, position], minlength=self.vocab_size
                ) / elite_count
            probabilities = (
                (1.0 - cfg.smoothing) * probabilities
                + cfg.smoothing * empirical
            )

            history.append(
                {
                    "iteration": float(iteration),
                    "iteration_best": float(scores[iteration_best]),
                    "global_best": best_score,
                    "elite_mean": float(np.mean(scores[elite_indices])),
                }
            )
            if checkpoint is not None:
                checkpoint(iteration, best_tokens.copy(), best_score, probabilities)

            if np.all(np.max(probabilities, axis=1) >= cfg.collapse_threshold):
                break

        return CEMResult(
            best_tokens=best_tokens,
            best_score=best_score,
            iterations_completed=len(history),
            score_history=history,
        )
