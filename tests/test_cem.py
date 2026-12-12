import numpy as np

from src.cem import CEMConfig, CrossEntropyOptimizer


def test_cem_converges_on_additive_token_objective():
    target = np.array([1, 2, 3])
    config = CEMConfig(
        trigger_length=3,
        num_samples_per_iteration=256,
        iterations=20,
        elite_fraction=0.1,
        smoothing=0.7,
        seed=7,
    )

    def scorer(samples: np.ndarray) -> np.ndarray:
        return np.sum(samples == target, axis=1).astype(float)

    result = CrossEntropyOptimizer(vocab_size=5, config=config).optimize(scorer)
    assert np.array_equal(result.best_tokens, target)
    assert result.best_score == 3.0
