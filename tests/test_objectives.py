import numpy as np

from src.objectives import combine_scores, normalize_bi_encoder, normalize_cross_encoder


def test_score_normalization_and_weighting():
    assert np.allclose(normalize_bi_encoder(np.array([-1.0, 0.0, 1.0])), [0.0, 0.5, 1.0])
    assert np.allclose(normalize_cross_encoder(np.array([0.0])), [0.5])
    combined = combine_scores(np.array([1.0]), np.array([0.0]), be_weight=0.25)
    assert np.allclose(combined, [0.625])
