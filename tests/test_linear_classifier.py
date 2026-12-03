import numpy as np
import pytest

from src.reid.linear_classifier import (
    candidate_probabilities,
    cosine_similarity,
    fit_logistic,
    match_probabilities,
)


def test_cosine_similarity_normalizes_inputs() -> None:
    query = np.array([1.0, 0.0])
    gallery = np.array([[2.0, 0.0], [0.0, 3.0], [-1.0, 0.0]])

    similarities = cosine_similarity(query, gallery)

    assert similarities.shape == (3,)
    assert np.allclose(similarities, [1.0, 0.0, -1.0])


def test_fit_separates_similarities() -> None:
    similarities = np.linspace(-1.0, 1.0, 200)
    labels = (similarities > 0.2).astype(int)

    weights, bias = fit_logistic(similarities, labels)
    probabilities = match_probabilities(similarities, weights, bias)

    assert weights[0] > 0
    assert np.mean((probabilities > 0.5) == labels) > 0.95
    assert np.all(np.diff(probabilities) > 0)


def test_candidate_probabilities_rank_three_candidates() -> None:
    similarities = np.linspace(-1.0, 1.0, 200)
    labels = (similarities > 0.0).astype(int)
    weights, bias = fit_logistic(similarities, labels)
    query = np.array([1.0, 0.0])
    candidates = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])

    probabilities = candidate_probabilities(query, candidates, weights, bias)

    assert probabilities.shape == (3,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert probabilities[0] > probabilities[1] > probabilities[2]


def test_fit_requires_both_classes() -> None:
    with pytest.raises(ValueError, match="正负样本"):
        fit_logistic([0.1, 0.2, 0.3], [1, 1, 1])


def test_dimension_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="维度"):
        cosine_similarity(np.array([1.0, 0.0]), np.array([[1.0, 0.0, 0.0]]))
