"""手算指标、排序口径及输入边界。"""

import numpy as np
import pytest

from src.reid.features import cosine_distance
from src.reid.metrics import evaluate_rank


def test_hand_computed_map_and_skipped_query():
    result = evaluate_rank(
        np.array([[0, 1, 2, 3, 4], [0, 2, 1, 3, 4], [0, 1, 2, 3, 4]]),
        [1, 2, 99],
        [2, 1, 0, 7, 8],
        [0, 0, 0],
        [1, 1, 1, 1, 1],
        "market1501",
    )
    assert result.mAP == 0.75
    np.testing.assert_array_equal(result.cmc, [0.5, 1, 1, 1, 1])
    assert (result.num_valid_query, result.num_skipped_query) == (2, 1)
    assert result.as_metrics() == {"mAP": 0.75, "rank1": 0.5, "rank5": 1.0, "rank10": None}


def test_same_camera_filter_and_cmc_padding():
    result = evaluate_rank(
        np.array([[0, 1, 2], [2, 1, 0]]), [1, 2], [1, 1, 2], [0, 0], [0, 1, 1], "market1501"
    )
    assert result.mAP == 1
    np.testing.assert_array_equal(result.cmc, [1, 1, 1])


def test_ap_uses_positives_after_rank_fifty():
    distances = np.arange(60)[None, :]
    result = evaluate_rank(distances, [1], [0] * 59 + [1], [0], [1] * 60, "market1501")
    assert result.mAP == pytest.approx(1 / 60)
    assert len(result.cmc) == 50
    assert not result.cmc.any()


def test_ties_use_numpy_quicksort():
    row = np.zeros(70)
    order = np.argsort(row, kind="quicksort")
    pids = np.zeros(70, dtype=int)
    pids[order[30]] = 1
    result = evaluate_rank(row[None, :], [1], pids, [0], np.ones(70, dtype=int), "market1501")
    assert result.mAP == pytest.approx(1 / 31)
    assert result.cmc[29] == 0 and result.cmc[30] == 1


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[np.nan]]),
        np.array([[np.inf]]),
        np.array([[1j]]),
        np.ones(1),
        np.ones((0, 1)),
        np.array([["bad"]]),
    ],
)
def test_invalid_matrices(matrix):
    with pytest.raises(ValueError):
        evaluate_rank(matrix, [1], [1], [0], [1], "market1501")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"q_pids": [1, 2]},
        {"g_pids": [1.0]},
        {"q_camids": [-1]},
        {"protocol": "move"},
        {"max_rank": 0},
        {"max_rank": True},
    ],
)
def test_invalid_metadata(kwargs):
    arguments = dict(
        distmat=np.zeros((1, 1)),
        q_pids=[1],
        g_pids=[1],
        q_camids=[0],
        g_camids=[1],
        protocol="market1501",
    )
    arguments.update(kwargs)
    with pytest.raises(ValueError):
        evaluate_rank(**arguments)


def test_all_queries_without_positive_fail():
    with pytest.raises(ValueError, match="无有效 query"):
        evaluate_rank(np.zeros((1, 1)), [1], [1], [0], [0], "market1501")


def test_cosine_renormalizes_in_blocks():
    query = np.tile([[2.0, 0.0]], (513, 1))
    actual = cosine_distance(query, np.array([[3, 0], [0, 4], [-5, 0]]))
    np.testing.assert_array_equal(actual, np.tile([0, 1, 2], (513, 1)))
    assert actual.dtype == np.float32


@pytest.mark.parametrize(
    "query,gallery",
    [
        (np.zeros((1, 2)), np.ones((1, 2))),
        (np.ones((1, 2)), np.ones((1, 3))),
        (np.array([[np.inf]]), np.ones((1, 1))),
        (np.ones((1, 2)), np.array([[np.nan, 1]])),
        (np.ones((0, 2)), np.ones((1, 2))),
    ],
)
def test_cosine_invalid_features(query, gallery):
    with pytest.raises(ValueError):
        cosine_distance(query, gallery)
