"""同一矩阵上区分 General、CC、SC，不过滤其他身份的同名衣服。"""

import numpy as np
import pytest

from src.reid.adapters.ccvid import load_ccvid_split, mean_pool_features
from src.reid.metrics import evaluate_rank


@pytest.mark.parametrize(
    "protocol,mean_ap,rank1",
    [
        ("ccvid_general", 5 / 6, 1),
        ("ccvid_cc", 1 / 2, 0),
        ("ccvid_sc", 1, 1),
    ],
)
def test_hand_computed_clothes_protocols(protocol, mean_ap, rank1):
    result = evaluate_rank(
        np.array([[0, 1, 2, 3]]),
        [1],
        [1, 1, 2, 1],
        [0],
        [0, 1, 1, 2],
        protocol,
        ["a"],
        ["b", "a", "a", "b"],
    )
    assert result.mAP == pytest.approx(mean_ap)
    assert result.cmc[0] == rank1


@pytest.mark.parametrize(
    "query_clothes,gallery_clothes", [(None, ["a"]), ([""], ["a"]), ([1], ["a"]), (["a"], [])]
)
def test_cc_requires_clothes(query_clothes, gallery_clothes):
    with pytest.raises(ValueError):
        evaluate_rank(
            np.zeros((1, 1)), [1], [1], [0], [1], "ccvid_cc", query_clothes, gallery_clothes
        )


@pytest.mark.parametrize("frames", [1, 4, 8])
def test_reuses_c_sampling_and_mean_then_l2(tmp_path, frames):
    directory = tmp_path / "session3/001_02"
    directory.mkdir(parents=True)
    for i in range(3):
        (directory / "{:05d}.jpg".format(i)).touch()
    (tmp_path / "query.txt").write_text("session3/001_02 1 a\n", encoding="utf-8")
    sample = load_ccvid_split(tmp_path, "query", num_frames=frames)[0]
    assert sample.camid == 14
    assert len(sample.frame_paths) == min(3, frames)
    assert len(set(sample.frame_paths)) == len(sample.frame_paths)
    features = np.array([[10, 0], [0, 1], [0, 1]], dtype=np.float32)
    pooled = mean_pool_features(features, [3])
    normalized = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    np.testing.assert_allclose(normalized, [[10 / np.sqrt(104), 2 / np.sqrt(104)]])
