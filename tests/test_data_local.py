"""真实 CCVID：与 C 逐行对照、划分规模、采样和协议有效数。"""

import numpy as np
import pytest

from src.reid.adapters.ccvid import load_ccvid_split
from src.reid.manifest import build_manifest, validate_manifest
from src.reid.metrics import evaluate_rank

pytestmark = pytest.mark.local_data


def test_ccvid_complete_dataset_matches_c(data_root):
    manifest = build_manifest("ccvid", data_root)
    report = validate_manifest(manifest)
    report.require_valid()
    for split, count, identities, frames in (
        ("train", 948, 75, 118613),
        ("query", 834, 151, 116799),
        ("gallery", 1074, 151, 112421),
    ):
        assert report.statistics[split] == {
            "samples": count,
            "identities": identities,
            "frames": frames,
        }
        actual = manifest.splits[split]
        expected = load_ccvid_split(data_root, split)
        for row, sample in zip(actual, expected):
            assert (row.path, row.pid, row.camid, row.clothes_label, row.num_frames) == (
                sample.frame_path.relative_to(data_root).as_posix(),
                sample.pid,
                sample.camid,
                sample.clothes_label,
                sample.num_frames,
            )
    query, gallery = manifest.splits["query"], manifest.splits["gallery"]
    for protocol, valid in (("ccvid_general", 834), ("ccvid_cc", 834), ("ccvid_sc", 270)):
        # 此矩阵只验协议有效样本数，不是模型性能结果。
        result = evaluate_rank(
            np.tile(np.arange(len(gallery)), (len(query), 1)),
            [s.pid for s in query],
            [s.pid for s in gallery],
            [s.camid for s in query],
            [s.camid for s in gallery],
            protocol,
            [s.clothes_label for s in query],
            [s.clothes_label for s in gallery],
        )
        assert result.num_valid_query == valid
        assert result.num_skipped_query == 834 - valid


@pytest.mark.parametrize("frames", [1, 4, 8])
def test_ccvid_t1_t4_t8_preserves_all_sequences(data_root, frames):
    samples = load_ccvid_split(data_root, "query", num_frames=frames) + load_ccvid_split(
        data_root, "gallery", num_frames=frames
    )
    assert len(samples) == 1908
    assert sum(len(sample.frame_paths) for sample in samples) == 1908 * frames
    for sample in samples:
        assert len(sample.frame_paths) == len(set(sample.frame_paths))
        assert all(
            path.parent.relative_to(data_root).as_posix() == sample.sequence
            for path in sample.frame_paths
        )


def test_market_official_counts_and_identity_split(request):
    root = request.config.getoption("--market-root")
    if root is None:
        pytest.skip("Market1501 本机验收未执行：请显式提供 --market-root 数据父目录")
    manifest = build_manifest("market1501", root)
    report = validate_manifest(manifest)
    report.require_valid()
    assert report.statistics["train"] == {"samples": 12936, "identities": 751}
    assert report.statistics["query"] == {"samples": 3368, "identities": 750}
    assert report.statistics["gallery"]["samples"] == 15913
    assert 0 in {row.pid for row in manifest.splits["gallery"]}


def test_vreid_course_tracks_and_valid_queries(request):
    from src.reid.adapters.vreid import load_vreid_splits

    root = request.config.getoption("--vreid-root")
    if root is None:
        pytest.skip("VReID 本机验收未执行：请显式提供 --vreid-root")
    manifest = build_manifest("vreid", root)
    report = validate_manifest(manifest)
    report.require_valid()
    assert set(manifest.splits) == {"query", "gallery"}
    query, gallery = manifest.splits["query"], manifest.splits["gallery"]
    assert len(query) == len(gallery) == 186
    assert {row.camid for row in query} == {1}
    assert {row.camid for row in gallery} == {2}
    assert sum(row.num_frames for row in query + gallery) == 12600
    result = evaluate_rank(
        np.zeros((len(query), len(gallery))),
        [row.pid for row in query], [row.pid for row in gallery],
        [row.camid for row in query], [row.camid for row in gallery], "vreid",
    )
    assert result.num_valid_query == 186 and result.num_skipped_query == 0
    for frames, total in ((1, 372), (4, 1481), (8, 2837)):
        actual_query, actual_gallery = load_vreid_splits(root, num_frames=frames)
        assert [row.sequence for row in actual_query] == [row.sequence for row in query]
        assert [row.sequence for row in actual_gallery] == [row.sequence for row in gallery]
        assert sum(len(row.frame_paths) for row in actual_query + actual_gallery) == total
