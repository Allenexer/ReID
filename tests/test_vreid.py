"""VReID 的 MATLAB 行号、划分顺序及统一评测归档。"""

import json
from dataclasses import replace

import numpy as np
import pytest
import yaml

from src.reid.adapters.vreid import load_vreid_splits
from src.reid.artifacts import evaluate_run
from src.reid.clipreid import export_results
from src.reid.manifest import build_manifest, load_manifest, save_manifest, validate_manifest


@pytest.fixture
def course_data(tmp_path):
    io = pytest.importorskip("scipy.io")
    root = tmp_path / "raw"
    info = root / "info"
    info.mkdir(parents=True)
    names = [
        "0079C2T0001F0001.jpg",
        "0079C2T0001F0002.jpg",
        "0079C1T0001F0003.jpg",
        "0079C1T0001F0004.jpg",
        "0089C2T0001F0005.jpg",
        "0089C1T0001F0006.jpg",
    ]
    (info / "test_name.txt").write_text("\n".join(names), encoding="utf-8")
    for name in names:
        path = root / "bbox_test" / name[:4] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    tracks = [[1, 2, 79, 2], [3, 4, 79, 1], [5, 5, 89, 2], [6, 6, 89, 1]]
    io.savemat(info / "tracks_test_info.mat", {"track_test_info": tracks}, do_compression=True)
    io.savemat(info / "query_IDX.mat", {"query_IDX": [[4, 2]]})
    return root


def test_uses_query_index_order_and_inclusive_frame_ranges(course_data):
    query, gallery = load_vreid_splits(course_data, frame_index=0, num_frames=4)
    assert [(s.sequence, s.pid, s.camid) for s in query] == [("4", 89, 1), ("2", 79, 1)]
    assert [s.sequence for s in gallery] == ["1", "3"]
    assert [p.name for p in query[1].frame_paths] == [
        "0079C1T0001F0003.jpg",
        "0079C1T0001F0004.jpg",
    ]
    assert query[0].num_frames == len(query[0].frame_paths) == 1


@pytest.mark.parametrize("indices", [[[0]], [[4, 4]], [[5]]])
def test_rejects_invalid_query_rows(course_data, indices):
    from scipy.io import savemat

    savemat(course_data / "info/query_IDX.mat", {"query_IDX": indices})
    with pytest.raises(ValueError, match="query_IDX"):
        load_vreid_splits(course_data, frame_index=0, num_frames=1)


def test_vreid_manifest_roundtrip_preserves_course_split_and_all_frame_validation(
    course_data, tmp_path
):
    from PIL import Image

    for path in (course_data / "bbox_test").rglob("*.jpg"):
        Image.new("RGB", (2, 2)).save(path)
    manifest = build_manifest("vreid", course_data)
    assert set(manifest.splits) == {"query", "gallery"}
    assert [row.sequence for row in manifest.splits["query"]] == ["4", "2"]
    assert manifest.protocol == "vreid" and manifest.sample_unit == "sequence"
    target = tmp_path / "processed/vreid.json"
    save_manifest(manifest, target, verify_images=True)
    loaded = load_manifest(target)
    assert loaded.splits == manifest.splits
    report = json.loads(target.with_suffix(".validation.json").read_text(encoding="utf-8"))
    assert report["valid"] and report["verified_images"] == 6
    assert report["statistics"]["query"] == {"samples": 2, "identities": 2, "frames": 3}
    query_csv = (target.parent / "vreid/query.csv").read_text(encoding="utf-8")
    assert "clothes_label" not in query_csv.splitlines()[0]


def test_vreid_manifest_records_requested_frame_sampling(course_data):
    manifest = build_manifest("vreid", course_data, frames=4)
    assert [row.sampled_frames for row in manifest.splits["query"]] == [1, 2]
    assert manifest.splits["query"][1].frame_paths == (
        "bbox_test/0079/0079C1T0001F0003.jpg",
        "bbox_test/0079/0079C1T0001F0004.jpg",
    )


@pytest.mark.parametrize(
    "problem", ["order", "split", "sequence", "frame_count", "unsampled_corruption"]
)
def test_vreid_manifest_rejects_changed_split_or_unsampled_frames(course_data, problem):
    from PIL import Image

    for path in (course_data / "bbox_test").rglob("*.jpg"):
        Image.new("RGB", (2, 2)).save(path)
    manifest = build_manifest("vreid", course_data)
    if problem == "order":
        manifest.splits["query"].reverse()
        manifest.splits["query"] = [
            replace(row, index=i) for i, row in enumerate(manifest.splits["query"])
        ]
    elif problem == "split":
        manifest.splits["query"], manifest.splits["gallery"] = (
            manifest.splits["gallery"], manifest.splits["query"]
        )
    elif problem == "sequence":
        row = manifest.splits["query"][1]
        manifest.splits["query"][1] = replace(row, sequence="99")
    elif problem == "frame_count":
        row = manifest.splits["query"][1]
        manifest.splits["query"][1] = replace(row, num_frames=3)
    else:
        # T=1 selects the first frame, so corruption of the second must also fail.
        (course_data / "bbox_test/0079/0079C1T0001F0004.jpg").write_bytes(b"corrupt")
    report = validate_manifest(manifest, verify_images=True)
    assert not report.valid


def test_vreid_archive_can_be_evaluated_offline(tmp_path):
    root = tmp_path / "data"
    run = tmp_path / "run"
    run.mkdir()
    paths = ["bbox_test/0079/0079C1T0001F0001.jpg", "bbox_test/0079/0079C2T0001F0001.jpg"]
    features = np.array([[1, 0]], dtype=np.float32)
    export_results(
        run,
        data_root=root,
        records=[(str(root / p), 79, i + 1, 0) for i, p in enumerate(paths)],
        num_query=1,
        query_features=features,
        gallery_features=features,
        distmat=np.zeros((1, 1), dtype=np.float32),
        cmc=np.ones(1),
        mean_ap=1.0,
        dataset="vreid",
        frames_per_sequence=1,
        extra_columns={
            "sequence": ["1", "2"],
            "num_frames": [1, 1],
            "sampled_frames": [1, 1],
            "frame_paths": [json.dumps([p]) for p in paths],
        },
    )
    cfg = {
        "DATASETS": {"NAMES": "vreid", "ROOT_DIR": str(root), "NUM_FRAMES": 1, "FRAME_INDEX": 0},
        "TEST": {"FEAT_NORM": "yes", "RE_RANKING": False},
    }
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    (run / "status.json").write_text('{"status":"success"}')
    for name in ("env.txt", "git.txt", "test_log.txt"):
        (run / name).touch()
    result = evaluate_run(run, "vreid", "cosine", tmp_path / "evaluation")
    assert result["mAP"] == result["rank1"] == 1
    assert result["sample_unit"] == "sequence"
