"""C 生产者 → A 读取 → A 新结果的契约及拒绝场景。"""

import csv
import json
import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from src.reid.artifacts import compare_manifest, evaluate_run, load_run
from src.reid.storage import sha256


@pytest.mark.parametrize(
    "distance,expected", [("native", "squared_euclidean"), ("cosine", "cosine")]
)
def test_export_load_evaluate_preserves_source(successful_run, distance, expected):
    before = {path.name: sha256(path) for path in successful_run.iterdir()}
    loaded = load_run(successful_run)
    assert isinstance(loaded.distmat, np.memmap) and not loaded.distmat.flags.writeable
    assert [row.pid for row in loaded.manifest.splits["gallery"]] == [0, 1]
    np.testing.assert_array_equal(loaded.distmat, [[2, 0]])
    target = successful_run / "evaluation/market1501" / distance
    metrics = evaluate_run(successful_run, "market1501", distance, target)
    assert metrics["mAP"] == metrics["rank1"] == 1
    assert metrics["rank5"] is None and metrics["rank10"] is None
    assert metrics["evaluation_source"] == "reid_unified"
    assert metrics["distance_metric"] == expected
    assert metrics["num_valid_query"] == 1 and metrics["num_skipped_query"] == 0
    verification = json.loads((target / "verification.json").read_text(encoding="utf-8"))
    assert verification["same_matrix_comparison"]["status"] == "passed"
    assert verification["source_hashes"] == before
    assert json.loads((target / "status.json").read_text(encoding="utf-8"))["status"] == "success"
    if distance == "cosine":
        np.testing.assert_array_equal(np.load(target / "distmat.npy"), [[1, 0]])
        assert verification["native_cosine_order_different_queries"] == 0
    assert before == {name: sha256(successful_run / name) for name in before}
    with pytest.raises(FileExistsError):
        evaluate_run(successful_run, "market1501", distance, target)


@pytest.mark.parametrize(
    "problem",
    [
        "swap",
        "reindex_swap",
        "index",
        "shape",
        "state",
        "missing",
        "normalization",
        "config",
        "frames",
        "nan",
        "object",
        "metric",
        "view",
        "labels",
        "duplicate",
    ],
)
def test_rejects_inconsistent_archive(successful_run, tmp_path, problem):
    run = successful_run
    if problem in {"swap", "reindex_swap", "index", "view", "labels", "duplicate"}:
        path = run / "gallery.csv"
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        if problem in {"swap", "reindex_swap"}:
            rows.reverse()
            if problem == "reindex_swap":
                for i, row in enumerate(rows):
                    row["index"] = str(i)
        elif problem == "index":
            rows[0]["index"] = "2"
        elif problem == "view":
            rows[0]["viewid"] = "1"
        elif problem == "labels":
            rows[0]["pid"] = "5"
        else:
            rows[1]["path"] = rows[0]["path"]
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    elif problem == "shape":
        np.save(run / "distmat.npy", np.zeros((2, 2), dtype=np.float32))
    elif problem == "state":
        (run / "status.json").write_text('{"status": "failed"}')
    elif problem == "missing":
        (run / "query_features.npy").unlink()
    elif problem in {"normalization", "metric", "frames"}:
        path = run / "metrics.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if problem == "normalization":
            data["feature_normalization"] = "none"
        elif problem == "frames":
            data["num_gallery"] = 3
        else:
            data["mAP"] = 0.5
        path.write_text(json.dumps(data))
    elif problem == "config":
        path = run / "config.yaml"
        content = path.read_text(encoding="utf-8")
        path.write_text(content.replace("RE_RANKING: false", "RE_RANKING: true"))
    elif problem == "nan":
        np.save(run / "distmat.npy", np.array([[np.nan, 0]], dtype=np.float32))
    else:
        np.save(run / "distmat.npy", np.array([[object(), object()]], dtype=object))
    target = tmp_path / "evaluation"
    with pytest.raises((ValueError, OSError)):
        evaluate_run(run, "market1501", "native", target)
    assert not target.exists()


def test_import_has_no_model_dependencies(project_root, tmp_path):
    code = """
import sys
class ForbidModels:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'yacs', 'torchvision', 'yaml'}:
            raise RuntimeError('forbidden import: ' + fullname)
sys.meta_path.insert(0, ForbidModels())
from src.reid import artifacts, manifest, features, metrics
print('ok')
"""
    env = dict(os.environ, PYTHONPATH=str(project_root))
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=str(tmp_path), env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_explicit_source_manifest_detects_row_changes(successful_run):
    loaded = load_run(successful_run)
    assert compare_manifest(loaded.manifest, loaded.manifest)["status"] == "passed"
    source = replace(
        loaded.manifest,
        splits={
            **loaded.manifest.splits,
            "gallery": list(reversed(loaded.manifest.splits["gallery"])),
        },
    )
    with pytest.raises(ValueError, match="行序"):
        compare_manifest(loaded.manifest, source)


def test_native_cosine_finite_precision_sort_difference_is_recorded(successful_run):
    # 原生 float32 可出现并列；余弦重新归一化后恢复次序，不能假设两者逐项同序。
    run = successful_run
    q = np.array([[1, 0]], dtype=np.float32)
    g = np.array([[1, 1e-4], [1, 0]], dtype=np.float32)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    np.save(run / "query_features.npy", q)
    np.save(run / "gallery_features.npy", g)
    np.save(run / "distmat.npy", np.array([[0, 0]], dtype=np.float32))
    path = run / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    metrics.update(mAP=0.5, rank1=0.0)
    path.write_text(json.dumps(metrics))
    target = run / "evaluation/cosine"
    result = evaluate_run(run, "market1501", "cosine", target)
    assert result["rank1"] == 1
    verification = json.loads((target / "verification.json").read_text(encoding="utf-8"))
    assert verification["native_cosine_order_different_queries"] == 1
    assert verification["native_cosine_absolute_difference"]["mAP"] == 0.5


@pytest.mark.parametrize("frames", [1, 4, 8])
def test_ccvid_archive_preserves_sampling_and_protocols(tmp_path, frames):
    from src.reid.clipreid import export_results

    root = tmp_path / "offline-ccvid"
    run = tmp_path / "ccvid-run"
    run.mkdir()
    sequences = ["session1/001_01", "session2/001_02", "session1/002_02", "session3/001_03"]
    paths = [
        ["{}/{:05d}.jpg".format(seq, i) for i in range(1, min(3, frames) + 1)] for seq in sequences
    ]
    records = [
        (str(root / path[0]), pid, cam, 0)
        for path, pid, cam in zip(paths, [1, 1, 2, 1], [1, 2, 2, 15])
    ]
    export_results(
        run,
        data_root=root,
        records=records,
        num_query=1,
        query_features=np.array([[1, 0]], dtype=np.float32),
        gallery_features=np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32),
        distmat=np.array([[0, 2, 4]], dtype=np.float32),
        cmc=np.ones(3),
        mean_ap=5 / 6,
        dataset="ccvid",
        frames_per_sequence=frames,
        extra_columns={
            "sequence": sequences,
            "clothes_label": ["a", "a", "a", "b"],
            "num_frames": [3] * 4,
            "sampled_frames": [min(3, frames)] * 4,
            "frame_paths": [json.dumps(p) for p in paths],
        },
    )
    (run / "status.json").write_text('{"status": "success"}')
    (run / "env.txt").write_text("synthetic; no model inference")
    (run / "git.txt").write_text("synthetic; no upstream model run")
    (run / "config.yaml").write_text(
        "DATASETS:\n  NAMES: ccvid\n  ROOT_DIR: {}\n  NUM_FRAMES: {}\n  FRAME_INDEX: 0\n"
        "TEST:\n  FEAT_NORM: 'yes'\n  RE_RANKING: false\n".format(root, frames)
    )
    loaded = load_run(run)
    assert loaded.manifest.splits["query"][0].frame_paths == tuple(paths[0])
    for protocol, mean_ap, rank1 in (
        ("ccvid_general", 5 / 6, 1),
        ("ccvid_cc", 1 / 2, 0),
        ("ccvid_sc", 1, 1),
    ):
        target = run / "evaluation" / protocol / "native"
        metrics = evaluate_run(run, protocol, "native", target)
        assert metrics["mAP"] == round(mean_ap, 6) and metrics["rank1"] == rank1
        assert metrics["frames_per_sequence"] == frames
        comparison = json.loads((target / "verification.json").read_text(encoding="utf-8"))[
            "same_matrix_comparison"
        ]
        assert comparison["status"] == (
            "passed" if protocol == "ccvid_general" else "not_comparable"
        )
