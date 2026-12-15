"""TransReID 结果归档测试。"""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.reid import transreid
from src.reid.adapters.video import VideoSample
from src.reid.manifest import read_samples
from src.reid.transreid import create_run_dir, dump_config, export_results


def sample_results(tmp_path: Path) -> dict:
    root = tmp_path / "data"
    return {
        "data_root": root,
        "records": [
            (str(root / "query" / "0001_c1.jpg"), 1, 0, 1),
            (str(root / "gallery" / "0001_c2.jpg"), 1, 1, 1),
            (str(root / "gallery" / "0002_c1.jpg"), 2, 0, 1),
        ],
        "num_query": 1,
        "query_features": np.array([[1.0, 0.0]], dtype=np.float32),
        "gallery_features": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        "distmat": np.array([[0.0, 2.0]], dtype=np.float32),
        "cmc": np.ones(2, dtype=np.float32),
        "mean_ap": 0.87123456789,
    }


def test_exports_transreid_schema_and_viewid(tmp_path):
    output = create_run_dir(tmp_path / "run")
    metrics = export_results(output, **sample_results(tmp_path))
    saved = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert saved == metrics
    assert saved["model"] == "transreid"
    assert saved["evaluation_source"] == "transreid_upstream"
    assert saved["distance_metric"] == "squared_euclidean"
    assert (output / "query.csv").is_file()
    assert np.load(output / "query_features.npy").dtype == np.float32


def test_transreid_rejects_other_viewid(tmp_path):
    output = create_run_dir(tmp_path / "run")
    results = sample_results(tmp_path)
    results["records"][0] = (*results["records"][0][:3], 0)
    with pytest.raises(ValueError, match="viewid"):
        export_results(output, **results)
    assert not list(output.iterdir())


@pytest.mark.parametrize("dataset", ["vreid", "ccvid"])
def test_video_exports_sequence_metadata(tmp_path, dataset):
    output = create_run_dir(tmp_path / "run")
    results = sample_results(tmp_path)
    metrics = export_results(
        output,
        **results,
        dataset=dataset,
        frames_per_sequence=4,
        extra_columns={
            "sequence": ["2", "1", "3"],
            "num_frames": [8, 6, 7],
            "sampled_frames": [4, 4, 4],
            "frame_paths": ['["a.jpg", "b.jpg", "c.jpg", "d.jpg"]'] * 3,
        },
    )
    assert metrics["dataset"] == dataset
    assert metrics["protocol"] == ("ccvid_general" if dataset == "ccvid" else dataset)
    assert metrics["sample_unit"] == "sequence"
    assert metrics["aggregation"] == "mean_then_l2"
    with (output / "query.csv").open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    assert row["viewid"] == "1"
    assert row["sequence"] == "2"
    assert json.loads(row["frame_paths"]) == ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]


@pytest.mark.parametrize("dataset", ["vreid", "ccvid"])
def test_video_loader_uses_transreid_viewid_and_collate(tmp_path, monkeypatch, dataset):
    samples = [
        VideoSample((tmp_path / "q.jpg",), "2", 9, 1, "a", 3),
        VideoSample((tmp_path / "g.jpg",), "1", 9, 2, "b", 4),
    ]
    monkeypatch.setattr(transreid, "load_vreid_splits", lambda *args: (samples[:1], samples[1:]))
    monkeypatch.setattr(
        transreid, "load_ccvid_split",
        lambda root, split, *args: samples[:1] if split == "query" else samples[1:],
    )

    def fake_loader(cfg, query, gallery, *, viewid, collate_module):
        assert viewid == 1
        assert collate_module == "datasets.make_dataloader"
        return object(), 1, query + gallery

    monkeypatch.setattr("src.reid.adapters.video.make_video_loader", fake_loader)
    cfg = SimpleNamespace(
        DATASETS=SimpleNamespace(
            NAMES=dataset,
            ROOT_DIR=str(tmp_path),
            FRAME_INDEX=0,
            NUM_FRAMES=1,
        ),
        MODEL=SimpleNamespace(CHECKPOINT_CLASSES=751),
    )
    _, num_query, classes, camera_num, view_num, records, _, columns = (
        transreid._video_loader(cfg)
    )
    assert num_query == 1 and classes == 751
    assert camera_num == view_num == 0
    assert [record[3] for record in records] == [1, 1]
    assert columns["sequence"] == ["2", "1"]
    if dataset == "ccvid":
        assert columns["clothes_label"] == ["a", "b"]


@pytest.fixture
def vreid_config_fixture(tmp_path, monkeypatch):
    cfg_type = pytest.importorskip("yacs.config").CfgNode
    upstream = tmp_path / "third_party" / "TransReID"
    upstream.mkdir(parents=True)
    (upstream / "test.py").touch()
    data = tmp_path / "VReID"
    for relative in transreid.TEST_INDEX_FILES:
        path = data / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    weight = tmp_path / "model.pth"
    weight.touch()
    defaults = cfg_type(
        {
            "MODEL": {
                "DEVICE_ID": "0",
                "PRETRAIN_CHOICE": "none",
                "SIE_CAMERA": False,
                "SIE_VIEW": False,
            },
            "DATASETS": {"NAMES": "market1501", "ROOT_DIR": str(data)},
            "DATALOADER": {"NUM_WORKERS": 0},
            "TEST": {
                "IMS_PER_BATCH": 8,
                "RE_RANKING": False,
                "FEAT_NORM": "yes",
                "WEIGHT": str(weight),
            },
            "SOLVER": {"SEED": 1234},
            "OUTPUT_DIR": "",
        }
    )
    monkeypatch.setattr(transreid, "import_module", lambda name: SimpleNamespace(cfg=defaults))
    monkeypatch.setattr(transreid, "load_vreid_splits", lambda *args: (["query"], ["gallery"]))
    config = tmp_path / "vreid.yml"
    config.write_text(
        "MODEL:\n  CHECKPOINT_CLASSES: 751\n"
        "DATASETS:\n  NAMES: vreid\n  FRAME_INDEX: 0\n  NUM_FRAMES: 1\n"
    )
    return tmp_path, config


def test_vreid_config_uses_market_checkpoint_classes(vreid_config_fixture):
    root, config = vreid_config_fixture
    cfg = transreid.load_run_config(root, config, root / "run", frames=4)
    assert cfg.DATASETS.NAMES == "vreid"
    assert cfg.DATASETS.NUM_FRAMES == 4
    assert cfg.MODEL.CHECKPOINT_CLASSES == 751
    assert not cfg.MODEL.SIE_CAMERA and not cfg.MODEL.SIE_VIEW


def test_ccvid_config_validates_both_splits(vreid_config_fixture, monkeypatch):
    root, config = vreid_config_fixture
    config.write_text(config.read_text().replace("NAMES: vreid", "NAMES: ccvid"))
    checked = []
    monkeypatch.setattr(
        transreid, "load_ccvid_split",
        lambda root, split, index, frames: checked.append((split, index, frames)),
    )
    cfg = transreid.load_run_config(root, config, root / "run", frames=4)
    assert cfg.DATASETS.NAMES == "ccvid"
    assert checked == [("query", 0, 4), ("gallery", 0, 4)]


def test_ccvid_rejects_camera_embedding(vreid_config_fixture):
    root, config = vreid_config_fixture
    config.write_text(
        config.read_text().replace("NAMES: vreid", "NAMES: ccvid")
        .replace("CHECKPOINT_CLASSES: 751", "CHECKPOINT_CLASSES: 751\n  SIE_CAMERA: True")
    )
    with pytest.raises(ValueError, match="SIE_CAMERA"):
        transreid.load_run_config(root, config, root / "run")


def test_ccvid_loader_export_is_readable_by_unified_evaluator(tmp_path, monkeypatch):
    root = tmp_path / "data"
    lines = {
        "query": ["session1/001_01 1 a"],
        "gallery": ["session2/001_02 1 b", "session3/002_01 2 a"],
    }
    root.mkdir()
    for split, records in lines.items():
        (root / f"{split}.txt").write_text("\n".join(records))
        for record in records:
            directory = root / record.split()[0]
            directory.mkdir(parents=True)
            (directory / "00001.jpg").touch()
    monkeypatch.setattr(
        "src.reid.adapters.video.make_video_loader",
        lambda cfg, query, gallery, **kwargs: (object(), len(query), query + gallery),
    )
    cfg = SimpleNamespace(
        DATASETS=SimpleNamespace(NAMES="ccvid", ROOT_DIR=str(root), FRAME_INDEX=0, NUM_FRAMES=1),
        MODEL=SimpleNamespace(CHECKPOINT_CLASSES=751),
    )
    _, nq, _, _, _, records, _, columns = transreid._video_loader(cfg)
    output = create_run_dir(tmp_path / "run")
    results = sample_results(tmp_path)
    results.update(records=records, num_query=nq)
    export_results(output, **results, dataset="ccvid", extra_columns=columns)
    query = read_samples(output / "query.csv", "ccvid")
    gallery = read_samples(output / "gallery.csv", "ccvid")
    assert query[0].clothes_label == "a"
    assert [row.clothes_label for row in gallery] == ["b", "a"]
    assert [row.camid for row in gallery] == [2, 13]


def test_run_directory_does_not_overwrite(tmp_path):
    output = create_run_dir(tmp_path / "run")
    marker = output / "marker"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        create_run_dir(output)
    assert marker.read_text(encoding="utf-8") == "keep"


def test_dump_config_quotes_yaml_boolean_strings(tmp_path):
    yacs = pytest.importorskip("yacs.config")
    cfg = yacs.CfgNode({"TEST": {"FEAT_NORM": "yes"}, "MODEL": {"DEVICE_ID": "0"}})
    dumped = dump_config(cfg)
    assert "FEAT_NORM: 'yes'" in dumped
    assert "DEVICE_ID: '''0'''" in dumped

    restored = yacs.CfgNode({"TEST": {"FEAT_NORM": "yes"}, "MODEL": {"DEVICE_ID": "0"}})
    config_path = tmp_path / "config.yaml"
    config_path.write_text(dumped, encoding="utf-8")
    restored.merge_from_file(str(config_path))
    assert restored.TEST.FEAT_NORM == "yes"
    assert restored.MODEL.DEVICE_ID == "0"
