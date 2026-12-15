"""路径、真实身份、划分规模、解码及清单存取。"""

import json
from dataclasses import replace

import pytest

from src.reid.manifest import build_manifest, load_manifest, save_manifest, validate_manifest


def make_market(root, name="Market-1501-v15.09.15"):
    files = {
        "bounding_box_train": ["0008_c1s1_000001_00.jpg"],
        "query": ["0002_c1s1_000001_00.jpg"],
        "bounding_box_test": [
            "0002_c2s1_000001_00.jpg",
            "0000_c3s1_000001_00.jpg",
            "-1_c1s1_000001_00.jpg",
        ],
    }
    for split, names in files.items():
        directory = root / name / split
        directory.mkdir(parents=True)
        for image in names:
            (directory / image).write_bytes(b"not an image")


def small_manifest(root):
    make_market(root)
    manifest = build_manifest("market1501", root)
    # 小夹具显式采用自己的规模；build_manifest 的官方规模仍单独验收。
    manifest.expected = {}
    return manifest


@pytest.mark.parametrize("name", ["market1501", "Market-1501-v15.09.15"])
def test_market_order_and_labels(tmp_path, name):
    make_market(tmp_path, name)
    manifest = build_manifest("market1501", tmp_path)
    assert [row.pid for row in manifest.splits["gallery"]] == [0, 2]
    assert [row.camid for row in manifest.splits["gallery"]] == [2, 1]
    assert manifest.splits["train"][0].pid == 8
    report = validate_manifest(manifest)
    assert not report.valid
    assert any("12936" in error for error in report.errors)


def test_two_different_market_directories_are_ambiguous(tmp_path):
    make_market(tmp_path, "market1501")
    make_market(tmp_path)
    (tmp_path / "market1501/query/0002_c1s1_000001_00.jpg").write_bytes(b"different")
    with pytest.raises(ValueError, match="歧义"):
        build_manifest("market1501", tmp_path)


def test_two_identical_market_directories_choose_official(tmp_path):
    make_market(tmp_path, "market1501")
    make_market(tmp_path)
    manifest = build_manifest("market1501", tmp_path)
    assert manifest.splits["query"][0].path.startswith("Market-1501-v15.09.15/")


def test_market_preserves_source_double_extension_like_upstream(tmp_path):
    make_market(tmp_path)
    original = tmp_path / "Market-1501-v15.09.15/query/0002_c1s1_000001_00.jpg"
    original.rename(original.with_suffix(".jpg.jpg"))
    row = build_manifest("market1501", tmp_path).splits["query"][0]
    assert row.path.endswith(".jpg.jpg") and (row.pid, row.camid) == (2, 0)


def test_manifest_round_trip_relative_root_and_hashes(tmp_path):
    manifest = small_manifest(tmp_path / "raw")
    target = tmp_path / "processed/manifests/market1501.json"
    save_manifest(manifest, target)
    loaded = load_manifest(target)
    assert loaded == manifest
    index = json.loads(target.read_text(encoding="utf-8"))
    assert ".." in index["data_root"]
    assert "rows" not in index["splits"]["gallery"]
    assert index["splits"]["gallery"]["csv"] == "market1501/gallery.csv"
    with pytest.raises(FileExistsError):
        save_manifest(manifest, target)
    csv = target.parent / index["splits"]["gallery"]["csv"]
    csv.write_text(csv.read_text(encoding="utf-8") + "\n")
    with pytest.raises(ValueError, match="SHA256"):
        load_manifest(target)


@pytest.mark.parametrize(
    "change", ["escape", "absolute", "duplicate", "missing", "index", "pid", "leak"]
)
def test_validation_rejects_bad_rows(tmp_path, change):
    manifest = small_manifest(tmp_path)
    row = manifest.splits["query"][0]
    if change == "escape":
        row = replace(row, path="../escape.jpg")
    elif change == "absolute":
        row = replace(row, path="/tmp/escape.jpg")
    elif change == "duplicate":
        row = replace(row, path=manifest.splits["gallery"][0].path)
    elif change == "missing":
        row = replace(row, path="missing.jpg")
    elif change == "index":
        row = replace(row, index=5)
    elif change == "pid":
        row = replace(row, pid=-1)
    else:
        row = replace(row, pid=8)
    manifest.splits["query"] = [row]
    assert not validate_manifest(manifest).valid


def test_symlink_escape_and_corrupt_image(tmp_path):
    manifest = small_manifest(tmp_path / "raw")
    assert validate_manifest(manifest).valid
    assert not validate_manifest(manifest, verify_images=True).valid
    image = tmp_path / "outside.jpg"
    image.touch()
    selected = manifest.data_root / manifest.splits["query"][0].path
    selected.unlink()
    try:
        selected.symlink_to(image)
    except OSError as error:
        pytest.skip("当前环境不支持创建符号链接：{}".format(error))
    assert not validate_manifest(manifest).valid


def test_verify_images_report_counts_all_decoded_images(tmp_path):
    from PIL import Image

    manifest = small_manifest(tmp_path / "raw")
    for rows in manifest.splits.values():
        for row in rows:
            Image.new("RGB", (2, 2)).save(manifest.data_root / row.path)
    target = tmp_path / "index.json"
    save_manifest(manifest, target, verify_images=True)
    validation = target.with_suffix(".validation.json")
    assert json.loads(validation.read_text(encoding="utf-8"))["verified_images"] == 4


def test_ccvid_build_uses_file_order_and_session3(tmp_path, tmp_path_factory):
    for split, lines in {
        "train": ["session1/008_01 8 a"],
        "query": ["session2/002_03 2 a", "session1/001_01 1 b"],
        "gallery": ["session3/001_02 1 c", "session3/002_03 2 d"],
    }.items():
        (tmp_path / (split + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
        for line in lines:
            directory = tmp_path / line.split()[0]
            directory.mkdir(parents=True)
            for name in ("00002.jpg", "00001.jpg"):
                (directory / name).touch()
    manifest = build_manifest("ccvid", tmp_path)
    assert [row.pid for row in manifest.splits["query"]] == [2, 1]
    assert [row.camid for row in manifest.splits["gallery"]] == [14, 15]
    assert manifest.splits["gallery"][0].frame_paths == ("session3/001_02/00001.jpg",)
    manifest.expected = {}
    assert validate_manifest(manifest).valid
    multiframe = build_manifest("ccvid", tmp_path, frames=4)
    multiframe.expected = {}
    assert validate_manifest(multiframe).valid
    assert multiframe.splits["gallery"][0].sampled_frames == 2
    assert multiframe.splits["gallery"][0].frame_paths == (
        "session3/001_02/00001.jpg", "session3/001_02/00002.jpg",
    )
    saved = tmp_path_factory.mktemp("ccvid-manifest") / "ccvid-t4.json"
    save_manifest(multiframe, saved)
    assert load_manifest(saved).splits == multiframe.splits
    row = manifest.splits["query"][0]
    manifest.splits["query"][0] = replace(row, frame_paths=("session1/001_01/00001.jpg",))
    assert not validate_manifest(manifest).valid


def test_move_keeps_absent_camera_and_no_train(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    for name in ("q.jpg", "g.jpg"):
        (root / name).touch()
    labels = tmp_path / "labels.csv"
    labels.write_text("split,path,pid,camid\nquery,q.jpg,42,\ngallery,g.jpg,42,\n")
    manifest = build_manifest("move", root, labels)
    assert set(manifest.splits) == {"query", "gallery"}
    assert manifest.protocol == "pending"
    assert manifest.splits["query"][0].camid is None
    assert validate_manifest(manifest).valid
    save_manifest(manifest, tmp_path / "move.json")
    assert load_manifest(tmp_path / "move.json").splits == manifest.splits
    labels.write_text("split,path,pid,camid\ntrain,q.jpg,42,\n")
    with pytest.raises(ValueError, match="query/gallery"):
        build_manifest("move", root, labels)
