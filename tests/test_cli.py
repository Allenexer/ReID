"""命令行闭环、失败退出与产物发布。"""

import json
import os
import subprocess
import sys

import pytest

from src.reid.storage import new_directory, sha256


def cli(project, script, *arguments, cwd=None):
    return subprocess.run(
        [sys.executable, str(project / "scripts" / script), *map(str, arguments)],
        cwd=str(cwd or project),
        env=os.environ.copy(),
        text=True,
        capture_output=True,
    )


def test_evaluate_cli_works_outside_project(successful_run, project_root, tmp_path):
    target = tmp_path / "new-result"
    result = cli(
        project_root,
        "evaluate.py",
        "--run-dir",
        successful_run,
        "--protocol",
        "market1501",
        "--distance",
        "native",
        "--output-dir",
        target,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    metrics = json.loads((target / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["schema_version"] == 1 and metrics["metric_scale"] == "0-1"
    assert metrics["model"] == "clipreid" and metrics["dataset"] == "market1501"
    again = cli(
        project_root,
        "evaluate.py",
        "--run-dir",
        successful_run,
        "--protocol",
        "market1501",
        "--distance",
        "native",
        "--output-dir",
        target,
    )
    assert again.returncode != 0


@pytest.mark.parametrize(
    "protocol,missing", [("invalid", False), ("ccvid_cc", False), ("market1501", True)]
)
def test_evaluate_cli_invalid_inputs(successful_run, project_root, tmp_path, protocol, missing):
    target = tmp_path / "result"
    result = cli(
        project_root,
        "evaluate.py",
        "--run-dir",
        tmp_path / "absent" if missing else successful_run,
        "--protocol",
        protocol,
        "--distance",
        "native",
        "--output-dir",
        target,
    )
    assert result.returncode != 0
    assert not target.exists()


def test_dataset_cli_move_success_and_raw_unchanged(project_root, tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    for name in ("q.jpg", "g.jpg"):
        (root / name).write_bytes(b"image bytes")
    labels = tmp_path / "labels.csv"
    labels.write_text("split,path,pid,camid\nquery,q.jpg,1,\ngallery,g.jpg,1,\n")
    hashes = {path.name: sha256(path) for path in root.iterdir()}
    manifest = tmp_path / "processed/move.json"
    arguments = ["--dataset", "move", "--root", root, "--labels", labels, "--manifest", manifest]
    result = cli(project_root, "check_dataset.py", *arguments, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads(manifest.with_suffix(".validation.json").read_text(encoding="utf-8"))["valid"]
    assert (manifest.parent / "move/query.csv").is_file()
    assert hashes == {path.name: sha256(path) for path in root.iterdir()}
    assert cli(project_root, "check_dataset.py", *arguments).returncode != 0


def test_dataset_cli_failure_has_no_partial_output(project_root, tmp_path):
    manifest = tmp_path / "market.json"
    result = cli(
        project_root,
        "check_dataset.py",
        "--dataset",
        "market1501",
        "--root",
        tmp_path / "absent",
        "--manifest",
        manifest,
    )
    assert result.returncode != 0
    assert not manifest.exists() and not manifest.with_suffix("").exists()


def test_evaluate_cli_without_valid_query_fails(successful_run, project_root, tmp_path):
    path = successful_run / "query.csv"
    text = (
        path.read_text(encoding="utf-8")
        .replace("0001_c1s1", "0002_c1s1")
        .replace(",1,0,0", ",2,0,0")
    )
    path.write_text(text)
    target = tmp_path / "invalid-result"
    result = cli(
        project_root,
        "evaluate.py",
        "--run-dir",
        successful_run,
        "--protocol",
        "market1501",
        "--distance",
        "native",
        "--output-dir",
        target,
    )
    assert result.returncode != 0 and "无有效 query" in result.stderr
    assert not target.exists()


def test_dataset_cli_corrupt_image_does_not_publish(project_root, tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    for name in ("q.jpg", "g.jpg"):
        (root / name).write_bytes(b"not an image")
    labels = tmp_path / "labels.csv"
    labels.write_text("split,path,pid,camid\nquery,q.jpg,1,\ngallery,g.jpg,1,\n")
    target = tmp_path / "processed/move.json"
    result = cli(
        project_root,
        "check_dataset.py",
        "--dataset",
        "move",
        "--root",
        root,
        "--labels",
        labels,
        "--manifest",
        target,
        "--verify-images",
    )
    assert result.returncode != 0
    assert not target.exists() and not target.with_suffix("").exists()


def test_atomic_publication_cleans_failed_write(tmp_path):
    target = tmp_path / "result"
    with pytest.raises(RuntimeError):
        with new_directory(target) as temporary:
            (temporary / "metrics.json").touch()
            raise RuntimeError("injected failure")
    assert not list(tmp_path.iterdir())
    target.mkdir()
    with pytest.raises(FileExistsError):
        with new_directory(target):
            pytest.fail("已存在的目标不应被打开")
