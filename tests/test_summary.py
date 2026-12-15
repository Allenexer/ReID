from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from src.reid.summary import discover_evaluations, merge_saved_table, write_tables


def _write_evaluation(
    root: Path,
    run: str,
    protocol: str,
    distance: str,
    *,
    model: str = "transreid",
    dataset: str = "market1501",
    frames: int | None = None,
    mAP: float = 0.87181,
    rank1: float = 0.946853,
    rank5: float | None = 0.982482,
    rank10: float | None = 0.991983,
    source: str = "reid_unified",
    status: str = "success",
    write_status: bool = True,
) -> Path:
    directory = root / run / "evaluation" / protocol / distance
    directory.mkdir(parents=True)
    metrics = {
        "schema_version": 1,
        "model": model,
        "dataset": dataset,
        "protocol": protocol,
        "distance": distance,
        "distance_metric": "squared_euclidean" if distance == "native" else "cosine",
        "evaluation_source": source,
        "source_run": str(root / run),
        "mAP": mAP,
        "rank1": rank1,
        "rank5": rank5,
        "rank10": rank10,
        "num_valid_query": 3368,
        "num_skipped_query": 0,
    }
    if frames is not None:
        metrics["frames_per_sequence"] = frames
    (directory / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    if write_status:
        (directory / "status.json").write_text(json.dumps({"status": status}), encoding="utf-8")
    return directory


def test_discovers_only_successful_unified_evaluations(tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    _write_evaluation(root, "run-a", "market1501", "native")
    _write_evaluation(root, "run-a", "market1501", "cosine")
    _write_evaluation(
        root,
        "run-b",
        "ccvid_general",
        "cosine",
        model="clipreid",
        dataset="ccvid",
        frames=4,
        mAP=0.76835,
        rank1=0.781775,
    )
    (root / "run-a" / "metrics.json").write_text(
        json.dumps({"evaluation_source": "transreid_upstream"}), encoding="utf-8"
    )
    _write_evaluation(root, "run-bad", "market1501", "native", status="failed")
    _write_evaluation(root, "run-missing-status", "market1501", "native", write_status=False)
    _write_evaluation(root, "run-legacy", "market1501", "native", source="transreid_upstream")
    shutil.copytree(
        root / "run-a" / "evaluation" / "market1501" / "native",
        root / "run-a-copy" / "evaluation" / "market1501" / "native",
    )

    records, skipped = discover_evaluations(root)

    assert len(records) == 3
    assert {record.run_id for record in records} == {"run-a", "run-b"}
    assert len(skipped) == 4
    reasons = " ".join(item.reason for item in skipped)
    assert "status 不是 success" in reasons
    assert "缺少 status.json" in reasons
    assert "evaluation_source 不是 reid_unified" in reasons
    assert "重复的 source_run/protocol/distance" in reasons

    csv_path, markdown_path = write_tables(records, tmp_path / "tables")
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert rows[0]["dataset"] == "ccvid"
    assert rows[0]["frames_per_sequence"] == "4"
    assert rows[0]["mAP"] == "0.76835"

    text = markdown_path.read_text(encoding="utf-8")
    assert "87.2%" in text
    assert "76.8%" in text
    assert "`run-a`" in text


def test_invalid_metric_is_skipped(tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    _write_evaluation(root, "run-bad-metric", "market1501", "native", mAP=1.2)

    records, skipped = discover_evaluations(root)

    assert records == []
    assert len(skipped) == 1
    assert "mAP" in skipped[0].reason


def test_empty_tables_still_written(tmp_path: Path) -> None:
    csv_path, markdown_path = write_tables([], tmp_path / "tables")

    assert csv_path.read_text(encoding="utf-8").startswith("model,dataset,protocol")
    assert "暂无成功的统一评测结果" in markdown_path.read_text(encoding="utf-8")


def test_merge_keeps_remote_results_and_updates_relocated_local_run(tmp_path: Path) -> None:
    from dataclasses import replace

    root = tmp_path / "outputs"
    _write_evaluation(root, "run-b", "ccvid_general", "cosine", dataset="ccvid")
    _write_evaluation(
        root, "run-c", "ccvid_general", "cosine", model="clipreid", dataset="ccvid",
    )
    original, _ = discover_evaluations(root)
    csv_path, _ = write_tables(original, tmp_path / "tables")
    updated = replace(original[1], source_run="/another-machine/run-b", mAP=0.5)
    assert updated.run_id == "run-b"
    merged = merge_saved_table([updated], csv_path)
    assert len(merged) == 2
    assert merged[0] == original[0]
    assert merged[1] == updated
