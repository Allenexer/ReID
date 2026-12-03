import csv
from pathlib import Path

import pytest

from src.reid.figures import build_figures

FIELDS = [
    "model",
    "dataset",
    "protocol",
    "distance",
    "frames_per_sequence",
    "mAP",
    "rank1",
]


def _write_summary(path: Path, rows: list[dict[str, object]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FIELDS})
    return path


def _row(
    model: str,
    dataset: str,
    protocol: str,
    distance: str,
    frames: object,
    mAP: float,
    rank1: float,
) -> dict[str, object]:
    return {
        "model": model,
        "dataset": dataset,
        "protocol": protocol,
        "distance": distance,
        "frames_per_sequence": frames,
        "mAP": mAP,
        "rank1": rank1,
    }


def test_builds_bar_and_frame_figures(tmp_path: Path) -> None:
    summary = _write_summary(
        tmp_path / "summary.csv",
        [
            _row("clipreid", "market1501", "market1501", "cosine", "", 0.896529, 0.953682),
            _row("transreid", "market1501", "market1501", "cosine", "", 0.87181, 0.946853),
            _row("clipreid", "market1501", "market1501", "native", "", 0.90, 0.95),
            _row("clipreid", "ccvid", "ccvid_general", "cosine", 1, 0.651652, 0.690647),
            _row("clipreid", "ccvid", "ccvid_general", "cosine", 4, 0.76835, 0.781775),
            _row("clipreid", "ccvid", "ccvid_general", "cosine", 8, 0.766077, 0.781775),
        ],
    )

    paths = build_figures(summary, tmp_path / "figures", distance="cosine")

    names = {path.name for path in paths}
    assert names == {
        "market1501-mAP.png",
        "market1501-rank1.png",
        "ccvid-ccvid_general-frames-mAP.png",
        "ccvid-ccvid_general-frames-rank1.png",
    }
    assert all(path.stat().st_size > 1000 for path in paths)


def test_missing_distance_raises(tmp_path: Path) -> None:
    summary = _write_summary(
        tmp_path / "summary.csv",
        [_row("clipreid", "market1501", "market1501", "cosine", "", 0.9, 0.9)],
    )
    with pytest.raises(ValueError, match="distance=native"):
        build_figures(summary, tmp_path / "figures", distance="native")


def test_missing_columns_raise(tmp_path: Path) -> None:
    path = tmp_path / "summary.csv"
    path.write_text("model,dataset\nclipreid,market1501\n", encoding="utf-8")
    with pytest.raises(ValueError, match="缺少字段"):
        build_figures(path, tmp_path / "figures")
