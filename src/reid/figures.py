"""从报告表格生成静态图表。"""

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from matplotlib.figure import Figure
from matplotlib.patches import Patch

# 参考 dataviz 默认分类色板；顺序固定，按实体分配，不按排名。
CATEGORICAL = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
SURFACE = "#ffffff"
METRICS = ("mAP", "rank1")
METRIC_TITLES = {"mAP": "mAP", "rank1": "Rank-1"}
REQUIRED_FIELDS = {
    "model",
    "dataset",
    "protocol",
    "distance",
    "frames_per_sequence",
    "mAP",
    "rank1",
}


@dataclass(frozen=True)
class SummaryRow:
    model: str
    dataset: str
    protocol: str
    distance: str
    frames: Optional[int]
    mAP: float
    rank1: float


def read_summary(path: Path) -> List[SummaryRow]:
    """读取 build_tables.py 生成的 summary.csv。"""
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        missing = REQUIRED_FIELDS - fields
        if missing:
            raise ValueError("summary.csv 缺少字段：{}".format(", ".join(sorted(missing))))
        rows = []
        for raw in reader:
            frames = raw["frames_per_sequence"].strip()
            rows.append(
                SummaryRow(
                    model=raw["model"],
                    dataset=raw["dataset"],
                    protocol=raw["protocol"],
                    distance=raw["distance"],
                    frames=None if not frames else int(frames),
                    mAP=_metric(raw, "mAP"),
                    rank1=_metric(raw, "rank1"),
                )
            )
    return rows


def _metric(raw: dict, key: str) -> float:
    try:
        value = float(raw[key])
    except (TypeError, ValueError) as error:
        raise ValueError("{} 不是数值：{!r}".format(key, raw.get(key))) from error
    if not 0.0 <= value <= 1.0:
        raise ValueError("{} 须在 0～1 之间".format(key))
    return value


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-") or "unnamed"


def _location(dataset: str, protocol: str) -> str:
    return dataset if dataset == protocol else "{} / {}".format(dataset, protocol)


def _metric_value(row: SummaryRow, metric: str) -> float:
    return row.mAP if metric == "mAP" else row.rank1


def _style_axes(axes: object) -> None:
    axes.set_ylim(0, 105)
    axes.set_yticks(range(0, 101, 20))
    axes.set_yticklabels(["{:.0f}%".format(value) for value in range(0, 101, 20)])
    axes.grid(axis="y", color=GRID, linewidth=0.8, linestyle="-")
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(BASELINE)
        axes.spines[side].set_linewidth(0.8)
    axes.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)


def _save(figure: Figure, path: Path) -> Path:
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor=SURFACE)
    return path


def _bar_chart(rows: Sequence[SummaryRow], metric: str, path: Path, title: str) -> Path:
    models = sorted({row.model for row in rows})
    colors = {model: CATEGORICAL[index] for index, model in enumerate(models)}
    ordered = sorted(rows, key=lambda row: (models.index(row.model), row.frames or 0))
    positions = list(range(len(ordered)))
    values = [_metric_value(row, metric) * 100 for row in ordered]
    labels = [
        row.model if row.frames is None else "{} ({} frames)".format(row.model, row.frames)
        for row in ordered
    ]

    figure = Figure(figsize=(6.4, 3.8), facecolor=SURFACE)
    axes = figure.add_subplot(111)
    axes.bar(
        positions,
        values,
        width=0.12,
        color=[colors[row.model] for row in ordered],
        edgecolor="none",
    )
    axes.set_xticks(positions)
    axes.set_xticklabels(labels)
    axes.margins(x=0.18)
    _style_axes(axes)
    axes.set_title(title, loc="left", color=TEXT_PRIMARY, fontsize=12, pad=12)
    for position, value in zip(positions, values):
        axes.text(
            position,
            value + 1.5,
            "{:.1f}%".format(value),
            ha="center",
            va="bottom",
            fontsize=9,
            color=TEXT_PRIMARY,
        )
    if len(models) >= 2:
        axes.legend(
            handles=[Patch(color=colors[model]) for model in models],
            labels=models,
            frameon=False,
            fontsize=9,
            labelcolor=TEXT_SECONDARY,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0,
        )
    return _save(figure, path)


def _has_frame_trend(rows: Sequence[SummaryRow]) -> bool:
    by_model: Dict[str, set] = {}
    for row in rows:
        if row.frames is not None:
            by_model.setdefault(row.model, set()).add(row.frames)
    return any(len(frames) >= 2 for frames in by_model.values())


def _line_chart(rows: Sequence[SummaryRow], metric: str, path: Path, title: str) -> Path:
    models = sorted({row.model for row in rows})
    points: Dict[str, List[Tuple[int, float]]] = {}
    for row in rows:
        if row.frames is not None:
            points.setdefault(row.model, []).append((row.frames, _metric_value(row, metric) * 100))

    figure = Figure(figsize=(6.4, 3.8), facecolor=SURFACE)
    axes = figure.add_subplot(111)
    for index, model in enumerate(models):
        series = sorted(points.get(model, []))
        if not series:
            continue
        color = CATEGORICAL[index]
        axes.plot(
            [frame for frame, _ in series],
            [value for _, value in series],
            color=color,
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            label=model,
        )
        axes.text(
            series[-1][0] + 0.15,
            series[-1][1],
            "{:.1f}%".format(series[-1][1]),
            ha="left",
            va="center",
            fontsize=9,
            color=TEXT_PRIMARY,
        )
    frames = sorted({row.frames for row in rows if row.frames is not None})
    axes.set_xticks(frames)
    axes.set_xlabel("Frames per sequence", color=TEXT_SECONDARY, fontsize=9)
    axes.margins(x=0.18)
    _style_axes(axes)
    axes.set_title(title, loc="left", color=TEXT_PRIMARY, fontsize=12, pad=12)
    if len(models) >= 2:
        axes.legend(
            frameon=False,
            fontsize=9,
            labelcolor=TEXT_SECONDARY,
            loc="upper left",
        )
    return _save(figure, path)


def build_figures(summary_path: Path, output_dir: Path, *, distance: str = "cosine") -> List[Path]:
    """按数据集/协议生成柱状图或帧数趋势图。"""
    if distance not in ("native", "cosine"):
        raise ValueError("distance 须为 native 或 cosine")
    rows = [row for row in read_summary(summary_path) if row.distance == distance]
    if not rows:
        raise ValueError("summary.csv 中没有 distance={} 的记录".format(distance))

    groups: Dict[Tuple[str, str], List[SummaryRow]] = {}
    for row in rows:
        groups.setdefault((row.dataset, row.protocol), []).append(row)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for (dataset, protocol), group in sorted(groups.items()):
        stem = _slug(dataset if dataset == protocol else "{}-{}".format(dataset, protocol))
        trend = _has_frame_trend(group)
        if trend:
            models = sorted({row.model for row in group})
            subject = models[0] if len(models) == 1 else "by model"
            for metric in METRICS:
                title = "{} — {} vs frames ({}, {})".format(
                    _location(dataset, protocol),
                    METRIC_TITLES[metric],
                    subject,
                    distance,
                )
                paths.append(
                    _line_chart(
                        group,
                        metric,
                        output / "{}-frames-{}.png".format(stem, metric),
                        title,
                    )
                )
        elif len(group) >= 2:
            for metric in METRICS:
                title = "{} — {} ({})".format(
                    _location(dataset, protocol), METRIC_TITLES[metric], distance
                )
                paths.append(
                    _bar_chart(
                        group,
                        metric,
                        output / "{}-{}.png".format(stem, metric),
                        title,
                    )
                )
    return paths
