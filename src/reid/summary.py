"""汇总统一评测产物，生成可追溯的报告表格。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from .storage import read_json

EVALUATION_SOURCE = "reid_unified"
DISTANCES = ("native", "cosine")
DISTANCE_ORDER = {name: index for index, name in enumerate(DISTANCES)}

CSV_FIELDS = (
    "model",
    "dataset",
    "protocol",
    "distance",
    "distance_metric",
    "frames_per_sequence",
    "run_id",
    "source_run",
    "mAP",
    "rank1",
    "rank5",
    "rank10",
    "num_valid_query",
    "num_skipped_query",
    "metrics_path",
)


@dataclass(frozen=True)
class EvaluationRecord:
    """一条统一的 evaluation/<protocol>/<distance>/metrics.json 记录。"""

    model: str
    dataset: str
    protocol: str
    distance: str
    distance_metric: str
    frames: Optional[int]
    run_id: str
    source_run: str
    mAP: float
    rank1: float
    rank5: Optional[float]
    rank10: Optional[float]
    num_valid_query: Optional[int]
    num_skipped_query: Optional[int]
    metrics_path: str


@dataclass(frozen=True)
class SkippedEvaluation:
    """未纳入表格的评测目录及原因。"""

    path: Path
    reason: str


def _text(metrics: dict, key: str) -> str:
    value = metrics.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("缺少非空字段 {}".format(key))
    return value


def _metric(metrics: dict, key: str, required: bool = True) -> Optional[float]:
    value = metrics.get(key)
    if value is None and not required:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or value != value
        or value in (float("inf"), float("-inf"))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError("{} 须为 0～1 有限数值".format(key))
    return float(value)


def _count(metrics: dict, key: str) -> Optional[int]:
    value = metrics.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("{} 须为非负整数".format(key))
    return value


def _frames(metrics: dict) -> Optional[int]:
    value = metrics.get("frames_per_sequence")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("frames_per_sequence 须为正整数")
    return value


def _record_from(path: Path, metrics: dict, outputs_root: Path) -> EvaluationRecord:
    if metrics.get("evaluation_source") != EVALUATION_SOURCE:
        raise ValueError("evaluation_source 不是 {}".format(EVALUATION_SOURCE))
    distance = _text(metrics, "distance")
    if distance not in DISTANCES:
        raise ValueError("不支持的距离口径：{}".format(distance))
    source_run = _text(metrics, "source_run")
    run_id = Path(source_run).name
    if not run_id:
        raise ValueError("source_run 缺少目录名")
    try:
        metrics_path = path.relative_to(outputs_root).as_posix()
    except ValueError as error:
        raise ValueError("metrics.json 不在输出根目录下") from error
    return EvaluationRecord(
        model=_text(metrics, "model"),
        dataset=_text(metrics, "dataset"),
        protocol=_text(metrics, "protocol"),
        distance=distance,
        distance_metric=_text(metrics, "distance_metric"),
        frames=_frames(metrics),
        run_id=run_id,
        source_run=source_run,
        mAP=_metric(metrics, "mAP"),
        rank1=_metric(metrics, "rank1"),
        rank5=_metric(metrics, "rank5", required=False),
        rank10=_metric(metrics, "rank10", required=False),
        num_valid_query=_count(metrics, "num_valid_query"),
        num_skipped_query=_count(metrics, "num_skipped_query"),
        metrics_path=metrics_path,
    )


def _sort_key(record: EvaluationRecord) -> tuple:
    return (
        record.dataset,
        record.model,
        record.protocol,
        -1 if record.frames is None else record.frames,
        DISTANCE_ORDER.get(record.distance, len(DISTANCES)),
        record.run_id,
    )


def discover_evaluations(
    outputs_root: Path,
) -> Tuple[List[EvaluationRecord], List[SkippedEvaluation]]:
    """只收集显式统一评测目录中 status=success 的记录。"""
    root = Path(outputs_root)
    records: List[EvaluationRecord] = []
    skipped: List[SkippedEvaluation] = []
    seen = set()
    for path in sorted(root.glob("*/evaluation/*/*/metrics.json")):
        status_path = path.parent / "status.json"
        try:
            status = read_json(status_path)
        except FileNotFoundError:
            skipped.append(SkippedEvaluation(path, "缺少 status.json"))
            continue
        except (OSError, ValueError) as error:
            skipped.append(SkippedEvaluation(path, "status.json 无法读取：{}".format(error)))
            continue
        if status.get("status") != "success":
            skipped.append(SkippedEvaluation(path, "status 不是 success"))
            continue
        try:
            record = _record_from(path, read_json(path), root)
        except (OSError, ValueError) as error:
            skipped.append(SkippedEvaluation(path, str(error)))
            continue
        key = (record.source_run, record.protocol, record.distance)
        if key in seen:
            skipped.append(SkippedEvaluation(path, "重复的 source_run/protocol/distance"))
            continue
        seen.add(key)
        records.append(record)
    return sorted(records, key=_sort_key), skipped


def _percent(value: Optional[float]) -> str:
    return "—" if value is None else "{:.1%}".format(value)


def merge_saved_table(
    records: Iterable[EvaluationRecord], csv_path: Path
) -> List[EvaluationRecord]:
    """保留其他机器已归档的汇总行；本机新记录按产物相对路径覆盖旧行。"""
    import csv
    from dataclasses import replace

    merged = {}
    if csv_path.is_file():
        with csv_path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != CSV_FIELDS:
                raise ValueError("已有汇总 CSV 字段与当前格式不一致")
            for row in reader:
                metrics = dict(row, evaluation_source=EVALUATION_SOURCE)
                for key in ("mAP", "rank1", "rank5", "rank10"):
                    metrics[key] = float(row[key]) if row[key] else None
                for key in ("frames_per_sequence", "num_valid_query", "num_skipped_query"):
                    metrics[key] = int(row[key]) if row[key] else None
                path = Path(row["metrics_path"])
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError("已有汇总 metrics_path 须为输出根目录内的相对路径")
                record = _record_from(Path("outputs") / path, metrics, Path("outputs"))
                merged[record.metrics_path] = replace(record, run_id=row["run_id"])
    for record in records:
        merged[record.metrics_path] = record
    return sorted(merged.values(), key=_sort_key)


def _csv_value(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, float):
        return round(value, 6)
    return value


def _csv_text(records: Iterable[EvaluationRecord]) -> str:
    import csv
    import io

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for record in records:
        writer.writerow(
            {
                "model": record.model,
                "dataset": record.dataset,
                "protocol": record.protocol,
                "distance": record.distance,
                "distance_metric": record.distance_metric,
                "frames_per_sequence": _csv_value(record.frames),
                "run_id": record.run_id,
                "source_run": record.source_run,
                "mAP": _csv_value(record.mAP),
                "rank1": _csv_value(record.rank1),
                "rank5": _csv_value(record.rank5),
                "rank10": _csv_value(record.rank10),
                "num_valid_query": _csv_value(record.num_valid_query),
                "num_skipped_query": _csv_value(record.num_skipped_query),
                "metrics_path": record.metrics_path,
            }
        )
    return buffer.getvalue()


def _markdown(records: Iterable[EvaluationRecord]) -> str:
    lines = [
        "# 实验汇总",
        "",
        "> 由 `scripts/build_tables.py` 自动生成，请勿手改。",
        "> 只收录 `evaluation_source=reid_unified` 且 `status=success` 的结果；",
        "> native 与 cosine 是同一 run 的两种距离口径，不重复计数。",
        "> 使用 --merge-existing 时保留其他机器已发布的汇总行；其原始归档不在本机时，未重新核验。",
        "",
    ]
    rows = list(records)
    if not rows:
        lines.extend(["（暂无成功的统一评测结果）", ""])
        return "\n".join(lines)
    lines.extend(
        [
            "| 模型 | 数据集 | 协议 | 距离 | 帧数 | mAP | Rank-1 | Rank-5 | Rank-10 | 来源 run |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for record in rows:
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | `{}` |".format(
                record.model,
                record.dataset,
                record.protocol,
                record.distance,
                "—" if record.frames is None else record.frames,
                _percent(record.mAP),
                _percent(record.rank1),
                _percent(record.rank5),
                _percent(record.rank10),
                record.run_id,
            )
        )
    lines.append("")
    return "\n".join(lines)


def _atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    temporary.replace(path)


def write_tables(records: Iterable[EvaluationRecord], output_dir: Path) -> Tuple[Path, Path]:
    """写出 summary.csv 与 summary.md，返回两个路径。"""
    rows = sorted(records, key=_sort_key)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "summary.csv"
    markdown_path = output / "summary.md"
    _atomic_write(csv_path, _csv_text(rows))
    _atomic_write(markdown_path, _markdown(rows))
    return csv_path, markdown_path
