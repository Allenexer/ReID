"""统一实验入口的配置解析与命令编排。"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Mapping, Optional, Tuple

import yaml

from .metrics import PROTOCOLS

RUNNERS = {
    "clipreid": "scripts/run_clipreid.py",
    "transreid": "scripts/run_transreid.py",
}
DISTANCES = ("native", "cosine")
BUILD_TABLES = "scripts/build_tables.py"
RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]+")


@dataclass(frozen=True)
class Experiment:
    name: str
    run_id: str
    runner: str
    config: str
    protocols: Tuple[str, ...]
    distances: Tuple[str, ...]
    frames: Optional[int] = None
    manifest: Optional[str] = None
    batch_size: Optional[int] = None
    seed: Optional[int] = None


@dataclass(frozen=True)
class Suite:
    name: str
    experiments: Tuple[Experiment, ...]


@dataclass(frozen=True)
class Command:
    purpose: str
    argv: Tuple[str, ...]


def _string(mapping: Mapping, key: str, location: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("{}：{} 须为非空字符串".format(location, key))
    return value


def _string_list(
    mapping: Mapping, key: str, location: str, allowed: Tuple[str, ...]
) -> Tuple[str, ...]:
    value = mapping.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError("{}：{} 须为非空列表".format(location, key))
    items = []
    for item in value:
        if not isinstance(item, str) or item not in allowed:
            raise ValueError("{}：{} 含非法值 {!r}".format(location, key, item))
        items.append(item)
    if len(set(items)) != len(items):
        raise ValueError("{}：{} 含重复值".format(location, key))
    return tuple(items)


def _optional_int(mapping: Mapping, key: str, location: str, minimum: int) -> Optional[int]:
    value = mapping.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError("{}：{} 须为不小于 {} 的整数".format(location, key, minimum))
    return value


def _experiment(raw: object, index: int) -> Experiment:
    location = "experiments[{}]".format(index)
    if not isinstance(raw, Mapping):
        raise ValueError("{}：须为映射".format(location))
    name = _string(raw, "name", location)
    run_id = _string(raw, "run_id", location)
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError("{}：run_id 只允许字母、数字、点、下划线和连字符".format(location))
    runner = _string(raw, "runner", location)
    if runner not in RUNNERS:
        raise ValueError("{}：未知 runner {!r}".format(location, runner))
    config = _string(raw, "config", location)
    protocols = _string_list(raw, "protocols", location, PROTOCOLS)
    distances = _string_list(raw, "distances", location, DISTANCES)
    frames = _optional_int(raw, "frames", location, 1)
    manifest = raw.get("manifest")
    if manifest is not None and (not isinstance(manifest, str) or not manifest.strip()):
        raise ValueError("{}：manifest 须为非空字符串".format(location))
    if runner == "transreid" and (frames is not None or manifest is None):
        raise ValueError("{}：TransReID 需要 manifest，且不支持 frames".format(location))
    if runner == "clipreid" and manifest is not None:
        raise ValueError("{}：CLIP-ReID 入口不支持 manifest".format(location))
    return Experiment(
        name=name,
        run_id=run_id,
        runner=runner,
        config=config,
        protocols=protocols,
        distances=distances,
        frames=frames,
        manifest=manifest,
        batch_size=_optional_int(raw, "batch_size", location, 1),
        seed=_optional_int(raw, "seed", location, 0),
    )


def load_suite(path: Path) -> Suite:
    """读取并校验 suite YAML。"""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError("suite YAML 解析失败：{}".format(error)) from error
    if not isinstance(data, Mapping):
        raise ValueError("suite 顶层须为映射")
    name = _string(data, "suite", "suite")
    raw_experiments = data.get("experiments")
    if not isinstance(raw_experiments, list) or not raw_experiments:
        raise ValueError("suite：experiments 须为非空列表")
    experiments = tuple(_experiment(item, index) for index, item in enumerate(raw_experiments))
    run_ids = [experiment.run_id for experiment in experiments]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("suite：run_id 不能重复")
    return Suite(name, experiments)


def plan_commands(suite: Suite) -> List[Command]:
    """按实验顺序生成运行、评测和汇总命令。"""
    commands: List[Command] = []
    for experiment in suite.experiments:
        run_dir = Path("outputs") / experiment.run_id
        argv = [
            RUNNERS[experiment.runner],
            "--config",
            experiment.config,
            "--output-dir",
            run_dir.as_posix(),
        ]
        if experiment.frames is not None:
            argv.extend(["--frames", str(experiment.frames)])
        if experiment.manifest is not None:
            argv.extend(["--manifest", experiment.manifest])
        if experiment.batch_size is not None:
            argv.extend(["--batch-size", str(experiment.batch_size)])
        if experiment.seed is not None:
            argv.extend(["--seed", str(experiment.seed)])
        commands.append(Command("run {}".format(experiment.name), tuple(argv)))

        for protocol in experiment.protocols:
            for distance in experiment.distances:
                output = run_dir / "evaluation" / protocol / distance
                commands.append(
                    Command(
                        "evaluate {} {} {}".format(experiment.name, protocol, distance),
                        (
                            "scripts/evaluate.py",
                            "--run-dir",
                            run_dir.as_posix(),
                            "--protocol",
                            protocol,
                            "--distance",
                            distance,
                            "--output-dir",
                            output.as_posix(),
                        ),
                    )
                )
    commands.append(
        Command(
            "build tables",
            (
                BUILD_TABLES,
                "--outputs-root",
                "outputs",
                "--output-dir",
                "reports/tables",
            ),
        )
    )
    return commands
