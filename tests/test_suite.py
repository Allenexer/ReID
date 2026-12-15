import textwrap
from pathlib import Path

import pytest

from src.reid.suite import load_suite, plan_commands

ROOT = Path(__file__).resolve().parents[1]


def _write_suite(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "suite.yml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


def test_market1501_suite_plans_run_evaluate_and_tables() -> None:
    suite = load_suite(ROOT / "configs" / "suites" / "market1501.yml")
    commands = plan_commands(suite)

    assert suite.name == "market1501-baselines"
    assert len(suite.experiments) == 2
    assert commands[0].argv[:2] == ("scripts/run_transreid.py", "--config")
    assert "--manifest" in commands[0].argv
    assert commands[0].argv[-4:] == ("--batch-size", "8", "--seed", "1234")

    evaluate = [command for command in commands if command.argv[0] == "scripts/evaluate.py"]
    assert len(evaluate) == 4
    assert {command.argv[command.argv.index("--distance") + 1] for command in evaluate} == {
        "native",
        "cosine",
    }
    assert commands[-1].argv[0] == "scripts/build_tables.py"


def test_ccvid_suite_passes_frames_and_three_protocols() -> None:
    suite = load_suite(ROOT / "configs" / "suites" / "ccvid_clipreid.yml")
    commands = plan_commands(suite)

    assert [experiment.frames for experiment in suite.experiments] == [1, 4, 8]
    assert commands[0].argv[:2] == ("scripts/run_clipreid.py", "--config")
    assert "--frames" in commands[0].argv
    evaluate = [command for command in commands if command.argv[0] == "scripts/evaluate.py"]
    assert len(evaluate) == 3 * 3 * 2
    assert len(commands) == 3 + 18 + 1


def test_invalid_runner_is_rejected(tmp_path: Path) -> None:
    path = _write_suite(
        tmp_path,
        """
        suite: bad
        experiments:
          - name: bad
            run_id: bad-run
            runner: unknown
            config: configs/x.yml
            protocols: [market1501]
            distances: [native]
        """,
    )
    with pytest.raises(ValueError, match="runner"):
        load_suite(path)


def test_duplicate_run_id_is_rejected(tmp_path: Path) -> None:
    path = _write_suite(
        tmp_path,
        """
        suite: bad
        experiments:
          - name: one
            run_id: same-run
            runner: clipreid
            config: configs/x.yml
            protocols: [market1501]
            distances: [native]
          - name: two
            run_id: same-run
            runner: clipreid
            config: configs/y.yml
            protocols: [market1501]
            distances: [native]
        """,
    )
    with pytest.raises(ValueError, match="run_id"):
        load_suite(path)


def test_transreid_without_manifest_is_rejected(tmp_path: Path) -> None:
    missing_manifest = _write_suite(
        tmp_path,
        """
        suite: bad
        experiments:
          - name: bad
            run_id: bad-run
            runner: transreid
            config: configs/x.yml
            protocols: [market1501]
            distances: [native]
        """,
    )
    with pytest.raises(ValueError, match="manifest"):
        load_suite(missing_manifest)


def test_ccvid_transreid_suite_keeps_frames_manifest_and_all_protocols() -> None:
    suite = load_suite(ROOT / "configs/suites/ccvid_transreid.yml")
    commands = plan_commands(suite)
    assert [experiment.frames for experiment in suite.experiments] == [1, 4, 8]
    runs = [command.argv for command in commands if command.argv[0].endswith("run_transreid.py")]
    assert len(runs) == 3
    for argv, frames in zip(runs, ("1", "4", "8")):
        assert argv[argv.index("--frames") + 1] == frames
        assert f"ccvid-t{frames}" in argv[argv.index("--manifest") + 1]
    assert len([c for c in commands if c.argv[0] == "scripts/evaluate.py"]) == 18


def test_unknown_protocol_is_rejected(tmp_path: Path) -> None:
    path = _write_suite(
        tmp_path,
        """
        suite: bad
        experiments:
          - name: bad
            run_id: bad-run
            runner: clipreid
            config: configs/x.yml
            protocols: [unknown]
            distances: [native]
        """,
    )
    with pytest.raises(ValueError, match="protocols"):
        load_suite(path)
