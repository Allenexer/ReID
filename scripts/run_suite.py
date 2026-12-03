#!/usr/bin/env python
"""统一实验入口：按 suite 配置运行模型、统一评测并生成表格。"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.reid.suite import load_suite, plan_commands  # noqa: E402


def _display(argv: tuple[str, ...]) -> str:
    return shlex.join(["python", *argv])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True, help="suite YAML 路径")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    args = parser.parse_args()

    suite_path = args.suite if args.suite.is_absolute() else ROOT / args.suite
    try:
        suite = load_suite(suite_path)
    except (OSError, ValueError) as error:
        parser.exit(1, "suite 配置无效：{}\n".format(error))
    commands = plan_commands(suite)

    if args.dry_run:
        for command in commands:
            print("[{}] {}".format(command.purpose, _display(command.argv)))
        return

    for command in commands:
        print("[{}] {}".format(command.purpose, _display(command.argv)), flush=True)
        try:
            subprocess.run([sys.executable, *command.argv], cwd=ROOT, check=True)
        except subprocess.CalledProcessError as error:
            parser.exit(
                error.returncode,
                "命令失败（{}）：{}\n".format(command.purpose, _display(command.argv)),
            )


if __name__ == "__main__":
    main()
