#!/usr/bin/env python
"""从 reports/tables/summary.csv 生成报告图表。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reid.figures import build_figures  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("reports/tables/summary.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--distance", choices=("native", "cosine"), default="cosine")
    args = parser.parse_args()
    try:
        paths = build_figures(args.summary, args.output_dir, distance=args.distance)
    except (OSError, ValueError) as error:
        parser.exit(1, "生成图表失败：{}\n".format(error))
    if not paths:
        parser.exit(1, "没有可绘制的记录；同一数据集/协议至少需要两行数据\n")
    for path in paths:
        print("已生成：{}".format(path))


if __name__ == "__main__":
    main()
