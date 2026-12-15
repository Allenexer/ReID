#!/usr/bin/env python
"""汇总统一评测结果，生成 reports/tables 下的 CSV 与 Markdown 表格。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reid.summary import discover_evaluations, merge_saved_table, write_tables  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/tables"))
    parser.add_argument(
        "--merge-existing", action="store_true",
        help="保留已有 CSV 中其他机器的汇总记录，本机结果按相对产物路径更新",
    )
    args = parser.parse_args()
    if not args.outputs_root.is_dir():
        parser.exit(1, "输出根目录不存在：{}\n".format(args.outputs_root))
    records, skipped = discover_evaluations(args.outputs_root)
    for item in skipped:
        print("跳过：{}（{}）".format(item.path, item.reason), file=sys.stderr)
    if args.merge_existing:
        records = merge_saved_table(records, args.output_dir / "summary.csv")
    csv_path, markdown_path = write_tables(records, args.output_dir)
    print("汇总 {} 条评测记录；CSV={}，Markdown={}".format(len(records), csv_path, markdown_path))


if __name__ == "__main__":
    main()
