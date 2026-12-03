# 报告与图表

- `report.md`：报告正文。
- `tables/`：由 `scripts/build_tables.py` 从统一评测 `metrics.json` 生成，
  输出 `summary.csv` 与 `summary.md`，禁止手改。
- `figures/`：由脚本生成的图，文件名含实验名与指标。
- 每张表/图注明来源 run id。
- 提交前确认：数字与 `docs/EXPERIMENTS.md` 一致，图可由命令重建。
