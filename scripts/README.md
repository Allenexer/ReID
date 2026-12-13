# 脚本

- `setup_third_party.sh` — 按固定 commit 克隆 TransReID/CLIP-ReID 并打补丁（可用）。
- `run_clipreid.py` — C 的 CLIP-ReID 入口：在根目录运行
  `python scripts/run_clipreid.py`，保存配置、环境、上游指标及原始特征/距离矩阵；
  CCVID 单帧使用 `--config configs/clipreid/ccvid_single_frame.yml`；
  多帧使用 `--config configs/clipreid/ccvid_multiframe.yml --frames 8`；
  可用 `--dry-run` 检查路径，详见 [`docs/CLIPREID.md`](../docs/CLIPREID.md)。
- `check_dataset.py` — A 的数据校验与 manifest 生成，输出 JSON 索引、split CSV 和
  同名 `.validation.json`；`--verify-images` 全量解码，已有目标拒绝覆盖。
- `evaluate.py` — A 的基线归档评测，仅接收 `status=success` 的同次归档，
  选择 native 或从特征重算 cosine；写入新目录，保留原指标和数组。
- `run_transreid.py` — B 的 TransReID Market1501 / VReID 入口；保存完整特征、
  距离矩阵、清单、配置、环境和 git 版本。VReID 支持 `--frames` 轨迹抽帧与均值聚合。
- `log_to_metrics.py` — 将已有 TransReID/CLIP-ReID `test_log.txt` 转成指标 JSON；
  完整归档优先使用 `run_transreid.py`。
- `build_tables.py` — D 的汇总入口：扫描
  `outputs/*/evaluation/<protocol>/<distance>/metrics.json`，只接收
  `status=success` 且 `evaluation_source=reid_unified` 的结果，生成
  `reports/tables/summary.{csv,md}`；生成文件禁止手改。
- `run_suite.py` — D 的统一实验入口：读取 `configs/suites/*.yml`，依次运行模型、
  统一评测并生成表格；`--dry-run` 只打印命令。suite 中的 `run_id` 决定
  `outputs/<run_id>/`，已有目录会被各 runner 拒绝覆盖。
- `build_figures.py` — D 的图表入口：读取 `reports/tables/summary.csv`，
  按数据集/协议生成 `reports/figures/*.png`；默认使用 cosine 口径，
  可用 `--distance native` 切换。
- `run_linear_probe.py` — D 的线性分类器最小实验：用已有 run 的特征，
  按身份划分训练/测试，输出 `reports/tables/linear_probe.json`。
统一实验入口由 D 接入。Move 标准表可登记，正式相机过滤协议待课程确认。

在 `ReID/` 执行，路径参数均相对当前调用目录：

```bash
conda run -n rl_v2 python scripts/check_dataset.py --dataset market1501 \
  --root data/raw --manifest data/processed/manifests/market1501.json
conda run -n rl_v2 python scripts/check_dataset.py --dataset ccvid \
  --root data/raw/ccvid --manifest data/processed/manifests/ccvid.json --verify-images
conda run -n rl_v2 python scripts/check_dataset.py --dataset move \
  --root data/raw/move --labels data/processed/move_labels.csv \
  --manifest data/processed/manifests/move.json
conda run -n rl_v2 python scripts/evaluate.py --run-dir outputs/<run> \
  --protocol ccvid_cc --distance cosine \
  --output-dir outputs/<run>/evaluation/ccvid_cc/cosine
conda run -n rl_v2 python scripts/run_transreid.py \
  --manifest data/processed/manifests/market1501.json
```

协议可选 `market1501,ccvid_general,ccvid_cc,ccvid_sc`。
完整契约及验收命令见 [`A_EVALUATION.md`](../docs/A_EVALUATION.md)。
