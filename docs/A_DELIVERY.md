# A 交付说明（2026-12-06）

接收人：D（集成与报告负责人）；数据与接口说明可同步 B/C。
对应工作区 `prompt/requests.md` 第 3 项。按第 3.1 项允许的测试压缩包方式交付，
同时将 A 的七个测试模块整理到仓库 `tests/`，修正了项目定位路径。
本轮不向 GitHub 推送或创建 PR；交付包提供基于主线的完整代码补丁供 review/应用。

## 分支与数据

- 当前工作分支：`a_delivery`；基线为 `f312afc0e1679a942f8190ae2c17eadf509620e5`。
- 本轮只读核实 GitHub `main` 也是该提交，已包含 A/B/C/D 的已合并代码。
- `../VReID.zip` 与 C 的 VReID 读取器匹配，已提取到 `data/raw/VReID/`。
- `.gitignore` 的 `data/*` 忽略原图、标签、校验文件和 manifest；原始 ZIP 位于仓库外。
- 新增 `check_dataset.py --dataset vreid`，复用 C 的轨迹读取器，生成单帧测试清单。

## 提供给 D 的内容

文件名：`ReID-A-results-20261206.zip`。包内包括：

1. `tests/`：完整测试文件与运行说明，不依赖旧的工作区外测试目录。
2. `code/a_delivery.patch`：基于上述主线提交的源码、测试、Git 忽略说明与文档补丁。
3. `data/processed/manifests/`：Market1501、CCVID、VReID 的索引、CSV 和 validation JSON。
4. `reports/a_tests_20261206.xml` 和 `reports/a_delivery_20261206.json`：本轮结果与来源指纹。
5. `data/archives/vreid/` 下的小型准备/复验记录及原包校验和；不含原始图片或 ZIP。
6. 包内 `README.md` 与 `SHA256SUMS`：应用方法、交接边界和完整性检查。

解压到独立目录，先阅读包内 README。代码补丁应用到基线仓库；manifest 通过文件传送，
不加入 Git。接收方已有同名 manifest 时先比对，避免覆盖对方机器的来源记录。
清单的 data_root 相对索引解析；本机目录布局和实际运行采样仍以生产者归档为准。

## 本轮验证

- 完整测试：**172 passed，2 skipped**；跳过项为未提供真实运行目录的 native/cosine 对拍。
- 固定上游的手算/随机矩阵与两个 Market1501 读取器逐行对照均通过。
- `python -m ruff check .` 通过，`git diff --check` 通过。
- Market1501：32217 张图片重新全量解码；train/query/gallery 清单指纹一致。
- CCVID：347833 帧重新全量解码；train/query/gallery 清单指纹一致。
- VReID：全部 ZIP 条目 CRC 通过；18660 张图片全量解码，其中测试帧 12600 张。
- VReID query/gallery 各 186 轨迹，各 186 ID；相机分别为 1/2，186 个 query 都有有效正样本。

本机使用 `rl_v2` 的 Python 3.10.20 / NumPy 2.2.6。缺失的 PyYAML/yacs/ruff 临时安装到
`/tmp/reid-a-delivery-deps`；固定上游源码通过 GitHub 读取到 `/tmp/reid-a-delivery-upstream`，
按测试内的 SHA256 核验。CCVID 上游子进程单独使用 `/tmp/reid-a-delivery-upstream-deps`
的 NumPy 1.26.4。接收方的常规准备命令见 `tests/README.md`，不依赖这些本机临时目录。
本轮只验证数据与评测器，未运行模型推理，不声称复现基线环境或模型性能。

## Move / VReID 状态

> 2026-12-13 更新：课程确认 VReID 即 Move，以下表述已按此更新。

1. **已取得的数据**：用户在 2026-12-06 提供 VReID 结构包；该包与 C 的已有入口匹配。
   本机已完成解压、标签/划分读取、校验和 VReID manifest 生成，可立即交付。
2. **明确的 VReID 口径**：`query_IDX.mat` 指定 query，其余测试轨迹为 gallery，
   保留原始 pid/camid；评测剔除同身份同相机 gallery。
3. **Move 发布状态**：课程已确认 VReID 即 Move；VReID 数据已于 2026-12-06 接收。
   旧文档写的 200 ID/800 query 为过时记录，以本包 186 query / 186 gallery 为准。
4. **Move manifest**：VReID manifest 已完成，即 Move manifest；报告与数据文档统一写作
   Move（VReID），协议名保留 `vreid`。

## B/C 结果交付状态

- B（2026-12-14 已完成）：`outputs/transreid-market/evaluation/market1501/` 下的
  `native/` 与 `cosine/` 均包含 `metrics.json`、`status.json` 和
  `verification.json`；原始 Colab 配置保存在 `config.colab.yaml`。
- C：原需求列出的 4 个 run、10 份统一评测结果；本次没有这些实际运行归档。
- 默认单帧数据 manifest 不替代 C 的 4/8 帧实际采样 CSV。
- 本包没有伪造模型 `metrics.json`；数据校验和测试结果不能用于模型性能汇总。

D 收齐 B/C 的结果后再运行 `scripts/build_tables.py`、`scripts/build_figures.py` 并完善报告。
