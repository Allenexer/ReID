# 基线部署

> 上游代码放在 `third_party/`（不入库），由脚本按固定 commit 克隆。
> 任何兼容性修改都放 `patches/`，不要直接手改上游后不记录。

## 1. 固定版本

| 基线 | 仓库 | Commit |
|---|---|---|
| TransReID | <https://github.com/heshuting555/TransReID> | `dec55046fcdfadee14e2c28e2df89305d8f7557a` |
| CLIP-ReID | <https://github.com/Syliz517/CLIP-ReID> | `eb1898b72c882875f478bebfc6d41644eece0a5d` |

拉取并打补丁：

```bash
bash scripts/setup_third_party.sh
```

脚本会：克隆两个仓库 → checkout 到上表 commit → 应用：

- `patches/transreid-py312.patch`：修复 PyTorch 2.x 已删除的 `torch._six`；
- `patches/transreid-timm.patch`：把 `RandomErasing(max_count=1)` 改成
  `count=1`，兼容新版 timm。

## 2. 环境

- 系统 Python 3.12.10，已装 torch 2.5.1+cu121（`torch.cuda.is_available() == True`）。
- 项目仍建议使用 `.venv`；建环境见 `docs/SETUP.md`。**不要升级到 torch 2.6+**：
  上游 `torch.load` 未传 `weights_only=False`，2.6 起默认值变化会导致加载失败。
- 两个上游还需要 `timm`、`yacs`、`opencv-python`。建议先装：
  `pip install timm==0.9.16 yacs==0.1.8 opencv-python`；跑通后写入
  `requirements.lock`。CLIP-ReID 首次运行会下载 CLIP 权重。

## 3. TransReID

配置文件：`configs/transreid/market1501.yml`（项目入口配置，基于上游普通 ViT baseline）。
需要覆盖的项：

| 配置 | 值 | 原因 |
|---|---|---|
| `DATASETS.ROOT_DIR` | `data/raw` | 项目入口使用项目根目录相对路径 |
| `MODEL.DEVICE_ID` | `'0'` | 默认 `'7'` 本机不存在 |
| `MODEL.PRETRAIN_CHOICE` | `'none'` | 推理时跳过 ImageNet 预训练；否则会去找配置里写死的 `/home/heshuting/...` 路径 |
| `TEST.IMS_PER_BATCH` | 先 `8`，再试 `16` | 默认 256，4GB 显存会 OOM |
| `DATALOADER.NUM_WORKERS` | `0` | Windows 多进程容易卡住 |
| `TEST.WEIGHT` | `checkpoints/transreid_market_vit_base.pth` | 必填 |
| `OUTPUT_DIR` | `outputs/<run>` | 日志目录 |

**权重**：打开 TransReID README 的 “Trained Models and logs (Size 256)”，
选 **Baseline(ViT)** 行的 **Market** 列（Google Drive）：
<https://drive.google.com/file/d/1crYsKRrW4eUq6abT4KK8_atMLFsbq56W/view?usp=sharing>
下载后重命名为 `checkpoints/transreid_market_vit_base.pth`。
本次实测文件 SHA256：
`beb3b1141f7fe89f1985c956c8d7ce77b92b0fd3b654c01e196ad2594a70a60b`。
这一行对应报告值 **mAP 87.1 / Rank-1 94.6**，适合先跑通。
如果想复现论文里的 TransReID 完整版（89.0 / 95.1），改用
`configs/Market/vit_transreid.yml` + 同表 **TransReID (ViT)** 行 Market 列的权重。

项目入口（在 `ReID/` 根目录运行）：

```bash
python scripts/run_transreid.py \
  --config configs/transreid/market1501.yml \
  --manifest data/processed/manifests/market1501.json \
  --batch-size 8 \
  --output-dir outputs/20261102-transreid-market
```

入口会复用 A 的 Market1501 清单顺序，并保存 TransReID 的真实特征和距离矩阵；
TransReID 归档固定使用 `viewid=1`、L2 特征、平方欧氏距离且不启用重排序。
先用 batch 8 验证，显存充足再改为 16。

上游把日志写到 `OUTPUT_DIR/test_log.txt`（注意不是 `test.log`），里面会有
`mAP:`、`Rank-1/5/10`。保留原日志；统一评测与报告使用同次归档的完整精度数组和指标，
不从四舍五入的日志恢复精度。

已有日志可以单独解析，但不能替代完整归档：

```bash
python scripts/log_to_metrics.py \
  --log outputs/<run>/test_log.txt \
  --output outputs/<run>/parsed_metrics.json \
  --num-query 3368 --num-gallery 15913
```

不要把日志里的数字手工填进报告；完整报告结果必须来自归档或统一评测结果。

## 4. CLIP-ReID

配置：`third_party/CLIP-ReID/configs/person/vit_clipreid.yml`（或 `vit_base.yml`）。
入口是 `test_clipreid.py`（CLIP-ReID 模型）或 `test.py`（普通 ViT baseline）。
需要覆盖 `DATASETS.NAMES ('market1501')`、`DATASETS.ROOT_DIR`、`TEST.WEIGHT`、
`MODEL.DEVICE_ID ('0')`、`TEST.IMS_PER_BATCH 16`、`DATALOADER.NUM_WORKERS 0`。

权重：CLIP-ReID README 的表格（Market1501 列，`ViT-CLIP-ReID` 行），
放到 `checkpoints/clipreid_market_vit_b16.pth`。

命令模板：

```bash
python test_clipreid.py \
  --config_file configs/person/vit_clipreid.yml \
  DATASETS.NAMES "('market1501')" \
  DATASETS.ROOT_DIR "/d/计算机视觉/课程项目/data/raw" \
  MODEL.DEVICE_ID "('0')" \
  TEST.IMS_PER_BATCH 16 \
  DATALOADER.NUM_WORKERS 0 \
  TEST.WEIGHT "/d/计算机视觉/课程项目/checkpoints/clipreid_market_vit_b16.pth" \
  OUTPUT_DIR "/d/计算机视觉/课程项目/outputs/<run>"
```

## 5. 4GB 显存建议

- 先 `TEST.IMS_PER_BATCH 8` 验证能跑通，再逐步加到 16/32；OOM 就减半。
- 推理用 `torch.no_grad()`，上游已经做了；不要开梯度。
- 训练 ViT-B 按上游 batch 64 不可行：用 Colab，或改用 ResNet-50 / 更小分辨率，
  并在报告中说明与官方设置的差异。
- 跑之前先看显存：`nvidia-smi --query-gpu=memory.used,memory.total --format=csv`。

## 6. 测试集没有训练集时（Move / VReID）

上游 `make_dataloader` 一定会读 `dataset.train`，`make_model` 用
`num_train_pids` 决定分类头大小，`load_param` 直接按 key `copy_`。课程 Move
即 VReID，只有测试轨迹，不能直接套用上游训练集 loader。项目入口使用
`load_vreid_splits` 读取 `query_IDX.mat` 指定的 query，其余测试轨迹作为 gallery；
分类头保持 Market1501 checkpoint 的 751 类，不制造训练划分。

TransReID 使用 Market1501 官方 Baseline(ViT) 权重，关闭跨数据集不适用的
SIE camera/view。默认每条轨迹均匀取 4 帧，逐帧提取特征后按轨迹求均值并 L2
归一化。入口优先使用 CUDA，也可在 Apple Silicon 上使用 MPS：

```bash
python scripts/check_dataset.py \
  --dataset vreid \
  --root data/raw/VReID \
  --manifest data/processed/manifests/vreid-t4.json \
  --frames 4 --verify-images

python scripts/run_transreid.py \
  --config configs/transreid/vreid.yml \
  --manifest data/processed/manifests/vreid-t4.json \
  --frames 4 \
  --batch-size 8 \
  --output-dir outputs/transreid-vreid-t4

python scripts/evaluate.py \
  --run-dir outputs/transreid-vreid-t4 \
  --protocol vreid --distance native \
  --output-dir outputs/transreid-vreid-t4/evaluation/vreid/native

python scripts/evaluate.py \
  --run-dir outputs/transreid-vreid-t4 \
  --protocol vreid --distance cosine \
  --output-dir outputs/transreid-vreid-t4/evaluation/vreid/cosine
```

运行归档保留轨迹编号、总帧数、实际采样帧数和逐帧相对路径，可直接交给 A 的统一
评测器复算。`--frames 1` 可作为单帧对照。

## 7. TransReID 的 CCVID 适配

配置为 `configs/transreid/ccvid.yml`，复用 CCVID 官方划分和公共视频采样器。
同样使用 Market1501 的 751 类权重，关闭 SIE camera/view，保留衣着标签以支持
General、CC、SC 三种协议。首帧、四帧、八帧的完整复现步骤和对拍说明见
[`TRANSREID_CCVID.md`](TRANSREID_CCVID.md)；统一套件为
`configs/suites/ccvid_transreid.yml`。

## 8. 输出契约

每次基线运行至少产出：

```text
outputs/<run-id>/
  config.yaml     本次实际使用的配置（或上游配置副本 + 覆盖项）
  test_log.txt    上游完整日志
  metrics.json    由解析/评测脚本生成，禁止手写
  env.txt         torch/CUDA/GPU 信息
  git.txt         本项目 commit + 上游 commit
```

统一评测还需同次归档的 `distmat.npy,query_features.npy,gallery_features.npy,query.csv,
gallery.csv,status.json`，由 B 承接 C 的现有格式导出；保留实际加载顺序、距离类型、
归一化及重排序状态。Market1501 的 viewid 分别为 TransReID=1、CLIP-ReID=0。
A 接口和 D 的读取路径见 [`A_EVALUATION.md`](A_EVALUATION.md)。B 的导出与 D 的汇总
属于待接入契约，A 不修改两者的职责模块。
