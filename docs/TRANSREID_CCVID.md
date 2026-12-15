# TransReID：CCVID 首帧、四帧与八帧复现

## 实验结果

2026-12-15，统一 cosine 评测结果如下；指标单位为百分比。

| 协议 | 有效 query | 首帧 mAP | 四帧 mAP | 八帧 mAP | 首帧 Rank-1 | 四帧 Rank-1 | 八帧 Rank-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| General | 834 | 61.1 | 69.7 | 70.7 | 65.2 | 71.1 | 73.0 |
| CC（换衣） | 834 | 58.3 | 67.8 | 68.7 | 63.2 | 69.8 | 71.5 |
| SC（同衣） | 270 | 96.2 | 98.4 | 98.5 | 99.3 | 99.3 | 99.3 |

四帧聚合使换衣 mAP 提高 **9.6 个百分点**，Rank-1 提高 **6.6 个百分点**。
相同协议下，CLIP-ReID 的四帧 mAP 为 75.5%，高于 TransReID 的 67.8%。
从四帧增加到八帧，TransReID 的换衣 mAP 再提高 **0.9 个百分点**，
Rank-1 再提高 **1.7 个百分点**；同组耗时从 **144.0 秒增至 275.6 秒**。
八帧仍有收益，但增幅小于首帧到四帧。CLIP-ReID 的换衣 mAP
从四帧的 75.5% 变为八帧的 75.4%，基本持平。

完整精度、各距离结果与上游对拍数值见
[`transreid_ccvid_results.json`](../reports/transreid_ccvid_results.json)，
原始指标和矩阵保存在下述三个运行目录。

## 配置与方法

使用官方 Market1501 Baseline(ViT) 权重，SHA256 为
`beb3b1141f7fe89f1985c956c8d7ce77b92b0fd3b654c01e196ad2594a70a60b`。
模型不在 CCVID 上训练；分类头保持 751 类，SIE camera/view 关闭。
输入为 256×128，batch size 为 8，seed 为 1234。

复用 `src/reid/adapters/ccvid.py` 的官方划分读取和
`src/reid/adapters/video.py` 的采样、聚合实现。T1 取首帧，T4/T8 均匀取四帧/八帧并包含首尾。
先对原始帧特征求均值，再做 L2 归一化；每条轨迹只占一个检索位置。
三个设置共用 834 条 query、1074 条 gallery，实际推理帧数为 1908、7632 和 15264。

三种协议分别保存 native（平方欧氏距离）和 cosine：

- General：剔除同身份同摄像头样本。
- CC：进一步剔除同身份同衣样本，评估换衣检索。
- SC：进一步剔除同身份异衣样本，评估同衣检索。

General、CC 各有 834 个有效 query；SC 有 270 个有效 query，
其余 564 个没有符合条件的正样本。SC 与 CC 的有效查询集合不同。

## 从数据到运行

数据来自 [Simple-CCReID 提供的 CCVID 下载包](https://drive.google.com/file/d/1vkZxm5v-aBXa_JEi23MMeW4DgisGtS4W/view)。
解压后，将包含 `query.txt`、`gallery.txt`、`train.txt` 和三个 session 目录的根目录
放在 `data/raw/CCVID/`。本次 ZIP 指纹、CRC 与全量解码证据见
[`reports/transreid_ccvid_data.json`](../reports/transreid_ccvid_data.json)
及三个 manifest 的 validation JSON。

在项目根目录、已安装基线依赖的环境中运行：

```bash
python scripts/check_dataset.py --dataset ccvid --root data/raw/CCVID \
  --manifest data/processed/manifests/ccvid-t1/manifest.json \
  --frames 1 --verify-images
python scripts/check_dataset.py --dataset ccvid --root data/raw/CCVID \
  --manifest data/processed/manifests/ccvid-t4/manifest.json --frames 4
python scripts/check_dataset.py --dataset ccvid --root data/raw/CCVID \
  --manifest data/processed/manifests/ccvid-t8/manifest.json --frames 8
python scripts/run_suite.py --suite configs/suites/ccvid_transreid.yml
```

已有 manifest、运行和评测目录拒绝覆盖；再次实验请复制 suite 并改用新的
manifest 路径和 run_id。套件的汇总步骤保留其他成员在已有 CSV 中发布的结果，
避免只拿到部分原始归档的机器把其他模型的汇总行删掉。

已有首帧与四帧归档时，可以只补八帧：

```bash
python scripts/check_dataset.py --dataset ccvid --root data/raw/CCVID \
  --manifest data/processed/manifests/ccvid-t8/manifest.json --frames 8
python scripts/run_transreid.py --config configs/transreid/ccvid.yml \
  --output-dir outputs/transreid-ccvid-t8 --frames 8 \
  --manifest data/processed/manifests/ccvid-t8/manifest.json \
  --batch-size 8 --seed 1234
for protocol in ccvid_general ccvid_cc ccvid_sc; do
  for distance in native cosine; do
    python scripts/evaluate.py --run-dir outputs/transreid-ccvid-t8 \
      --protocol "$protocol" --distance "$distance" \
      --output-dir "outputs/transreid-ccvid-t8/evaluation/$protocol/$distance"
  done
done
python scripts/build_tables.py --merge-existing
python scripts/build_figures.py
```

## 归档与核验

`outputs/transreid-ccvid-t1/`、`outputs/transreid-ccvid-t4/` 与
`outputs/transreid-ccvid-t8/` 各自包含：

- 实际配置、环境、版本、日志和成功状态。
- query/gallery 特征、原始距离矩阵，以及含衣着标签和逐帧路径的 CSV。
- `evaluation/ccvid_{general,cc,sc}/{native,cosine}/` 的统一指标、状态、核验记录。
- 固定上游独立进程对拍的 `upstream_parity.xml`。

统一评测会逐行核对原始 manifest，验证归一化特征和距离矩阵一致。
原始 TransReID 指标采用 General，因此 CC/SC 的
`same_matrix_comparison=not_comparable` 指原始协议不同；
CC/SC 的同协议对拍由 `upstream_parity.xml` 单独记录，使用未修改的
Simple-CCReID `f773d013508a7697f09ff0ca5f1622dfc46aa531` 评测源码。

上游旧源码依赖 `np.float`，使用独立的 NumPy 1.23.5 目录供上游子进程加载，
项目环境保持 NumPy 2.0.2。对拍命令：

```bash
python -m pip install --target /tmp/reid-upstream-numpy numpy==1.23.5
python -m pytest tests/test_upstream_parity.py -k test_real_run_full_matrix \
  --run-dir outputs/transreid-ccvid-t1 \
  --upstream-pythonpath /tmp/reid-upstream-numpy \
  --junitxml=outputs/transreid-ccvid-t1/upstream_parity.xml
# 将 t1 改为 t4 或 t8，核验四帧或八帧归档。
```

上游评测源码的固定 SHA256：
`e53b17f66ee62d775993fea18856cd0c7433ae496cc87b339c75a2f3a7879f2c`。
其下载与初始化方式见 [`A_EVALUATION.md`](A_EVALUATION.md) 和
[`tests/README.md`](../tests/README.md)。

本次在 Apple MPS 上执行。运行 JSON 中的耗时覆盖帧推理、聚合和指标计算，
不包含模型加载；CLIP-ReID 既有计时范围和设备不同，报告不作跨模型速度比较。
TransReID 首帧、四帧、八帧的耗时分别为 29.8、144.0、275.6 秒。

最终回归为 **182 passed、3 skipped**，Ruff 检查通过。三个跳过项均为本次未指定
`--market-root` 的 Market1501 原始数据检查；CCVID/VReID 真实数据检查及
CCVID 全矩阵对拍均已执行。完整测试记录见
[`transreid_ccvid_tests.xml`](../reports/transreid_ccvid_tests.xml)。
