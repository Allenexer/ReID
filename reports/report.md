# 行人重识别课程项目报告

> 数据来源：本报告数字全部来自 [`tables/summary.csv`](tables/summary.csv)，
> 由 `scripts/build_tables.py` 从统一评测 `metrics.json` 生成；
> 图由 `scripts/build_figures.py` 从同一份表格生成。

## 摘要

本项目比较两种行人重识别基线：TransReID 与 CLIP-ReID。Market1501 上 CLIP-ReID
取得 mAP 89.7%、Rank-1 95.4%，TransReID 取得 mAP 87.2%、Rank-1 94.7%。
CCVID 换衣场景下，CLIP-ReID 多帧聚合将 General 协议 mAP 从 65.2%（1 帧）
提升到 76.8%（4 帧）；课程 VReID 测试集上，4 帧聚合将 mAP 从 39.5% 提升到 58.7%。
所有指标由统一评测代码复算，表格与图可由命令重建。

## 1. 任务与评价指标

给定 query 行人图像，在 gallery 中按身份相似度排序，使同一身份的图像尽量靠前。
评测时剔除同身份同摄像头的 gallery 样本；不同身份样本始终作为负样本保留。

主指标为 mAP，辅助指标为 CMC Rank-1 / Rank-5 / Rank-10。
指标保留 6 位小数，报告展示保留 1 位小数。

## 2. 方法

### 2.1 TransReID

ViT-B/16 主干，输入 256×128，使用官方 Market1501 预训练权重。
测试阶段特征 L2 归一化，使用平方欧氏距离，不启用重排序。

### 2.2 CLIP-ReID

ViT-B-16 主干，输入 256×128，使用官方 Market1501 预训练权重。
测试阶段特征 L2 归一化，使用余弦距离，不启用重排序。

### 2.3 CCVID / VReID 多帧聚合

视频序列按固定间隔采样 N 帧，分别提取特征后取平均，再重新做 L2 归一化。
CCVID 对比 1 / 4 / 8 帧；VReID 对比 1 / 4 帧。

### 2.4 线性分类器补充实验

已实现基于余弦相似度的线性匹配器骨架（`src/reid/linear_classifier.py`），
但尚未在真实训练特征上训练，因此本报告不包含该项结果。

## 3. 实验设置

### 3.1 数据集

| 数据集 | 用途 | 协议 | 说明 |
|---|---|---|---|
| Market1501 | 主实验 | `market1501` | query 3368 / gallery 15913 |
| CCVID | 换衣加分实验 | `ccvid_general` / `ccvid_cc` / `ccvid_sc` | 视频序列，按帧聚合 |
| VReID（课程 Move） | 课程验证集 | `vreid` | query / gallery 各 186 条轨迹 |

> VReID 为课程提供的验证集；若课程最终确认它对应旧文档中的 Move，
> 则本报告中的 VReID 结果即 Move 结果。最终命名以课程通知为准。

### 3.2 统一评测

所有结果由 `scripts/evaluate.py` 基于 A 的统一评测模块复算：

- 只接受 `status=success` 且 `evaluation_source=reid_unified` 的结果；
- native 使用归档原始距离矩阵；cosine 重新做 L2 后计算余弦距离；
- 同协议 native 与上游指标误差需小于 0.001；
- 报告按 model / dataset / protocol / distance / 帧数分组，不重复计数。

### 3.3 环境

| 实验 | 环境 |
|---|---|
| TransReID（B） | Colab T4，配置见 `configs/transreid/market1501.yml` |
| CLIP-ReID（C） | WSL2，Python 3.12.13，NumPy 2.5.2 |
| 统一评测与报告（D） | Windows 11，Python 3.12.10，NumPy 2.1.3 |

## 4. 结果

### 4.1 Market1501

| 模型 | mAP | Rank-1 | Rank-5 | Rank-10 |
|---|---:|---:|---:|---:|
| TransReID | 87.2% | 94.7% | 98.2% | 99.2% |
| CLIP-ReID | 89.7% | 95.4% | 98.3% | 99.0% |

![Market1501 mAP](figures/market1501-mAP.png)

### 4.2 CCVID

CLIP-ReID 在三个协议下的结果：

| 协议 | 帧数 | mAP | Rank-1 | Rank-5 | Rank-10 |
|---|---:|---:|---:|---:|---:|
| ccvid_general | 1 | 65.2% | 69.1% | 76.9% | 81.8% |
| ccvid_general | 4 | 76.8% | 78.2% | 82.7% | 86.3% |
| ccvid_general | 8 | 76.6% | 78.2% | 82.4% | 85.7% |
| ccvid_cc | 1 | 62.9% | 67.4% | 76.3% | 81.2% |
| ccvid_cc | 4 | 75.5% | 77.0% | 82.0% | 86.0% |
| ccvid_cc | 8 | 75.4% | 77.1% | 81.7% | 85.4% |
| ccvid_sc | 1 | 99.1% | 100.0% | 100.0% | 100.0% |
| ccvid_sc | 4 | 99.8% | 100.0% | 100.0% | 100.0% |
| ccvid_sc | 8 | 99.9% | 100.0% | 100.0% | 100.0% |

![CCVID General mAP vs frames](figures/ccvid-ccvid_general-frames-mAP.png)

### 4.3 VReID（课程 Move）

| 模型 | 帧数 | mAP | Rank-1 | Rank-5 | Rank-10 |
|---|---:|---:|---:|---:|---:|
| CLIP-ReID | 1 | 39.5% | 30.1% | 49.5% | 59.1% |
| CLIP-ReID | 4 | 58.7% | 46.8% | 72.0% | 81.7% |

![VReID mAP vs frames](figures/vreid-frames-mAP.png)

## 5. 分析

### 5.1 Market1501 模型对比

CLIP-ReID 的 mAP 比 TransReID 高 2.5 个百分点，Rank-1 高 0.7 个百分点。
两者使用相同的输入尺寸和 Market1501 预训练权重，差异主要来自特征与距离口径：
CLIP-ReID 使用 L2 特征 + 余弦距离，TransReID 使用平方欧氏距离。

### 5.2 CCVID 帧数影响

1 帧到 4 帧提升明显：

- General：mAP 65.2% → 76.8%（+11.6 个百分点）
- CC：mAP 62.9% → 75.5%（+12.6 个百分点）

4 帧到 8 帧基本持平，General 和 CC 的 mAP 还略有下降。
从耗时看，1/4/8 帧分别约 23s / 58s / 108s，4 帧是效果与成本的较优折中。
SC 协议本身较容易，各帧数都在 99% 以上。

### 5.3 VReID 帧数影响

从 1 帧到 4 帧：

- mAP 39.5% → 58.7%（+19.2 个百分点）
- Rank-1 30.1% → 46.8%（+16.7 个百分点）

说明在课程测试集上，多帧信息对遮挡和视角变化有明显帮助。

## 6. 复现

```bash
# 从原始 run 生成统一评测
python scripts/evaluate.py --run-dir outputs/<run> --protocol <protocol> \
  --distance native --output-dir outputs/<run>/evaluation/<protocol>/native

# 汇总为表格
python scripts/build_tables.py

# 生成图表
python scripts/build_figures.py
```

完整结果表见 [`tables/summary.md`](tables/summary.md)，
原始指标与来源 run 见 [`tables/summary.csv`](tables/summary.csv)。

## 7. 分工

| 成员 | 职责 |
|---|---|
| A | 数据清单、统一评测、数据与测试交付 |
| B | TransReID 基线、Market1501 运行 |
| C | CLIP-ReID、CCVID 与 VReID 多帧实验 |
| D | 统一入口、表格与图表、报告汇总 |

## 8. 局限

1. B 的 Market1501 统一评测由 D 基于 B 已归档的完整 run 在本地复算。
   由于 B 的 Colab manifest 未提供，评测记录的来源校验状态为 `not_requested`；
   复算结果与 B 原始 `metrics.json` 一致（mAP 0.871810，Rank-1 0.946853）。
2. TransReID 尚未在 CCVID 和 VReID 上运行，这两个数据集目前只有 CLIP-ReID 结果。
3. VReID 与旧文档中的 Move 是否为同一数据集，需以课程最终通知为准。
4. 线性分类器实验只有模块骨架，未在真实训练特征上运行，不计入结果。
