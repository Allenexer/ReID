# 行人重识别课程项目报告

> 状态：骨架。正文数字一律来自 `scripts/build_tables.py` 生成的
> [`tables/summary.csv`](tables/summary.csv) 或其 Markdown 版本，
> 禁止从聊天记录、终端输出或队友消息中手抄。
> 每张表注明来源 run id；提交前用同一命令重新生成并核对。

## 摘要

（待结果齐全后填写：任务、方法、主要指标与结论。）

## 1. 任务与评价指标

### 1.1 问题定义

给定 query 行人图像，在 gallery 中按身份相似度排序，使同一身份的图像尽量靠前。
评测时剔除同身份同摄像头的 gallery 样本；不同身份样本始终作为负样本保留。

### 1.2 数据集与评测协议

| 数据集 | 用途 | 协议 | 说明 |
|---|---|---|---|
| Market1501 | 主实验与训练 | `market1501` | 官方 query/gallery 划分 |
| CCVID | 换衣场景加分实验 | `ccvid_general` / `ccvid_cc` / `ccvid_sc` | 视频序列，按帧聚合 |
| Move | 课程测试集 | 待课程发布 | 仅测试，遮挡场景 |

### 1.3 指标

主指标为 mAP，辅助指标为 CMC Rank-1 / Rank-5 / Rank-10。
指标由统一评测模块复算，保留 6 位小数；报告展示保留 1 位小数。

## 2. 方法

### 2.1 基线：TransReID

（待补充：模型结构、预训练权重、输入尺寸、推理配置。）

### 2.2 对比方法：CLIP-ReID

（待补充：与 TransReID 的差异、权重来源、适配方式。）

### 2.3 CCVID 多帧聚合

（待补充：采样帧数、特征聚合方式、与单帧基线的对照。）

### 2.4 线性分类器补充实验

（待补充：query 与候选样本的相似度、匹配概率与实验结论。）

## 3. 实验设置

### 3.1 环境

（待补充：Python、PyTorch、CUDA、GPU 型号；以 `outputs/<run>/env.txt` 为准。）

### 3.2 配置与复现

（待补充：各实验使用的配置路径、随机种子、batch size；以 `configs/` 与
`outputs/<run>/config.yaml` 为准。）

### 3.3 统一评测流程

1. 模型入口生成 `outputs/<run>/` 归档；
2. `scripts/evaluate.py` 复算并写入 `evaluation/<protocol>/<distance>/`；
3. `scripts/build_tables.py` 汇总为 `reports/tables/summary.{csv,md}`；
4. 报告只引用第 3 步的产物。

## 4. 结果

### 4.1 Market1501

（待插入由 `reports/tables/summary.md` 生成的表格；注明来源 run id。）

### 4.2 CCVID

（待插入 General / CC / SC 三个协议、1/4/8 帧的对照表。）

### 4.3 Move

（待课程数据与协议发布后补充。）

## 5. 分析

### 5.1 模型对比

（待补充：TransReID 与 CLIP-ReID 的差异及可能原因。）

### 5.2 帧数影响

（待补充：CCVID 1/4/8 帧的指标与耗时权衡。）

### 5.3 失败案例

（待补充：遮挡、换衣、跨摄像头失败样例及解释。）

## 6. 复现说明

（待补充：环境安装、数据放置、权重获取、一键复现命令。）

## 7. 分工

| 成员 | 职责 |
|---|---|
| A | 数据清单、统一评测与校验 |
| B | TransReID 基线 |
| C | CLIP-ReID 与 CCVID 加分实验 |
| D | 集成、统一入口、表格与报告 |

## 8. 局限与展望

（待补充：数据规模、显存限制、未覆盖场景与后续改进方向。）
