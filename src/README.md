# 源码

`src/reid/` 是各成员实现的 Python 包：

- `manifest.py` — 数据集 manifest 生成与校验（A）
- `metrics.py` — mAP/CMC 评测（A）
- `features.py` — 特征校验与距离计算（A）
- `artifacts.py` — 运行归档校验与统一评测（A）
- `storage.py` — JSON、指纹与目录发布辅助（A）
- `adapters/` — Market1501 / Move / CCVID 数据适配（A/C）
- `clipreid.py` — CLIP-ReID 推理与归档（C）
- `transreid.py` — TransReID 推理与归档（B）
- `logparse.py` — 上游日志解析（B）
- `summary.py` — 统一评测汇总与报告表格（D）
- `suite.py` — suite 配置解析与命令编排（D）
- `figures.py` — 报告静态图表（D）
- `linear_classifier.py` — 基于余弦相似度的线性匹配器骨架（D）

接口、数据结构、命令行参数与实现均由对应负责人设计；跨成员使用时由双方协商
并同步。

规则：

- 入口脚本只做编排；核心逻辑写成可测试函数。
- 指标、数据解析、日志解析由实现者补充单测。
- 不直接改 `third_party/`；上游兼容改动放 `patches/`。
