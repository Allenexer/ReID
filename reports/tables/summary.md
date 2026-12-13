# 实验汇总

> 由 `scripts/build_tables.py` 自动生成，请勿手改。
> 只收录 `evaluation_source=reid_unified` 且 `status=success` 的结果；
> native 与 cosine 是同一 run 的两种距离口径，不重复计数。

| 模型 | 数据集 | 协议 | 距离 | 帧数 | mAP | Rank-1 | Rank-5 | Rank-10 | 来源 run |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| clipreid | ccvid | ccvid_cc | cosine | 1 | 62.9% | 67.4% | 76.3% | 81.2% | `20261101-1625-clipreid-ccvid-multiframe-25588451` |
| clipreid | ccvid | ccvid_cc | cosine | 4 | 75.5% | 77.0% | 82.0% | 86.0% | `20261101-1628-clipreid-ccvid-multiframe-29605161` |
| clipreid | ccvid | ccvid_cc | cosine | 8 | 75.4% | 77.1% | 81.7% | 85.4% | `20261101-1629-clipreid-ccvid-multiframe-41578689` |
| clipreid | ccvid | ccvid_general | cosine | 1 | 65.2% | 69.1% | 76.9% | 81.8% | `20261101-1625-clipreid-ccvid-multiframe-25588451` |
| clipreid | ccvid | ccvid_general | cosine | 4 | 76.8% | 78.2% | 82.7% | 86.3% | `20261101-1628-clipreid-ccvid-multiframe-29605161` |
| clipreid | ccvid | ccvid_general | cosine | 8 | 76.6% | 78.2% | 82.4% | 85.7% | `20261101-1629-clipreid-ccvid-multiframe-41578689` |
| clipreid | ccvid | ccvid_sc | cosine | 1 | 99.1% | 100.0% | 100.0% | 100.0% | `20261101-1625-clipreid-ccvid-multiframe-25588451` |
| clipreid | ccvid | ccvid_sc | cosine | 4 | 99.8% | 100.0% | 100.0% | 100.0% | `20261101-1628-clipreid-ccvid-multiframe-29605161` |
| clipreid | ccvid | ccvid_sc | cosine | 8 | 99.9% | 100.0% | 100.0% | 100.0% | `20261101-1629-clipreid-ccvid-multiframe-41578689` |
| clipreid | market1501 | market1501 | cosine | — | 89.7% | 95.4% | 98.3% | 99.0% | `20261101-1552-clipreid-market1501-35959313` |
| transreid | market1501 | market1501 | native | — | 87.2% | 94.7% | 98.2% | 99.2% | `transreid-market` |
| transreid | market1501 | market1501 | cosine | — | 87.2% | 94.7% | 98.2% | 99.2% | `transreid-market` |
| clipreid | vreid | vreid | cosine | 1 | 39.5% | 30.1% | 49.5% | 59.1% | `clipreid-vreid-t1` |
| clipreid | vreid | vreid | cosine | 4 | 58.7% | 46.8% | 72.0% | 81.7% | `clipreid-vreid-t4` |
