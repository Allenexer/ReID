# 测试

所有测试现在位于仓库内的 `tests/`，包括 A 原先独立存放在 `../test/` 的七个测试模块。
`conftest.py` 从自身位置定位仓库；不需要取得旧工作区目录或历史 `/tmp` 文件。
以下命令在 `ReID/` 执行，使用 Python 3.10–3.12。

## 依赖与普通测试

```bash
python -m pip install -r requirements.txt Pillow yacs==0.1.8
python -m pytest tests -m 'not local_data and not upstream' -ra
python -m ruff check src/reid/manifest.py scripts/check_dataset.py tests
```

普通测试使用小矩阵和临时数据，不需要模型权重、GPU 或真实数据。
`local_data` 与 `upstream` 单独选择，未提供外部路径的跳过项不是验收通过。

## 本机数据检查

```bash
python -m pytest tests/test_data_local.py -m local_data \
  --data-root data/raw/ccvid --market-root data/raw --vreid-root data/raw/VReID -ra
```

VReID 本机数据测试针对本次课程结构包：186 query、186 gallery、12600 测试帧。
短轨迹的 T=4/8 实际采样数分别为 1481/2837，不重复补帧。
全量图片解码由 `scripts/check_dataset.py --verify-images` 执行；索引已存在时需使用新输出名。

## 固定上游与完整验收

上游评测器和 Market1501 读取器按源码 SHA256 检查版本；比较的是同一矩阵与标签。
CLIP-ReID/TransReID 的评测器导入需要 CPU 或 CUDA PyTorch，安装方式见 `docs/SETUP.md`。
准备源码：

```bash
bash scripts/setup_third_party.sh
git clone https://github.com/guxinqian/Simple-CCReID.git third_party/Simple-CCReID
git -C third_party/Simple-CCReID checkout --detach f773d013508a7697f09ff0ca5f1622dfc46aa531
```

CCVID 固定上游使用 `np.in1d`；主环境为 NumPy 2 时，给上游子进程单独提供 NumPy 1.26：

```bash
python -m pip install --target outputs/upstream-deps numpy==1.26.4
python -m pytest tests \
  --data-root data/raw/ccvid --market-root data/raw --vreid-root data/raw/VReID \
  --upstream-root third_party --upstream-pythonpath outputs/upstream-deps \
  --junitxml=reports/a_tests.xml -o junit_family=legacy -ra
```

未提供 `--run-dir` 时两项真实模型全矩阵对拍明确跳过。收到同一成功运行的完整归档后：

```bash
python -m pytest tests/test_upstream_parity.py -m upstream -k real_run \
  --run-dir outputs/<run> --upstream-root third_party \
  --upstream-pythonpath outputs/upstream-deps -ra
```

测试、手算或随机矩阵的指标均不是模型性能结果，不能送入报告汇总表。
