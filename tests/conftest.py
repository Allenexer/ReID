"""从测试文件定位项目，外部数据与上游验收均显式选择。"""

import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def pytest_addoption(parser):
    parser.addoption("--data-root", type=Path, help="CCVID 原始数据目录")
    parser.addoption("--market-root", type=Path, help="Market1501 数据父目录")
    parser.addoption("--vreid-root", type=Path, help="VReID 数据根目录")
    parser.addoption("--run-dir", type=Path, help="真实的成功基线归档目录")
    parser.addoption("--upstream-root", type=Path, help="固定上游根目录，默认 ReID/third_party")
    parser.addoption("--upstream-pythonpath", type=Path, help="仅向上游子进程添加依赖目录")


def pytest_configure(config):
    config.addinivalue_line("markers", "local_data: 需要显式提供本机数据路径的验收")
    config.addinivalue_line("markers", "upstream: 固定上游源码或真实 run 的独立进程对拍")


@pytest.fixture
def project_root():
    return PROJECT


@pytest.fixture
def data_root(request):
    value = request.config.getoption("--data-root")
    if value is None:
        pytest.skip("本机数据验收未执行：请显式提供 --data-root")
    if not value.is_dir():
        pytest.fail("指定的数据目录不存在：{}".format(value))
    return value.resolve()


@pytest.fixture
def run_dir(request):
    value = request.config.getoption("--run-dir")
    if value is None:
        pytest.skip("真实 run 对拍未执行：请显式提供 --run-dir")
    if not value.is_dir():
        pytest.fail("指定的运行目录不存在：{}".format(value))
    return value.resolve()


@pytest.fixture
def upstream_root(request):
    value = request.config.getoption("--upstream-root")
    return (value if value is not None else PROJECT / "third_party").resolve()


@pytest.fixture
def successful_run(tmp_path):
    """使用 C 的真实 export_results 接口创建自洽的极小归档。"""
    import json

    import numpy as np

    from src.reid.clipreid import create_run_dir, export_results

    data = tmp_path / "offline-data"
    output = create_run_dir(tmp_path / "run")
    export_results(
        output,
        data_root=data,
        num_query=1,
        records=[
            (str(data / "query/0001_c1s1_000001_00.jpg"), 1, 0, 0),
            (str(data / "gallery/0000_c2s1_000001_00.jpg"), 0, 1, 0),
            (str(data / "gallery/0001_c2s1_000001_00.jpg"), 1, 1, 0),
        ],
        query_features=np.array([[1, 0]], dtype=np.float32),
        gallery_features=np.array([[0, 1], [1, 0]], dtype=np.float32),
        distmat=np.array([[2, 0]], dtype=np.float32),
        cmc=np.ones(2),
        mean_ap=1.0,
    )
    (output / "status.json").write_text(json.dumps({"status": "success"}))
    (output / "config.yaml").write_text(
        (
            "DATASETS:\n  NAMES: market1501\n  ROOT_DIR: {}\n"
            "TEST:\n  FEAT_NORM: 'yes'\n  RE_RANKING: false\n"
        ).format(data)
    )
    (output / "env.txt").write_text("synthetic contract fixture; no model inference\n")
    (output / "git.txt").write_text("synthetic fixture; upstream commit not measured\n")
    return output
