"""在独立进程导入未经修改的固定上游，比较全部 CMC 和完整精度 AP。"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.reid.artifacts import load_run
from src.reid.features import cosine_distance
from src.reid.metrics import evaluate_rank
from src.reid.storage import sha256

pytestmark = pytest.mark.upstream

PINS = {
    "CLIP-ReID": (
        "eb1898b72c882875f478bebfc6d41644eece0a5d",
        "utils/metrics.py",
        "60c67732b652a7b748d67d7e7ed772eec471f6fc654111a9f2a2f16d54289bc9",
    ),
    "TransReID": (
        "dec55046fcdfadee14e2c28e2df89305d8f7557a",
        "utils/metrics.py",
        "60c67732b652a7b748d67d7e7ed772eec471f6fc654111a9f2a2f16d54289bc9",
    ),
    "Simple-CCReID": (
        "f773d013508a7697f09ff0ca5f1622dfc46aa531",
        "tools/eval_metrics.py",
        "e53b17f66ee62d775993fea18856cd0c7433ae496cc87b339c75a2f3a7879f2c",
    ),
}

CHILD = """
import importlib.util, json, sys
from pathlib import Path
import numpy as np
repo, source, inputs, output, protocol = sys.argv[1:]
sys.path.insert(0, repo)
spec = importlib.util.spec_from_file_location('pinned_metrics', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
data = np.load(inputs, allow_pickle=False)
args = [data[key] for key in ('distmat', 'q_pids', 'g_pids', 'q_camids', 'g_camids')]
if protocol in ('ccvid_cc', 'ccvid_sc'):
    # 官方函数使用衣服 ID；联合编码保证不同身份同名衣服仍是负样本。
    pairs = list(zip(data['q_pids'].tolist(), data['q_clothes'].tolist()))
    pairs += list(zip(data['g_pids'].tolist(), data['g_clothes'].tolist()))
    mapping = {pair: i for i, pair in enumerate(sorted(set(pairs)))}
    clothes = np.array([mapping[pair] for pair in pairs])
    split = len(data['q_pids'])
    cmc, mean_ap = module.evaluate_with_clothes(*args, clothes[:split], clothes[split:],
                                               mode='CC' if protocol == 'ccvid_cc' else 'SC')
elif source.endswith('eval_metrics.py'):
    cmc, mean_ap = module.evaluate(*args)
else:
    cmc, mean_ap = module.eval_func(*args)
Path(output).write_text(json.dumps({'cmc': cmc.tolist(), 'mAP': float(mean_ap),
                                  'numpy': np.__version__, 'python': sys.version}))
"""


def parity(upstream_root, tmp_path, request, producer, protocol, data):
    commit, source, digest = PINS[producer]
    repository = upstream_root / producer
    source_path = repository / source
    if not source_path.is_file():
        pytest.skip("固定上游源码缺失：{} @ {}".format(source_path, commit))
    assert sha256(source_path) == digest, "上游评测源码与固定 commit 不一致"
    inputs, output = tmp_path / "inputs.npz", tmp_path / "result.json"
    np.savez(inputs, **data)
    env = os.environ.copy()
    extra = request.config.getoption("--upstream-pythonpath")
    if extra is not None:
        env["PYTHONPATH"] = str(extra.resolve()) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            CHILD,
            str(repository),
            str(source_path),
            str(inputs),
            str(output),
            protocol,
        ],
        env=env,
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, "固定上游执行失败（依赖需单独就绪）：\n" + result.stderr
    original = json.loads(output.read_text(encoding="utf-8"))
    unified = evaluate_rank(**data, protocol=protocol)
    expected_cmc = np.asarray(original["cmc"])[: len(unified.cmc)]
    np.testing.assert_allclose(unified.cmc, expected_cmc, rtol=0, atol=1e-6)
    assert abs(unified.mAP - original["mAP"]) <= 1e-6
    return {
        "producer": producer,
        "commit": commit,
        "source_sha256": digest,
        "protocol": protocol,
        "shape": list(data["distmat"].shape),
        "unified_mAP": unified.mAP,
        "upstream_mAP": original["mAP"],
        "mAP_absolute_difference": abs(unified.mAP - original["mAP"]),
        "cmc_max_absolute_difference": float(np.max(np.abs(unified.cmc - expected_cmc))),
        "upstream_numpy": original["numpy"],
        "upstream_python": original["python"],
        "unified_numpy": np.__version__,
    }


def record_evidence(request, producer, protocol, evidence):
    # pytest 的 JUnit 记录可交付给 D；避免将临时手算矩阵写成真实模型实验。
    request.node.user_properties.append((producer + "/" + protocol, json.dumps(evidence)))


@pytest.mark.parametrize("producer", ["CLIP-ReID", "TransReID"])
def test_pinned_market_hand_example(upstream_root, tmp_path, request, producer):
    data = {
        "distmat": np.tile(np.arange(60), (3, 1)),
        "q_pids": np.array([1, 2, 99]),
        "g_pids": np.array([2, 1] + [0] * 58),
        "q_camids": np.zeros(3, dtype=int),
        "g_camids": np.ones(60, dtype=int),
    }
    result = parity(upstream_root, tmp_path, request, producer, "market1501", data)
    assert result["unified_mAP"] == 0.75
    record_evidence(request, producer, "market1501", result)


@pytest.mark.parametrize("protocol", ["ccvid_general", "ccvid_cc", "ccvid_sc"])
def test_pinned_clothes_hand_example(upstream_root, tmp_path, request, protocol):
    data = {
        "distmat": np.arange(60)[None, :],
        "q_pids": np.array([1]),
        "g_pids": np.array([1, 1, 2, 1] + [0] * 56),
        "q_camids": np.array([0]),
        "g_camids": np.array([0, 1, 1, 2] + [1] * 56),
        "q_clothes": np.array(["a"]),
        "g_clothes": np.array(["b", "a", "a", "b"] + ["a"] * 56),
    }
    result = parity(upstream_root, tmp_path, request, "Simple-CCReID", protocol, data)
    record_evidence(request, "Simple-CCReID", protocol, result)


@pytest.mark.parametrize("producer", ["CLIP-ReID", "TransReID"])
def test_pinned_non_degenerate_matrix(upstream_root, tmp_path, request, producer):
    random = np.random.RandomState(37)
    data = {
        "distmat": random.uniform(size=(12, 180)),
        "q_pids": np.arange(12),
        "g_pids": np.repeat(np.arange(12), 15),
        "q_camids": np.arange(12) % 3,
        "g_camids": np.tile(np.arange(15) % 3, 12),
    }
    result = parity(upstream_root, tmp_path, request, producer, "market1501", data)
    record_evidence(request, producer, "market1501/random", result)


@pytest.mark.parametrize("distance", ["native", "cosine"])
def test_real_run_full_matrix(upstream_root, run_dir, tmp_path, request, distance):
    run = load_run(run_dir)
    query, gallery = run.manifest.splits["query"], run.manifest.splits["gallery"]
    matrix = (
        run.distmat
        if distance == "native"
        else cosine_distance(run.query_features, run.gallery_features)
    )
    data = {
        "distmat": matrix,
        "q_pids": np.array([row.pid for row in query]),
        "g_pids": np.array([row.pid for row in gallery]),
        "q_camids": np.array([row.camid for row in query]),
        "g_camids": np.array([row.camid for row in gallery]),
    }
    protocol = "ccvid_general" if run.metrics["dataset"] == "ccvid" else run.metrics["dataset"]
    for producer in ("CLIP-ReID", "TransReID"):
        result = parity(upstream_root, tmp_path, request, producer, protocol, data)
        record_evidence(request, producer, protocol + "/" + distance, result)
    if run.metrics["dataset"] == "ccvid":
        data.update(
            q_clothes=np.array([row.clothes_label for row in query]),
            g_clothes=np.array([row.clothes_label for row in gallery]),
        )
        for protocol in ("ccvid_cc", "ccvid_sc"):
            result = parity(upstream_root, tmp_path, request, "Simple-CCReID", protocol, data)
            record_evidence(request, "Simple-CCReID", protocol + "/" + distance, result)


@pytest.mark.local_data
@pytest.mark.parametrize(
    "producer,expected_view,source_digest",
    [
        ("CLIP-ReID", 0, "e9859bf35cb0b706d391adc0b35999a8968a70c30d5ad57220eef8d8c0ee423b"),
        ("TransReID", 1, "961c00a1fc9ee08a2ddc1844e21cf9efa5db1c60f5a5b7ad041332336812ab3d"),
    ],
)
def test_real_market_loader_order(
    upstream_root, tmp_path, request, producer, expected_view, source_digest
):
    from src.reid.manifest import build_manifest

    root = request.config.getoption("--market-root")
    if root is None:
        pytest.skip("真实 Market1501 加载顺序未验收：请提供 --market-root")
    source = upstream_root / producer / "datasets/market1501.py"
    if not source.is_file():
        pytest.skip("固定上游数据读取器缺失：{}".format(source))
    assert sha256(source) == source_digest
    manifest = build_manifest("market1501", root)
    directory = root.resolve() / "Market-1501-v15.09.15"
    output = tmp_path / "loader-order.json"
    code = """
import importlib.util, json, sys, types
from pathlib import Path
source, directory, output = map(Path, sys.argv[1:])
package = types.ModuleType('pinned_datasets')
package.__path__ = [str(source.parent)]
sys.modules['pinned_datasets'] = package
spec = importlib.util.spec_from_file_location('pinned_datasets.market1501', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
reader = module.Market1501.__new__(module.Market1501)
reader.pid_begin = 0
result = {split: reader._process_dir(str(directory / folder), relabel=False)
          for split, folder in [('train', 'bounding_box_train'), ('query', 'query'),
                                ('gallery', 'bounding_box_test')]}
output.write_text(json.dumps(result))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(source), str(directory), str(output)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    records = json.loads(output.read_text(encoding="utf-8"))
    for split, rows in manifest.splits.items():
        assert len(rows) == len(records[split])
        for actual, expected in zip(rows, records[split]):
            path, pid, camid, viewid = expected
            assert ((manifest.data_root / actual.path).resolve(), actual.pid, actual.camid) == (
                Path(path).resolve(),
                pid,
                camid,
            )
            assert viewid == expected_view
    record_evidence(
        request,
        producer,
        "real_market_loader",
        {
            "commit": PINS[producer][0],
            "source_sha256": source_digest,
            "checked_rows": {split: len(rows) for split, rows in manifest.splits.items()},
            "viewid": expected_view,
            "train_relabel": False,
        },
    )
