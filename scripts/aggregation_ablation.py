"""在固定采样帧和固定编码器下，比较不同的轨迹聚合方式。

输入为 extract_frame_features.py 导出的逐帧特征。所有方案共享同一批帧，
只改变“如何把 K 个帧特征合成一个轨迹向量”，因此差异只来自聚合函数。
逐查询 AP 的过滤规则与 src/reid/metrics.py 的 evaluate_rank 相同，并与之核对均值。

用法：
    .venv/bin/python scripts/aggregation_ablation.py --run outputs/clipreid-vreid-frames-t4 \
        --protocol vreid --reference outputs/clipreid-vreid-frames-all \
        --output reports/tables/aggregation_ablation_vreid.json
    .venv/bin/python scripts/aggregation_ablation.py --run outputs/clipreid-ccvid-frames-t4 \
        --protocol ccvid_cc --output reports/tables/aggregation_ablation_ccvid_cc.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reid.features import cosine_distance  # noqa: E402
from reid.metrics import evaluate_rank  # noqa: E402

SEED = 20261215
N_BOOT = 20_000
TAU = 0.1  # 事先固定，不在测试集上调参；敏感性另行报告
TAU_GRID = (0.02, 0.05, 0.1, 0.2, 0.5)


class Run:
    def __init__(self, path: Path):
        self.path = path
        self.feats = np.load(path / "frame_features.npy").astype(np.float64)
        self.rows = list(csv.DictReader((path / "frames.csv").open(encoding="utf-8")))
        self.meta = json.loads((path / "meta.json").read_text())
        self.track = np.array([int(r["track"]) for r in self.rows])
        n = self.track.max() + 1
        first = {}
        for r in self.rows:
            first.setdefault(int(r["track"]), r)
        self.pid = np.array([int(first[t]["pid"]) for t in range(n)])
        self.camid = np.array([int(first[t]["camid"]) for t in range(n)])
        self.clothes = np.array([first[t].get("clothes", "") or "" for t in range(n)])
        self.nq = self.meta["num_query"]
        self.data_root = ROOT / self.meta.get("data_root", "data/raw/VReID")


def sharpness(path: Path) -> float:
    """缩放到模型输入尺寸后的拉普拉斯方差，数值越大越清晰。"""
    img = np.asarray(
        Image.open(path).convert("L").resize((128, 256), Image.BILINEAR), dtype=np.float64
    )
    lap = img[:-2, 1:-1] + img[2:, 1:-1] + img[1:-1, :-2] + img[1:-1, 2:] - 4 * img[1:-1, 1:-1]
    return float(lap.var())


def area(path: Path) -> float:
    with Image.open(path) as im:
        return float(im.size[0] * im.size[1])


def aggregate(feats, track, weights=None, normalize_frames=False):
    x = feats / np.linalg.norm(feats, axis=1, keepdims=True) if normalize_frames else feats
    w = np.ones(len(feats)) if weights is None else weights
    n = track.max() + 1
    num = np.zeros((n, feats.shape[1]))
    np.add.at(num, track, w[:, None] * x)
    den = np.bincount(track, weights=w, minlength=n)
    return num / den[:, None]


def per_track_normalize(values, track):
    return values / np.bincount(track, weights=values)[track]


def centroid_weights(feats, track, tau):
    unit = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    c = aggregate(unit, track)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    s = (unit * c[track]).sum(1) / tau
    s -= np.array([s[track == t].max() for t in range(track.max() + 1)])[track]
    e = np.exp(s)
    return e / np.bincount(track, weights=e)[track]


def per_query(run: Run, track_feats, protocol):
    """返回每条有效查询的 AP 与首个正例名次，过滤规则同 evaluate_rank。"""
    nq = run.nq
    d = cosine_distance(track_feats[:nq], track_feats[nq:])
    qp, gp = run.pid[:nq], run.pid[nq:]
    qc, gc = run.camid[:nq], run.camid[nq:]
    qcl, gcl = run.clothes[:nq], run.clothes[nq:]
    ap, first = [], []
    for i in range(nq):
        order = np.argsort(d[i], kind="quicksort")
        same = gp[order] == qp[i]
        remove = same & (gc[order] == qc[i])
        if protocol in {"ccvid_cc", "ccvid_sc"}:
            sc = gcl[order] == qcl[i]
            remove |= same & (sc if protocol == "ccvid_cc" else ~sc)
        pos = np.flatnonzero(same[~remove])
        if not len(pos):
            ap.append(np.nan)
            first.append(-1)
            continue
        ap.append(float(np.mean(np.arange(1, len(pos) + 1) / (pos + 1))))
        first.append(int(pos[0]) + 1)
    ap, first = np.array(ap), np.array(first)
    ref = evaluate_rank(
        d, qp, gp, qc, gc, protocol,
        list(qcl) if protocol.startswith("ccvid_") and protocol != "ccvid_general" else None,
        list(gcl) if protocol.startswith("ccvid_") and protocol != "ccvid_general" else None,
    )
    valid = ~np.isnan(ap)
    if abs(ap[valid].mean() - ref.mAP) > 1e-9:
        raise AssertionError("逐查询 AP 与 evaluate_rank 不一致")
    return ap, first


def summarize(ap, first):
    v = ~np.isnan(ap)
    a, f = ap[v], first[v]
    return {
        "valid_queries": int(v.sum()),
        "mAP": 100 * float(a.mean()),
        "R1": 100 * float(np.mean(f <= 1)),
        "R5": 100 * float(np.mean(f <= 5)),
        "R10": 100 * float(np.mean(f <= 10)),
        "hits": int((f <= 1).sum()),
    }


def paired(base, other, rng=None):
    rng = np.random.default_rng(SEED)  # 每组比较使用同一随机种子，便于复算
    (ab, fb), (ao, fo) = base, other
    v = ~np.isnan(ab)
    ab, fb, ao, fo = ab[v], fb[v], ao[v], fo[v]
    idx = rng.integers(0, len(ab), size=(N_BOOT, len(ab)))
    out = {}
    for name, xa, xb in (("mAP", ab, ao), ("R1", (fb <= 1) * 1.0, (fo <= 1) * 1.0)):
        diff = xb - xa
        lo, hi = np.percentile(diff[idx].mean(1) * 100, [2.5, 97.5])
        out[name] = {"delta": 100 * float(diff.mean()), "ci95": [float(lo), float(hi)]}
    out["R1_gained"] = int(((fo <= 1) & (fb > 1)).sum())
    out["R1_lost"] = int(((fo > 1) & (fb <= 1)).sum())
    out["AP_up"] = int((ao > ab + 1e-12).sum())
    out["AP_down"] = int((ao < ab - 1e-12).sum())
    return out


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--protocol", required=True)
    p.add_argument("--reference", type=Path, nargs="*", default=[])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    run = Run(args.run.resolve())
    feats, track = run.feats, run.track
    paths = [run.data_root / r["frame_path"] for r in run.rows]
    sharp = np.array([sharpness(x) for x in paths])
    areas = np.array([area(x) for x in paths])
    norms = np.linalg.norm(feats, axis=1)

    methods = {
        "mean_then_l2": aggregate(feats, track),
        "l2_then_mean": aggregate(feats, track, normalize_frames=True),
        "sharpness_weighted": aggregate(
            feats, track, per_track_normalize(sharp, track), normalize_frames=True
        ),
        "resolution_weighted": aggregate(
            feats, track, per_track_normalize(areas, track), normalize_frames=True
        ),
        "consistency_weighted": aggregate(
            feats, track, centroid_weights(feats, track, TAU), normalize_frames=True
        ),
    }
    labels = {
        "mean_then_l2": "原始特征均值后归一化（现方案，隐式按模长加权）",
        "l2_then_mean": "逐帧归一化后等权平均",
        "sharpness_weighted": "逐帧归一化后按清晰度（拉普拉斯方差）加权",
        "resolution_weighted": "逐帧归一化后按原始裁剪框面积加权",
        "consistency_weighted": f"逐帧归一化后按与轨迹中心的相似度 softmax 加权（tau={TAU}，事先固定）",
    }
    per = {k: per_query(run, v, args.protocol) for k, v in methods.items()}
    rng = np.random.default_rng(SEED)
    track_cv = [
        norms[track == t].std() / norms[track == t].mean() for t in range(track.max() + 1)
    ]
    results = {
        "run": run.path.relative_to(ROOT).as_posix(),
        "protocol": args.protocol,
        "frames_per_sequence": run.meta["frames_per_sequence"],
        "num_frames_total": run.meta["num_frames_total"],
        "bootstrap": {"n": N_BOOT, "seed": SEED, "unit": "valid query, gallery fixed"},
        "labels": labels,
        "methods": {},
        "frame_stats": {
            "spearman_norm_vs_sharpness": spearman(norms, sharp),
            "spearman_norm_vs_area": spearman(norms, areas),
            "norm_cv_within_track_median": float(np.median(track_cv)),
            "norm_cv_within_track_max": float(np.max(track_cv)),
        },
    }
    for k, v in per.items():
        entry = summarize(*v)
        if k != "mean_then_l2":
            entry["vs_baseline"] = paired(per["mean_then_l2"], v, rng)
        results["methods"][k] = entry

    results["consistency_tau_sensitivity"] = {
        str(tau): summarize(
            *per_query(run, aggregate(feats, track, centroid_weights(feats, track, tau), True), args.protocol)
        )
        for tau in TAU_GRID
    }

    refs = {}
    for ref_path in args.reference:
        ref = Run(ref_path.resolve())
        refs[ref.path.relative_to(ROOT).as_posix()] = {
            "frames": ref.meta["frames_per_sequence"],
            "num_frames_total": ref.meta["num_frames_total"],
            "inference_seconds": ref.meta["inference_seconds"],
            "mean_then_l2": summarize(*per_query(ref, aggregate(ref.feats, ref.track), args.protocol)),
            "l2_then_mean": summarize(
                *per_query(ref, aggregate(ref.feats, ref.track, normalize_frames=True), args.protocol)
            ),
            "vs_t4_mean_then_l2": paired(
                per["mean_then_l2"],
                per_query(ref, aggregate(ref.feats, ref.track), args.protocol),
                np.random.default_rng(SEED),
            ),
        }
    results["references"] = refs

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
