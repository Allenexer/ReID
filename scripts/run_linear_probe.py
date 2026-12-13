#!/usr/bin/env python
"""用已有 run 的特征做线性匹配器最小实验。"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reid.linear_classifier import fit_logistic, match_probabilities  # noqa: E402


def read_labels(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return (
        rows,
        np.array([int(row["pid"]) for row in rows]),
        np.array([int(row["camid"]) for row in rows]),
    )


def collect_pairs(
    rng: np.random.Generator,
    selected_pids: set,
    q_features: np.ndarray,
    g_features: np.ndarray,
    q_pids: np.ndarray,
    q_cams: np.ndarray,
    g_pids: np.ndarray,
    g_cams: np.ndarray,
    limit: int,
):
    similarities = []
    labels = []
    for index, pid in enumerate(q_pids):
        if int(pid) not in selected_pids:
            continue
        row = q_features[index] @ g_features.T
        positive = np.flatnonzero((g_pids == pid) & (g_cams != q_cams[index]))
        negative = np.flatnonzero(g_pids != pid)
        if not len(positive) or not len(negative):
            continue
        pos = rng.choice(positive, size=min(limit, len(positive)), replace=False)
        neg = rng.choice(negative, size=min(limit, len(negative)), replace=False)
        chosen = np.concatenate([pos, neg])
        similarities.append(np.asarray(row[chosen], dtype=np.float64))
        labels.append(np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]))
    if not similarities:
        raise SystemExit("没有可用的 query/gallery 配对")
    return np.concatenate(similarities), np.concatenate(labels)


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    if not positives or not negatives:
        raise ValueError("AUC 需要正负样本")
    return float(
        (ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/transreid-market"))
    parser.add_argument("--output", type=Path, default=Path("reports/tables/linear_probe.json"))
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = args.run_dir
    queries, q_pids, q_cams = read_labels(root / "query.csv")
    gallery, g_pids, g_cams = read_labels(root / "gallery.csv")
    q_features = np.load(root / "query_features.npy", mmap_mode="r", allow_pickle=False)
    g_features = np.load(root / "gallery_features.npy", mmap_mode="r", allow_pickle=False)

    rng = np.random.default_rng(args.seed)
    pids = np.unique(q_pids)
    train_pids = set(pids[::2].tolist())
    test_pids = set(pids[1::2].tolist())
    train_sims, train_labels = collect_pairs(
        rng, train_pids, q_features, g_features, q_pids, q_cams, g_pids, g_cams, args.limit
    )
    weights, bias = fit_logistic(train_sims, train_labels, epochs=args.epochs)
    test_sims, test_labels = collect_pairs(
        rng, test_pids, q_features, g_features, q_pids, q_cams, g_pids, g_cams, args.limit
    )
    probabilities = match_probabilities(test_sims, weights, bias)
    accuracy = float(np.mean((probabilities >= 0.5) == test_labels))
    auc = roc_auc(test_labels, test_sims)

    example = None
    for index, pid in enumerate(q_pids):
        if int(pid) not in test_pids:
            continue
        positive = np.flatnonzero((g_pids == pid) & (g_cams != q_cams[index]))
        negative = np.flatnonzero(g_pids != pid)
        if len(positive) < 1 or len(negative) < 2:
            continue
        candidates = [positive[0], negative[0], negative[1]]
        sims = np.array([q_features[index] @ g_features[j] for j in candidates], dtype=np.float64)
        probs = match_probabilities(sims, weights, bias)
        example = {
            "query": queries[index]["path"],
            "pid": int(pid),
            "camid": int(q_cams[index]),
            "candidates": [
                {
                    "gallery": gallery[j]["path"],
                    "pid": int(g_pids[j]),
                    "camid": int(g_cams[j]),
                    "similarity": float(sim),
                    "probability": float(prob),
                }
                for j, sim, prob in zip(candidates, sims, probs)
            ],
        }
        break

    result = {
        "run_dir": str(root),
        "split": "identity even/odd",
        "train_pairs": int(len(train_labels)),
        "test_pairs": int(len(test_labels)),
        "accuracy": accuracy,
        "auc": auc,
        "weights": [float(value) for value in weights],
        "bias": float(bias),
        "positive_probability_mean": float(probabilities[test_labels == 1].mean()),
        "negative_probability_mean": float(probabilities[test_labels == 0].mean()),
        "example": example,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        "pairs: train={}, test={}; accuracy={:.4f}; AUC={:.4f}; output={}".format(
            result["train_pairs"], result["test_pairs"], accuracy, auc, args.output
        )
    )


if __name__ == "__main__":
    main()
