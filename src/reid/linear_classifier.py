"""以余弦相似度为输入的线性匹配器骨架。"""

from typing import Tuple

import numpy as np


def _features(value: object, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim not in (1, 2) or array.size == 0:
        raise ValueError("{} 须为非空一维或二维数组".format(name))
    if not np.isfinite(array).all():
        raise ValueError("{} 含 NaN/Inf".format(name))
    return array


def l2_normalize(features: np.ndarray) -> np.ndarray:
    """按行做 L2 归一化；零向量直接报错。"""
    array = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("特征中存在零向量")
    return array / norms


def cosine_similarity(query_features: object, gallery_features: object) -> np.ndarray:
    """返回 (num_gallery,) 或 (num_query, num_gallery) 的余弦相似度。"""
    query = _features(query_features, "query_features")
    gallery = _features(gallery_features, "gallery_features")
    if gallery.ndim != 2:
        raise ValueError("gallery_features 须为二维数组")
    if query.ndim == 1:
        query = query[None, :]
    if query.shape[1] != gallery.shape[1]:
        raise ValueError("query 与 gallery 的特征维度不一致")
    query = l2_normalize(query)
    gallery = l2_normalize(gallery)
    similarities = query @ gallery.T
    return similarities[0] if similarities.shape[0] == 1 else similarities


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -60.0, 60.0)))


def fit_logistic(
    similarities: object,
    labels: object,
    *,
    epochs: int = 3000,
    learning_rate: float = 0.1,
    l2: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """用梯度下降拟合 P(match)=sigmoid(w*similarity+b)。"""
    scores = np.asarray(similarities, dtype=np.float64).reshape(-1, 1)
    targets = np.asarray(labels, dtype=np.float64).reshape(-1)
    if scores.shape[0] != targets.shape[0] or not scores.shape[0]:
        raise ValueError("similarities 与 labels 长度不一致")
    if not np.isfinite(scores).all():
        raise ValueError("similarities 含 NaN/Inf")
    if not np.isin(targets, (0.0, 1.0)).all():
        raise ValueError("labels 只允许 0 或 1")
    if len(np.unique(targets)) != 2:
        raise ValueError("训练集须同时包含正负样本")
    if epochs <= 0 or learning_rate <= 0 or l2 < 0:
        raise ValueError("epochs/learning_rate 须为正，l2 须非负")

    weights = np.zeros(1, dtype=np.float64)
    bias = 0.0
    count = float(targets.shape[0])
    for _ in range(epochs):
        probabilities = _sigmoid(scores @ weights + bias)
        error = probabilities - targets
        weights -= learning_rate * (scores.T @ error / count + l2 * weights)
        bias -= learning_rate * float(error.mean())
    return weights, bias


def match_probabilities(similarities: object, weights: np.ndarray, bias: float) -> np.ndarray:
    scores = np.asarray(similarities, dtype=np.float64).reshape(-1, 1)
    if not np.isfinite(scores).all():
        raise ValueError("similarities 含 NaN/Inf")
    return _sigmoid(scores @ np.asarray(weights, dtype=np.float64) + bias).reshape(-1)


def candidate_probabilities(
    query_feature: object,
    candidate_features: object,
    weights: np.ndarray,
    bias: float,
) -> np.ndarray:
    """给一张 query 的每个候选输出匹配概率。"""
    query = _features(query_feature, "query_feature")
    if query.ndim != 1:
        raise ValueError("query_feature 须为一维数组")
    similarities = cosine_similarity(query, candidate_features)
    return match_probabilities(similarities, weights, bias)
