"""视频序列表示、抽帧、聚合和 CLIP-ReID 测试加载器。"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from torch.utils.data import DataLoader
    from yacs.config import CfgNode


@dataclass(frozen=True)
class VideoSample:
    """视频序列及所选帧。"""

    frame_paths: tuple[Path, ...]
    sequence: str
    pid: int
    camid: int
    clothes_label: str | None
    num_frames: int

    @property
    def frame_path(self) -> Path:
        """首个选中帧，用于兼容单帧清单。"""
        return self.frame_paths[0]

    def as_record(self) -> tuple[str, int, int, int]:
        """转换为 CLIP-ReID 图像记录。"""
        return str(self.frame_path), self.pid, self.camid, 0


def select_frame_indices(frame_count: int, num_frames: int, frame_index: int = 0) -> list[int]:
    """均匀选取不重复的帧索引，包含首尾。"""
    if frame_count <= 0 or num_frames <= 0 or not 0 <= frame_index < frame_count:
        raise ValueError("帧数须为正数，frame_index 须在序列范围内")
    if num_frames == 1:
        return [frame_index]
    if frame_index != 0:
        raise ValueError("均匀抽帧要求 FRAME_INDEX=0")
    return np.linspace(0, frame_count - 1, min(frame_count, num_frames), dtype=int).tolist()


def mean_pool_features(features: np.ndarray, counts: list[int]) -> np.ndarray:
    """按序列帧数分组求均值。"""
    if (
        features.ndim != 2
        or not counts
        or any(count <= 0 for count in counts)
        or sum(counts) != len(features)
    ):
        raise ValueError("序列帧数与特征行数不一致")
    offsets = np.cumsum([0, *counts])
    return np.stack(
        [
            features[start:end].mean(axis=0)
            for start, end in zip(offsets[:-1], offsets[1:])
        ]
    )


def make_video_loader(
    cfg: CfgNode,
    query: list[VideoSample],
    gallery: list[VideoSample],
    *,
    viewid: int = 0,
    collate_module: str = "datasets.make_dataloader_clipreid",
) -> tuple[DataLoader, int, list[VideoSample]]:
    """顺序展开轨迹采样帧，同时保留序列边界。"""
    from torch.utils.data import DataLoader
    from torchvision import transforms as T

    image_dataset = import_module("datasets.bases").ImageDataset
    collate = import_module(collate_module).val_collate_fn
    samples = query + gallery
    transform = T.Compose(
        [
            T.Resize(cfg.INPUT.SIZE_TEST),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
        ]
    )
    records = [
        (str(path), sample.pid, sample.camid, viewid)
        for sample in samples
        for path in sample.frame_paths
    ]
    dataset = image_dataset(records, transform)
    loader = DataLoader(
        dataset,
        batch_size=cfg.TEST.IMS_PER_BATCH,
        shuffle=False,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
        collate_fn=collate,
    )
    return loader, len(query), samples
