"""CCVID 序列检索适配。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from .video import VideoSample as CCVIDSample
from .video import make_video_loader, select_frame_indices
from .video import mean_pool_features as mean_pool_features

if TYPE_CHECKING:
    from torch.utils.data import DataLoader
    from yacs.config import CfgNode


def load_ccvid_split(
    root: Path, split: str, frame_index: int = 0, num_frames: int = 1
) -> list[CCVIDSample]:
    """按划分文件顺序选帧；session3 的 camid 偏移 12。"""
    if split not in {"train", "query", "gallery"} or frame_index < 0 or num_frames <= 0:
        raise ValueError("划分须为 train/query/gallery，frame_index 须非负，num_frames 须为正数")
    root = root.resolve()
    samples = []
    seen = set()
    split_path = root / f"{split}.txt"
    for line_number, line in enumerate(split_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 3:
            raise ValueError(f"{split_path}:{line_number} 应包含序列路径、身份和衣服标签")
        sequence, pid_text, clothes = fields
        match = re.fullmatch(r"(session[123])/(\d+)_(\d+)", sequence)
        if match is None or int(match[2]) != int(pid_text):
            raise ValueError(f"无效序列路径或身份：{sequence}, {pid_text}")
        if sequence in seen:
            raise ValueError(f"重复序列：{sequence}")
        seen.add(sequence)
        directory = (root / sequence).resolve()
        directory.relative_to(root)
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        frames = sorted(directory.glob("*.jpg"))
        if not frames:
            raise ValueError(f"序列没有 JPG：{sequence}")
        if frame_index >= len(frames):
            raise ValueError(f"frame_index={frame_index} 超出 {sequence} 的 {len(frames)} 帧")
        indices = select_frame_indices(len(frames), num_frames, frame_index)
        camid = int(match[3]) + (12 if match[1] == "session3" else 0)
        samples.append(
            CCVIDSample(
                frame_paths=tuple(frames[index] for index in indices),
                sequence=sequence,
                pid=int(pid_text),
                camid=camid,
                clothes_label=clothes,
                num_frames=len(frames),
            )
        )
    if not samples:
        raise ValueError(f"空划分：{split_path}")
    return samples


def make_ccvid_loader(cfg: CfgNode) -> tuple[DataLoader, int, list[CCVIDSample]]:
    """按 query、gallery、序列、帧的顺序构造验证集。"""
    root = Path(cfg.DATASETS.ROOT_DIR)
    query = load_ccvid_split(root, "query", cfg.DATASETS.FRAME_INDEX, cfg.DATASETS.NUM_FRAMES)
    gallery = load_ccvid_split(root, "gallery", cfg.DATASETS.FRAME_INDEX, cfg.DATASETS.NUM_FRAMES)
    return make_video_loader(cfg, query, gallery)
