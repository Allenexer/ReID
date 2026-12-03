"""按课程 VReID 的 MATLAB 轨迹表和 query_IDX 读取测试划分。"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .video import VideoSample, select_frame_indices

TEST_INDEX_FILES = ("info/test_name.txt", "info/tracks_test_info.mat", "info/query_IDX.mat")
FRAME_NAME = re.compile(r"(?P<pid>[0-9]+)C(?P<cam>[0-9]+)T(?P<track>[0-9]+)F[0-9]+\.jpg")


def load_vreid_splits(
    root: Path, frame_index: int = 0, num_frames: int = 1
) -> tuple[list[VideoSample], list[VideoSample]]:
    from scipy.io import loadmat

    names_path, tracks_path, query_path = (root / name for name in TEST_INDEX_FILES)
    names = names_path.read_text(encoding="utf-8-sig").splitlines()
    tracks = loadmat(tracks_path)["track_test_info"]
    query_idx = loadmat(query_path)["query_IDX"]
    if tracks.ndim != 2 or tracks.shape[1] != 4 or tracks.dtype.kind not in "iu":
        raise ValueError("track_test_info 须为 N × 4 整数矩阵")
    if query_idx.ndim != 2 or 1 not in query_idx.shape or query_idx.dtype.kind not in "iu":
        raise ValueError("query_IDX 须为整数行/列向量")
    query_rows = query_idx.ravel().tolist()
    query_set = set(query_rows)
    if (
        not query_rows
        or len(query_set) != len(query_rows)
        or min(query_set) < 1
        or max(query_set) > len(tracks)
        or len(query_set) == len(tracks)
    ):
        raise ValueError("query_IDX 存在重复、越界或空划分")
    samples = []
    used = np.zeros(len(names), dtype=bool)
    if len(set(names)) != len(names):
        raise ValueError("test_name.txt 存在重复帧")
    for row, (start, end, pid, camid) in enumerate(tracks.tolist(), 1):
        if not 1 <= start <= end <= len(names) or used[start - 1 : end].any():
            raise ValueError(f"轨迹 {row} 的帧区间越界或重叠")
        used[start - 1 : end] = True
        paths = []
        for name in names[start - 1 : end]:
            match = FRAME_NAME.fullmatch(name)
            if match is None or (int(match["pid"]), int(match["cam"])) != (pid, camid):
                raise ValueError(f"轨迹 {row} 的帧名与 pid/camid 不一致：{name}")
            path = root / "bbox_test" / match["pid"] / name
            if not path.is_file():
                raise FileNotFoundError(path)
            paths.append(path)
        indices = select_frame_indices(len(paths), num_frames, frame_index)
        samples.append(
            VideoSample(
                frame_paths=tuple(paths[i] for i in indices),
                sequence=str(row),
                pid=pid,
                camid=camid,
                clothes_label=None,
                num_frames=len(paths),
            )
        )
    if not used.all():
        raise ValueError("轨迹表未覆盖 test_name.txt 全部帧")
    query = [samples[row - 1] for row in query_rows]
    gallery = [sample for row, sample in enumerate(samples, 1) if row not in query_set]
    return query, gallery
