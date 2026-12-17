"""导出 CLIP-ReID 在 VReID（Move）或 CCVID 上的逐帧特征，供聚合方式对比使用。

与 run_clipreid.py 使用相同的配置、抽帧和预处理，但不做轨迹聚合，
而是保存每一帧的原始特征及其所属轨迹，便于离线比较不同加权方式。

用法（在仓库根目录）：
    .venv/bin/python scripts/extract_frame_features.py --frames 4 \
        --output-dir outputs/clipreid-vreid-frames-t4
    .venv/bin/python scripts/extract_frame_features.py --frames 0 \
        --output-dir outputs/clipreid-vreid-frames-all   # 0 表示全部帧
    .venv/bin/python scripts/extract_frame_features.py --frames 4 \
        --config configs/clipreid/ccvid_multiframe.yml --output-dir outputs/clipreid-ccvid-frames-t4
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from importlib import import_module
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reid.clipreid import environment_snapshot, git_snapshot, load_run_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/clipreid/vreid.yml")
    parser.add_argument("--frames", type=int, required=True, help="每条轨迹的帧数上限，0 为全部帧")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    frames = args.frames if args.frames > 0 else 100_000
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    cfg = load_run_config(ROOT, args.config, output_dir, batch_size=args.batch_size, frames=frames)

    import torch

    from reid.adapters.video import make_video_loader
    from reid.adapters.vreid import load_vreid_splits

    random.seed(cfg.SOLVER.SEED)
    np.random.seed(cfg.SOLVER.SEED)
    torch.manual_seed(cfg.SOLVER.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    started = perf_counter()
    if cfg.DATASETS.NAMES == "ccvid":
        from reid.adapters.ccvid import make_ccvid_loader

        loader, num_query, samples = make_ccvid_loader(cfg)
    else:
        query, gallery = load_vreid_splits(
            Path(cfg.DATASETS.ROOT_DIR), cfg.DATASETS.FRAME_INDEX, cfg.DATASETS.NUM_FRAMES
        )
        loader, num_query, samples = make_video_loader(cfg, query, gallery)
    make_model = import_module("model.make_model_clipreid").make_model
    model = make_model(cfg, num_class=cfg.MODEL.CHECKPOINT_CLASSES, camera_num=0, view_num=0)
    model.load_param(cfg.TEST.WEIGHT)
    model.to("cuda").eval()

    batches = []
    with torch.inference_mode():
        for images, *_ in loader:
            batches.append(model(images.to("cuda")).float().cpu().numpy())
    features = np.concatenate(batches).astype(np.float32)
    seconds = perf_counter() - started

    counts = [len(sample.frame_paths) for sample in samples]
    if features.shape[0] != sum(counts):
        raise ValueError("逐帧特征行数与采样帧数不一致")
    root = Path(cfg.DATASETS.ROOT_DIR)
    with (output_dir / "frames.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row", "track", "split", "pid", "camid", "clothes", "frame_path"])
        row = 0
        for track, sample in enumerate(samples):
            split = "query" if track < num_query else "gallery"
            for path in sample.frame_paths:
                writer.writerow(
                    [
                        row,
                        track,
                        split,
                        sample.pid,
                        sample.camid,
                        sample.clothes_label or "",
                        path.relative_to(root).as_posix(),
                    ]
                )
                row += 1
    np.save(output_dir / "frame_features.npy", features, allow_pickle=False)
    meta = {
        "model": "clipreid",
        "dataset": cfg.DATASETS.NAMES,
        "data_root": root.relative_to(ROOT).as_posix(),
        "frames_per_sequence": args.frames if args.frames > 0 else "all",
        "num_query": num_query,
        "num_gallery": len(samples) - num_query,
        "num_frames_total": int(features.shape[0]),
        "feature_dim": int(features.shape[1]),
        "inference_seconds": seconds,
        "weight": cfg.TEST.WEIGHT,
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    (output_dir / "env.txt").write_text(environment_snapshot(), encoding="utf-8")
    (output_dir / "git.txt").write_text(git_snapshot(ROOT), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
