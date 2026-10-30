"""d1-h6：下载示例 episode 所在的两个 mp4（固定 revision），解码该 episode 的帧并保存几张预览图。

    bash scripts/run.sh python /mnt/e/Research/Job/learning/scripts/verify_episode_video.py
"""
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image
from torchcodec.decoders import VideoDecoder

REPO = "lerobot/libero"
REV = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
LOCAL = Path("/mnt/e/Research/Job/wm-robot-lab/data/libero_demonstrations/lerobot_libero")
OUT = Path("/mnt/e/Research/Job/wm-robot-lab/outputs/d1h6")
OUT.mkdir(parents=True, exist_ok=True)

EPISODE, LENGTH = 1272, 84
T0, T1 = 607.9, 616.3          # 来自 meta/episodes 的 from_timestamp / to_timestamp
CAMERAS = {"image": "agentview", "image2": "wrist"}

for key, name in CAMERAS.items():
    rel = f"videos/observation.images.{key}/chunk-000/file-027.mp4"
    path = hf_hub_download(REPO, rel, repo_type="dataset", revision=REV, local_dir=LOCAL)
    print(f"[{name}] {rel}  {Path(path).stat().st_size / 1e6:.1f} MB")
    dec = VideoDecoder(path)
    md = dec.metadata
    print(f"  视频总帧数 {md.num_frames}  fps {md.average_fps}  尺寸 {md.width}x{md.height}  时长 {md.duration_seconds:.1f}s")
    batch = dec.get_frames_played_in_range(T0, T1)
    frames = batch.data                      # (N, C, H, W) uint8
    print(f"  episode {EPISODE} 解码帧数 {frames.shape[0]}（期望 {LENGTH}）  形状 {tuple(frames.shape[1:])}  均值 {frames.float().mean():.1f}")
    for tag, i in [("first", 0), ("mid", frames.shape[0] // 2), ("last", frames.shape[0] - 1)]:
        Image.fromarray(frames[i].permute(1, 2, 0).numpy()).save(OUT / f"ep{EPISODE}_{name}_{tag}.png")
print("预览图保存在", OUT)
