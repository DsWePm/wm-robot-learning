"""用冻结的 ResNet18 编码示教视频并缓存视觉特征，同时缓存任务文本特征。

输入是逐回合的视频及元数据；输出是冻结特征缓存和编码配置。
图像按帧号读取以避免浮点时间误差；训练时不更新编码器权重。
空间网格与 PCA 缓存由 scripts/encode_wm_features.py 生成。"""
import argparse
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import yaml

from instruction import encode_instructions

PROJ = Path("/home/denni/Job/wm-robot-lab")
LEARN = Path("/home/denni/Job/learning")
os.environ.setdefault("TORCH_HOME", str(PROJ / ".cache/torch"))   # torchvision 的预训练权重放在项目缓存里（download_assets.py 已下载）
DATA = PROJ / "data/libero_demonstrations/lerobot_libero"
FEATURE_DIR = PROJ / "data/features"          # 特征文件很大，放在被 .gitignore 排除的目录里
IMAGENET_MEAN = (0.485, 0.456, 0.406)         # ImageNet 预训练时用的归一化参数（RGB 顺序）
IMAGENET_STD = (0.229, 0.224, 0.225)
FEATURE_DIM = 512
DEFAULT_SIZE = 128                            # 与仿真评测的 128×128 保持一致（可调，见 configs/encoder.yaml）
CAMERAS = {"image": "agentview", "image2": "wrist"}


def build_visual_encoder() -> torch.nn.Module:
    """加载 ImageNet 预训练 ResNet18，移除分类层并冻结参数；输出每帧 512 维特征。"""
    from torchvision.models import resnet18, ResNet18_Weights

    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval()                                               # 推理模式：BatchNorm 用固定统计量，同一张图在任何批次里特征都一样
    for p in net.parameters():
        p.requires_grad_(False)

    return net


def preprocess(frames_uint8: torch.Tensor, size: int) -> torch.Tensor:
    """将批量图像从 uint8 转为零到一浮点数，缩放尺寸并按 ImageNet 通道统计量标准化。"""
    x = frames_uint8.float() / 255
    x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def encode_frames(encoder: torch.nn.Module, frames_uint8: torch.Tensor, size: int = DEFAULT_SIZE,
                  batch_size: int = 64, device: str = "cpu") -> torch.Tensor:
    """在评估模式且不记录梯度的条件下分批编码图像；按原帧顺序返回 CPU 上的特征。"""
    encoder.to(device)
    outs = []
    with torch.no_grad():
        for i in range(0, frames_uint8.shape[0], batch_size):
            x = preprocess(frames_uint8[i:i + batch_size], size).to(device)
            outs.append(encoder(x).cpu())
    return torch.cat(outs, dim=0)


@lru_cache(maxsize=1)
def _episode_meta():
    """读取示教回合元数据，并以回合编号作为查询索引。"""
    import pandas as pd
    return pd.read_parquet(DATA / "meta/episodes/chunk-000/file-000.parquet").set_index("episode_index")


def decode_episode(episode_id: int, camera: str = "image") -> torch.Tensor:
    """从 mp4 里取出一个 episode 的全部帧：(L,3,256,256) uint8；帧数必须等于元数据里的 length。"""
    from torchcodec.decoders import VideoDecoder
    row = _episode_meta().loc[int(episode_id)]
    key = f"observation.images.{camera}"
    path = DATA / f"videos/{key}/chunk-{int(row[f'videos/{key}/chunk_index']):03d}/file-{int(row[f'videos/{key}/file_index']):03d}.mp4"
    # 按"帧号"取，不按"时间区间"取：元数据里的起止时间有浮点误差（如 49.99999999999999，本应是 50.0），
    # 按时间取会把上一个 episode 的最后一帧也捞进来，整段帧错位 1 帧（91 个 episode 里有 55 个如此）。
    dec = VideoDecoder(str(path))
    fps, t0, n = dec.metadata.average_fps, float(row[f"videos/{key}/from_timestamp"]), int(row["length"])
    first = round(t0 * fps)
    batch = dec.get_frames_in_range(first, first + n)
    assert abs(batch.pts_seconds[0].item() - t0) < 0.5 / fps, f"episode {episode_id} 首帧时间 {batch.pts_seconds[0].item()} 与元数据起点 {t0} 对不上"
    assert batch.data.shape[0] == n, f"episode {episode_id} 解码帧数 {batch.data.shape[0]} != 元数据长度 {n}"
    return batch.data


def cache_episode(episode_id, camera, encoder, size=DEFAULT_SIZE, batch_size=64, device="cpu", out_dir=FEATURE_DIR):
    """提取并保存一个 episode 一路相机的特征；只追加，已存在的文件不覆盖（返回 None）。"""
    out = Path(out_dir) / f"{camera}_ep{int(episode_id):04d}.npz"
    if out.exists():
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = decode_episode(episode_id, camera)
    t0 = time.perf_counter()
    feats = encode_frames(encoder, frames, size, batch_size, device)
    if device != "cpu":
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    assert feats.shape == (frames.shape[0], FEATURE_DIM) and torch.isfinite(feats).all()
    np.savez(out, features=feats.numpy().astype(np.float32), frame_index=np.arange(frames.shape[0]), episode_index=int(episode_id),
             image_size=size, camera=camera)
    return {"episode": int(episode_id), "camera": camera, "frames": int(frames.shape[0]), "seconds": sec, "ms_per_frame": 1000 * sec / frames.shape[0],
            "file": str(out.relative_to(PROJ)) if PROJ in out.parents else str(out), "mb": out.stat().st_size / 1e6}


def initial_subset():
    """首次验证用的小子集：每个任务各 1 个训练 episode + 任务 34 的 1 个验证 episode（路线图：2 条 train + 1 条 val）。"""
    sp = json.loads((LEARN / "data/manifests/splits.json").read_text(encoding="utf-8"))["tasks"]
    train = [sp[t]["train"][0] for t in sorted(sp)]
    val = [sp[sorted(sp)[0]]["val"][0]]
    return {"train": train, "val": val}


def encode_texts(texts):
    """调用共享文本编码器，保留历史接口所需的逐指令汇总特征。"""
    return encode_instructions(texts).policy_vector().numpy()


def cache_texts(out_dir=FEATURE_DIR):
    """语言来自原始指令（configs/tasks.yaml 里的 language_dataset），不是任务编号；按唯一指令缓存。"""
    tasks = yaml.safe_load((LEARN / "configs/tasks.yaml").read_text(encoding="utf-8"))["tasks"]
    texts = sorted({t["language_dataset"] for t in tasks.values()})
    emb = encode_texts(texts)
    out = Path(out_dir) / "text_embeddings.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, texts=np.array(texts), embeddings=emb)
    return texts, emb


def main():
    """解析编码范围、图像尺寸和批量参数，缓存指定示教的视觉特征及任务文本。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="缓存全部 episode（后台命令），否则只做初始小子集")
    ap.add_argument("--size", type=int, default=DEFAULT_SIZE)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = build_visual_encoder()
    if a.all:
        sp = json.loads((LEARN / "data/manifests/splits.json").read_text(encoding="utf-8"))["tasks"]
        subset = {k: sorted(e for t in sp.values() for e in t[k]) for k in ("train", "val", "test")}
    else:
        subset = initial_subset()
    print("设备", device, "| 输入尺寸", a.size, "| 批大小", a.batch, "| 要缓存的 episode", {k: len(v) for k, v in subset.items()})
    log = []
    for part, eps in subset.items():
        for e in eps:
            for cam in CAMERAS:
                r = cache_episode(e, cam, encoder, a.size, a.batch, device)
                if r:
                    r["partition"] = part
                    log.append(r)
                    print(f"  [{part}] ep{e} {cam}: {r['frames']} 帧，{r['ms_per_frame']:.2f} ms/帧，{r['mb']:.2f} MB")
    vram = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else None
    texts, emb = cache_texts()
    print(f"文本：{len(texts)} 条唯一指令 -> {emb.shape}")
    # 元数据：权重版本、预处理、已缓存的 episode 及分区（追加合并，不覆盖旧记录）
    meta_path = LEARN / "configs/encoder.yaml"
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"cached": {}}
    assets = yaml.safe_load((LEARN / "configs/assets.yaml").read_text(encoding="utf-8"))
    meta.update({"visual": {"model": "torchvision resnet18 (fc 换成 Identity)", "weights": assets["resnet18"]["weights_enum"], "weights_sha256": assets["resnet18"]["sha256"],
                            "feature_dim": FEATURE_DIM, "input_size": a.size, "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD),
                            "frozen": True, "mode": "eval + no_grad", "cameras": CAMERAS},
                 "text": {"model": assets["text_encoder"]["repo"], "revision": assets["text_encoder"]["revision"], "feature_dim": 384,
                          "source_of_language": "configs/tasks.yaml 的 language_dataset（原始指令），不是 task_index"},
                 "storage": {"dir": str(FEATURE_DIR.relative_to(PROJ)), "format": "每个 (相机, episode) 一个 npz：features(L,512)、frame_index(L)；只追加不覆盖"}})
    for r in log:
        meta["cached"][f"{r['camera']}_ep{r['episode']}"] = {"partition": r["partition"], "frames": r["frames"], "ms_per_frame": round(r["ms_per_frame"], 3), "mb": round(r["mb"], 3)}
    if vram is not None:
        meta["peak_vram_mb_last_run"] = round(vram, 1)
    meta_path.write_text(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False, width=140), encoding="utf-8")
    print("已更新", meta_path, "| 峰值显存", f"{vram:.0f} MB" if vram else "CPU")


if __name__ == "__main__":
    main()
