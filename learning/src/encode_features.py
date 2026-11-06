"""d2-h5：用冻结的预训练 ResNet18 提取每一帧的视觉特征并缓存；文本指令用冻结的小型文本编码器按"唯一指令"缓存。

分工（我们一起写）：
  ★ 标记的三个函数由你来写：build_visual_encoder、preprocess、encode_frames，它们是"提取特征"最核心的部分；
  其余（读视频、缓存、元数据、计时）由我写好。
写完后运行 scripts/check_features.py，它会告诉你每个函数对不对、错在哪。
"""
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


# =============================================================== ★ 你来写的部分
def build_visual_encoder() -> torch.nn.Module:
    """返回一个"冻结的 ResNet18 特征提取器"：输入 (N,3,H,W) 的图像，输出 (N,512) 的特征。

    要做的事（每一步都有原因，写完请自己说得出来为什么）：
      1. 创建 torchvision 的 resnet18，加载官方预训练权重 ResNet18_Weights.IMAGENET1K_V1；
      2. 它原本最后有一个全连接层 net.fc（512 → 1000 类），我们只要它前面的 512 维特征，
         所以把 net.fc 换成 torch.nn.Identity()（什么都不做，原样输出）；
      3. 切到推理模式 net.eval()（BatchNorm 层改用固定统计量，否则同一张图在不同批次里特征不同）；
      4. 冻结参数：对每个参数 p 调用 p.requires_grad_(False)（不让它被训练、也不记录梯度）；
      5. 返回 net。
    提示：from torchvision.models import resnet18, ResNet18_Weights
    """
    from torchvision.models import resnet18, ResNet18_Weights
    
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)   # 带括号才是"调用"：造出网络并装上官方预训练参数
    net.fc = torch.nn.Identity()                             # 把 512→1000 的分类层换成"原样输出"，网络就输出 512 维特征
    net.eval()                                               # 推理模式：BatchNorm 用固定统计量，同一张图在任何批次里特征都一样
    for p in net.parameters():
        p.requires_grad_(False)                              # 冻结：参数不被训练，也不记录梯度
    
    return net


def preprocess(frames_uint8: torch.Tensor, size: int) -> torch.Tensor:
    """把一批原始图像变成网络要的输入。

    输入：frames_uint8，形状 (N,3,H,W)，类型 uint8，取值 0..255（这是视频解码出来的样子）。
    输出：形状 (N,3,size,size)，类型 float32，已经按 ImageNet 的均值和标准差归一化。
    要做的事：
      1. 转成浮点并缩放到 0..1：frames_uint8.float() / 255
      2. 缩放到 size×size：torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear",
         align_corners=False, antialias=True)   （antialias=True 缩小图像时更平滑，与常见做法一致）
      3. 逐通道归一化：(x - mean) / std，mean 和 std 要变形成 (1,3,1,1) 才能和 (N,3,size,size) 相减（广播）。
         用上面写好的常量 IMAGENET_MEAN、IMAGENET_STD，例如 torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    """
    x = frames_uint8.float() / 255                           # 整数 0..255 → 小数 0..1
    x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)   # (3,) → (1,3,1,1)，才能和 (N,3,s,s) 广播
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def encode_frames(encoder: torch.nn.Module, frames_uint8: torch.Tensor, size: int = DEFAULT_SIZE,
                  batch_size: int = 64, device: str = "cpu") -> torch.Tensor:
    """把一整个 episode 的所有帧编码成特征。

    输入：frames_uint8 形状 (L,3,H,W) uint8；输出：形状 (L,512) 的 float32 张量，放在 CPU 上，顺序与输入帧一致。
    要做的事：
      1. 把 encoder 放到 device 上（encoder.to(device)）；
      2. 在 `with torch.no_grad():` 里，每次取 batch_size 帧（切片 frames_uint8[i:i+batch_size]），
         用 preprocess 处理、放到 device、喂给 encoder，把结果 .cpu() 收集起来；
         为什么要分批：整个 episode 一次塞进显卡可能超过 6GB；为什么 no_grad：不需要梯度，省显存和时间；
      3. 用 torch.cat(..., dim=0) 把各批结果拼回 (L,512)。
    """
    encoder.to(device)                                       # 网络搬到 device（就地修改，不需要接收返回值）
    outs = []
    with torch.no_grad():                                    # 不记录梯度：省显存、省时间
        for i in range(0, frames_uint8.shape[0], batch_size):
            x = preprocess(frames_uint8[i:i + batch_size], size).to(device)   # 切出一批 → 预处理 → 搬到 device
            outs.append(encoder(x).cpu())                    # 编码后立刻搬回 CPU，显存里不堆积结果
    return torch.cat(outs, dim=0)                            # 各批 (b,512) 在第 0 维拼回 (L,512)，顺序不变


# =============================================================== 以下由我写好
@lru_cache(maxsize=1)
def _episode_meta():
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
    """用冻结的 MiniLM 编码指令：对最后一层隐状态按注意力掩码做平均池化，得到 (n,384)。"""
    from transformers import AutoModel, AutoTokenizer
    path = yaml.safe_load((LEARN / "configs/assets.yaml").read_text(encoding="utf-8"))["text_encoder"]["local_snapshot"]
    tok, mdl = AutoTokenizer.from_pretrained(PROJ / path), AutoModel.from_pretrained(PROJ / path).eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        enc = tok(list(texts), padding=True, return_tensors="pt")
        h = mdl(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        return ((h * m).sum(1) / m.sum(1)).numpy()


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
