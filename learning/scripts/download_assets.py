"""按固定数据版本下载目标任务所需的示教表和视频，并校验下载内容。

全部固定版本，下载后校验大小或哈希，并写出 configs/assets.yaml。可重复运行：已下载且大小一致的文件会跳过。

    bash scripts/run.sh python -u /home/denni/Job/learning/scripts/download_assets.py"""
import hashlib
import os
import sys
import time
from datetime import date
from pathlib import Path

PROJ = Path("/home/denni/Job/wm-robot-lab")
os.environ.setdefault("TORCH_HOME", str(PROJ / ".cache/torch"))     # 把 torchvision 权重放进项目缓存（被 .gitignore 排除）

import pandas as pd
import yaml
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

REPO, REV = "lerobot/libero", "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
LOCAL = PROJ / "data/libero_demonstrations/lerobot_libero"
TASK_IDS = (34, 38)
TEXT_REPO = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOTAL_GB = 2.0
api = HfApi()
manifest = {"created": str(date.today()), "note": "d2-h5 下载清单；脚本 learning/scripts/download_assets.py"}


def sha256(path):
    """分块读取文件并计算 SHA-256，校验下载文件完整性。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- 1. 示教视频
meta = pd.read_parquet(LOCAL / "meta/episodes/chunk-000/file-000.parquet")
ep_task = pd.concat([pd.read_parquet(p, columns=["episode_index", "task_index"]) for p in sorted((LOCAL / "data").rglob("*.parquet"))]) \
    .drop_duplicates("episode_index").set_index("episode_index")["task_index"]
meta = meta.merge(ep_task.rename("task_index"), left_on="episode_index", right_index=True)
meta = meta[meta.task_index.isin(TASK_IDS)]
need = set()
for key in ("image", "image2"):
    for c, f in set(zip(meta[f"videos/observation.images.{key}/chunk_index"].astype(int), meta[f"videos/observation.images.{key}/file_index"].astype(int))):
        need.add(f"videos/observation.images.{key}/chunk-{c:03d}/file-{f:03d}.mp4")
sizes = {e.path: e.size for e in api.list_repo_tree(REPO, repo_type="dataset", revision=REV, path_in_repo="videos", recursive=True) if hasattr(e, "size")}
total = sum(sizes[p] for p in need)
print(f"== 1. 示教视频：{len(meta)} 个 episode 涉及 {len(need)} 个 mp4（两路相机），合计 {total / 1e6:.0f} MB")
free_gb = os.statvfs(str(LOCAL)).f_bavail * os.statvfs(str(LOCAL)).f_frsize / 1e9
assert total < MAX_TOTAL_GB * 1e9, f"视频合计超过 {MAX_TOTAL_GB} GB，停止，请人工确认"
assert free_gb > total / 1e9 + 5, f"磁盘剩余 {free_gb:.0f} GB 不足"
t0 = time.perf_counter()
for i, rel in enumerate(sorted(need), 1):
    dst = LOCAL / rel
    if dst.exists() and dst.stat().st_size == sizes[rel]:
        print(f"  [{i}/{len(need)}] 已存在，跳过 {rel}")
        continue
    hf_hub_download(REPO, rel, repo_type="dataset", revision=REV, local_dir=LOCAL)
    assert dst.stat().st_size == sizes[rel], f"{rel} 大小不符"
    print(f"  [{i}/{len(need)}] 下载完成 {rel}  {sizes[rel] / 1e6:.1f} MB  累计用时 {time.perf_counter() - t0:.0f}s")
manifest["demo_videos"] = {"repo": REPO, "revision": REV, "files": len(need), "total_mb": round(total / 1e6, 1),
                           "paths": sorted(need), "verified": "每个文件大小与 Hub 记录一致"}

# ---------------------------------------------------------------- 2. ResNet18 预训练权重
print("\n== 2. ResNet18 预训练权重（torchvision IMAGENET1K_V1）")
import torch
import torchvision
from torchvision.models import ResNet18_Weights, resnet18

w = ResNet18_Weights.IMAGENET1K_V1
net = resnet18(weights=w)                      # 若本地没有会自动下载到 TORCH_HOME
ckpt = Path(os.environ["TORCH_HOME"]) / "hub/checkpoints" / Path(w.url).name
digest = sha256(ckpt)
assert digest.startswith(Path(w.url).stem.split("-")[1]), "sha256 前缀与文件名里的哈希不符"
print(f"  {ckpt.name}  {ckpt.stat().st_size / 1e6:.1f} MB  sha256={digest[:16]}…")
manifest["resnet18"] = {"source": w.url, "weights_enum": "torchvision.models.ResNet18_Weights.IMAGENET1K_V1", "torchvision": torchvision.__version__,
                        "file": str(ckpt.relative_to(PROJ)), "size_bytes": ckpt.stat().st_size, "sha256": digest,
                        "image_transform": "torchvision 预设：缩放 256、中心裁剪 224、按 ImageNet 均值/标准差归一化（以 weights.transforms() 为准；本项目是否改用 128 输入在 d2-h5 再定）",
                        "feature_dim": 512, "verified": "sha256 前缀与官方文件名中的哈希一致"}

# ---------------------------------------------------------------- 3. 小型文本编码器
print(f"\n== 3. 小型文本编码器 {TEXT_REPO}")
info = api.model_info(TEXT_REPO)
rev = info.sha
patterns = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json", "model.safetensors"]
tsizes = {s.rfilename: s.size for s in api.model_info(TEXT_REPO, revision=rev, files_metadata=True).siblings}
ttotal = sum(tsizes.get(p, 0) for p in patterns)
print(f"  版本 {rev}；需要的文件合计 {ttotal / 1e6:.0f} MB")
assert ttotal < 500e6
path = snapshot_download(TEXT_REPO, revision=rev, allow_patterns=patterns)
for p in patterns:
    assert (Path(path) / p).stat().st_size == tsizes[p] or (Path(path) / p).is_symlink(), p
manifest["text_encoder"] = {"repo": TEXT_REPO, "revision": rev, "license": info.card_data.license if info.card_data else None,
                            "files": {p: tsizes[p] for p in patterns}, "total_mb": round(ttotal / 1e6, 1),
                            "local_snapshot": str(Path(path).relative_to(PROJ)), "feature_dim": 384,
                            "pooling": "对最后一层隐状态按注意力掩码做平均池化（需自己实现，不依赖 sentence-transformers 包）"}
try:
    import transformers
    from transformers import AutoModel, AutoTokenizer

    tok, mdl = AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path).eval()
    text = ["pick up the black bowl between the plate and the ramekin and place it on the plate",
            "pick up the black bowl from table center and place it on the plate"]
    with torch.no_grad():
        enc = tok(text, padding=True, return_tensors="pt")
        h = mdl(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        emb = (h * m).sum(1) / m.sum(1)
    cos = torch.nn.functional.cosine_similarity(emb[0], emb[1], dim=0).item()
    print(f"  transformers {transformers.__version__}：两条任务指令编码为 {tuple(emb.shape)}，彼此余弦相似度 {cos:.3f}")
    manifest["text_encoder"]["smoke_test"] = f"transformers {transformers.__version__}；两条任务指令编码形状 {list(emb.shape)}，余弦相似度 {cos:.3f}"
except Exception as e:  # 路线图：文本下载或加载有问题时记阻塞，不影响视觉缓存
    print("  文本编码器加载失败（记为阻塞）:", repr(e))
    manifest["text_encoder"]["smoke_test"] = f"加载失败：{e!r}"

(Path("/home/denni/Job/learning/configs") / "assets.yaml").write_text(yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False, width=140), encoding="utf-8")
print("\n已写出 learning/configs/assets.yaml")
