"""编码 D4 回放的空间视觉网格并拟合训练集 PCA，缓存当前模型复用的空间特征。

再在训练分区上拟合一个固定的 PCA（每格 512 → 128），得到 WM 训练用的整合数据。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/encode_wm_features.py --stage encode   # 约 82k 帧，GPU
    bash scripts/run.sh python ~/Job/learning/scripts/encode_wm_features.py --stage pca      # 拟合 PCA + 整合

encode：每个 npz 的 images (L,256,256,3)（已旋转 180°，与闭环评估一致）→ 与 BC 闭环相同的预处理（128×128、ImageNet 归一化）
        → ResNet18 去掉池化 → (L,512,4,4) → 换成 (L,16,512)（16 格按行优先：格 = 行×4 + 列）→ float16 存到
        wm-robot-lab/data/wm_features/spatial/<任务>/ep<示教>/<名字>.npy（float16）。
pca：只用训练分区的帧（示教重放、BC 前缀、分支）拟合：每个格子的 512 维向量都当一个样本（16 格共用一个投影），
     中心化后做特征分解取前 128 个方向。保存 pca.npz（均值、方向、各方向方差），并把全部帧投影成 (L,16,128)，
     与状态、动作、成功标志一起整合成 wm_store.npz + wm_store_index.csv（每条轨迹一行）。"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/denni/Job/learning/src")
import encode_features as ef

ROOT = Path("/home/denni/Job")
D4 = ROOT / "wm-robot-lab/outputs/d4-branches"
OUT = ROOT / "wm-robot-lab/data/wm_features"
MANIFEST = ROOT / "learning/reports/d4-branches/manifest.csv"
N_PCA = 128
C, G = 512, 4


def demo_list():
    """(任务, 划分, 示教, 初始状态, 摆放种子) —— 来自 D4 清单。"""
    seen = {}
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8")):
        seen[(int(r["task"]), int(r["episode"]))] = r["split"]
    return sorted((t, s, e) for (t, e), s in seen.items())


class Files(torch.utils.data.Dataset):
    def __init__(self, paths):
        """保存待编码回放文件列表。"""
        self.paths = paths

    def __len__(self):
        """返回当前数据容器可读取的样本数量。"""
        return len(self.paths)

    def __getitem__(self, i):
        """读取一个回放的原始相机帧并转换通道顺序，返回文件名和张量。"""
        z = np.load(self.paths[i])
        return str(self.paths[i]), torch.from_numpy(z["images"]).permute(0, 3, 1, 2).contiguous()


def stage_encode(dev):
    """去掉视觉编码器全局池化，分批缓存每帧的空间网格。"""
    net = ef.build_visual_encoder()
    net.avgpool = torch.nn.Identity()                       # 与 BC 闭环、run_spatial_bc.py 的空间特征一致
    net.to(dev)
    todo = []
    for task, split, e in demo_list():
        d = D4 / str(task) / f"ep{e:04d}"
        for f in sorted(d.glob("*.npz")):
            out = OUT / "spatial" / str(task) / f"ep{e:04d}" / (f.stem + ".npy")
            if not out.exists():
                todo.append((f, out))
    print(f"要编码 {len(todo)} 个文件", flush=True)
    dl = torch.utils.data.DataLoader(Files([f for f, _ in todo]), batch_size=None, num_workers=4, prefetch_factor=4)
    outs = {str(f): o for f, o in todo}
    t0, n = time.perf_counter(), 0
    for k, (path, frames) in enumerate(dl):
        z = ef.encode_frames(net, frames, ef.DEFAULT_SIZE, 128, dev).numpy()          # (L, 8192)，顺序 通道×行×列
        assert z.shape == (frames.shape[0], C * G * G) and np.isfinite(z).all()
        cells = z.reshape(-1, C, G * G).transpose(0, 2, 1)                             # (L, 16, 512)
        o = outs[path]
        o.parent.mkdir(parents=True, exist_ok=True)
        tmp = o.with_name(o.stem + ".tmp.npy")
        np.save(tmp, cells.astype(np.float16))
        tmp.rename(o)                                                                   # 写完再改名：中断时不留半个文件
        n += frames.shape[0]
        if (k + 1) % 100 == 0 or k + 1 == len(todo):
            el = time.perf_counter() - t0
            print(f"  {k + 1}/{len(todo)} 文件，{n} 帧，{el / 60:.1f} 分，{1000 * el / n:.2f} ms/帧", flush=True)


def load_cells(task, e, name):
    """读取指定任务、示教和分支对应的空间特征缓存。"""
    return np.load(OUT / "spatial" / str(task) / f"ep{e:04d}" / f"{name}.npy")


def trajectories():
    """每条轨迹一行：示教重放（replay）、BC 前缀（bc_prefix）、分支（branch，只存分支点之后的 49 帧，前缀指向 replay 或 bc_prefix）。"""
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    trajs = []
    for task, split, e in demo_list():
        trajs.append(dict(task=task, split=split, episode=e, name="replay", kind="replay"))
        trajs.append(dict(task=task, split=split, episode=e, name="bc_prefix", kind="bc_prefix"))
    for r in rows:
        if r["kind"] == "skipped":
            continue
        trajs.append(dict(task=int(r["task"]), split=r["split"], episode=int(r["episode"]), name=Path(r["file"]).stem, kind="branch",
                          branch_kind=r["kind"], point=int(r["point"]), point_kind=r["point_kind"], point_src=r["point_src"],
                          t=int(r["t"]), lifted=r["lifted"], over_plate=r["over_plate"], success_any=r["success_any"]))
    return trajs


def stage_pca(dev):
    """只从训练分区拟合逐格子 PCA，再转换各分区并保存特征与投影参数。"""
    trajs = trajectories()
    # 1. 拟合：训练分区全部帧的格向量
    t0 = time.perf_counter()
    s1, s2, n = torch.zeros(C, dtype=torch.float64, device=dev), torch.zeros(C, C, dtype=torch.float64, device=dev), 0
    for tr in trajs:
        if tr["split"] != "train":
            continue
        x = torch.from_numpy(np.load(OUT / "spatial" / str(tr["task"]) / f"ep{tr['episode']:04d}" / f"{tr['name']}.npy")
                             .astype(np.float32)).to(dev).reshape(-1, C).double()
        s1 += x.sum(0); s2 += x.T @ x; n += x.shape[0]
    mean = s1 / n
    cov = s2 / n - torch.outer(mean, mean)
    ev, vec = torch.linalg.eigh(cov)
    ev, vec = ev.flip(0), vec.flip(1)
    comps = vec[:, :N_PCA].T.contiguous()                                              # (128, 512)
    kept = float(ev[:N_PCA].sum() / ev.sum())
    print(f"PCA：{n} 个格向量，训练集保留方差 {kept:.4f}，用时 {time.perf_counter() - t0:.0f} 秒", flush=True)
    # 2. 投影全部帧并整合
    feats, states, actions, success, objects, index = [], [], [], [], [], []
    row, resid = 0, {"train": [0.0, 0.0], "val": [0.0, 0.0], "test": [0.0, 0.0]}
    for tr in trajs:
        d = D4 / str(tr["task"]) / f"ep{tr['episode']:04d}"
        raw = np.load(d / f"{tr['name']}.npz")
        x = torch.from_numpy(np.load(OUT / "spatial" / str(tr["task"]) / f"ep{tr['episode']:04d}" / f"{tr['name']}.npy")
                             .astype(np.float32)).to(dev).double()                    # (L,16,512)
        xc = x - mean
        p = xc @ comps.T                                                               # (L,16,128)
        rec = p @ comps
        resid[tr["split"]][0] += float(((xc - rec) ** 2).sum()); resid[tr["split"]][1] += float((xc ** 2).sum())
        L = x.shape[0]
        a = np.full((L, 7), np.nan)
        a[:L - 1] = raw["actions"]
        feats.append(p.float().cpu().numpy().astype(np.float16)); states.append(raw["states"]); actions.append(a)
        success.append(raw["success"]); objects.append(raw["objects"])
        index.append({**tr, "row": row, "length": L})
        row += L
    out = {"feats": np.concatenate(feats), "states": np.concatenate(states).astype(np.float32),
           "actions": np.concatenate(actions).astype(np.float32), "success": np.concatenate(success), "objects": np.concatenate(objects).astype(np.float32)}
    np.savez(OUT / "wm_store.npz", **out)
    np.savez(OUT / "pca.npz", mean=mean.cpu().numpy(), components=comps.cpu().numpy(), eigvals=ev.cpu().numpy(), n_vectors=n)
    keys = sorted({k for r in index for k in r}, key=lambda k: list(index[-1]).index(k) if k in index[-1] else -1)
    with open(OUT / "wm_store_index.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(index)
    info = {"n_frames": int(row), "n_trajectories": len(index), "pca_dims": N_PCA, "pca_fit_vectors": int(n),
            "kept_variance_train_eig": round(kept, 4),
            "kept_variance_by_split": {k: round(1 - v[0] / v[1], 4) for k, v in resid.items() if v[1] > 0},
            "by_kind_split": {f"{k}_{s}": sum(1 for r in index if r["kind"] == k and r["split"] == s) for k in ("replay", "bc_prefix", "branch") for s in ("train", "val", "test")}}
    (OUT / "wm_store_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))


def main():
    """组织本文件执行流程：编码 D4 回放的空间视觉网格并拟合训练集 PCA，缓存当前模型复用的空间特征。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["encode", "pca"], required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    stage_encode(dev) if a.stage == "encode" else stage_pca(dev)


if __name__ == "__main__":
    main()
