"""对比冻结与微调 ResNet18 最后一个残差块的历史 BC 和位置读出结果。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/run_finetune_layer4.py

做法：
  1. 缓存 layer3 的输出（128 输入 → 256×8×8），float16，存到 wm-robot-lab/data/features_layer3/（被 .gitignore 排除）。
     conv1–layer3 永远冻结，所以它们的输出可以预先算好；训练时只跑 layer4 + 头——这是"缓存冻结部分"的技巧。
  2. 一致性核对：冻结的 layer4 作用在缓存的 layer3 上，应当重现 run_spatial_bc.py 缓存的空间特征（差异只来自 float16）。
  3. 四个变体，都用 1×1 卷积空间头（512→32）+ MLP 256-256-7，500 次更新、batch 256、每 50 次评估，种子 7、8、9：
       frozen        layer4 冻结（= spatial-bc 的 conv1x1，作为对照）
       ft_lowlr      layer4 可训练，学习率 3e-5（头 3e-4，即主干是头的十分之一）；BN 固定在 eval 模式
       ft_samelr     layer4 可训练，学习率与头相同 3e-4（反面对照：主干学习率太大）
       ft_lowlr_shift 同 ft_lowlr，另在 layer3 特征图上做随机平移 ±1 格（特征层面的增强，不是图像增强）
  4. 用种子 7 的模型，把物体位置探针的图片也过一遍（layer3 → 该模型的 layer4），用同样的岭回归探针读碗的位置，
     看微调后的特征里位置信息是变多还是变少。
输出：learning/reports/finetune-layer4/（metrics.json、val_curves.csv）。只是离线验证损失，不代表闭环成功率。"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/home/denni/Job/learning/src")
sys.path.insert(0, "/home/denni/Job/learning/scripts")
import bc_policy as bp
import data_windows as dw
import encode_features as ef
import probe_object_position as pop

ROOT = Path("/home/denni/Job")
L3_DIR = ROOT / "wm-robot-lab/data/features_layer3"
SP_DIR = ROOT / "wm-robot-lab/data/features_spatial"
PROBE_NPZ = ROOT / "wm-robot-lab/outputs/object-probe/probe_data_n1500_seed7.npz"
REP = ROOT / "learning/reports/finetune-layer4"
CAM, C, G = "image", 512, 4
C3, G3 = 256, 8


def stem(net):
    """conv1 … layer3：永远冻结的部分。"""
    return nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)


@torch.no_grad()
def layer3_of(frames_uint8, st, device, bs=64):
    """只计算冻结 ResNet18 的前三组残差块，并按输入顺序返回缓存特征。"""
    out = []
    for i in range(0, len(frames_uint8), bs):
        out.append(st(ef.preprocess(frames_uint8[i:i + bs], ef.DEFAULT_SIZE).to(device)).half().cpu())
    return torch.cat(out)


def cache_layer3(episodes, st, device):
    """为已有训练与验证示教缓存第三组残差块的输出。"""
    L3_DIR.mkdir(parents=True, exist_ok=True)
    n, t0 = 0, time.perf_counter()
    for e in episodes:
        out = L3_DIR / f"{CAM}_ep{e:04d}.npy"
        if out.exists():
            continue
        frames = ef.decode_episode(e, CAM)
        z = layer3_of(frames, st, device).numpy()
        assert z.shape == (frames.shape[0], C3, G3, G3) and np.isfinite(z).all()
        np.save(out, z)
        n += frames.shape[0]
    return n, time.perf_counter() - t0


class FTPolicy(nn.Module):
    """layer3 特征 → layer4（可冻结或可训练）→ 按通道标准化 → 1×1 卷积 512→32 → ReLU → 展平 + 状态 → MLP。"""

    def __init__(self, layer4, ch_mean, ch_std, state_dim=8, k=32):
        """组装可选微调的最后残差块、空间压缩层和 BC 动作网络。"""
        super().__init__()
        self.layer4 = layer4
        self.register_buffer("ch_mean", torch.as_tensor(ch_mean, dtype=torch.float32).view(1, C, 1, 1))
        self.register_buffer("ch_std", torch.as_tensor(ch_std, dtype=torch.float32).view(1, C, 1, 1))
        self.reduce = nn.Conv2d(C, k, 1)
        self.mlp = bp.BCPolicy(k * G * G + state_dim)

    def spatial(self, l3):
        """从缓存中间特征计算最后残差块的空间网格。"""
        return self.layer4(l3)                                   # (B,512,4,4)，未标准化

    def forward(self, l3, s_norm):
        """标准化空间网格后压缩并拼接机械臂状态，输出动作。"""
        f = (self.spatial(l3) - self.ch_mean) / self.ch_std
        return self.mlp(torch.cat([torch.relu(self.reduce(f)).flatten(1), s_norm], 1))


def random_shift(x, pad=1):
    """特征图随机平移：四周补边（复制边缘）后随机裁回原尺寸，每个样本独立。"""
    n, c, h, w = x.shape
    xp = nn.functional.pad(x, (pad,) * 4, mode="replicate")
    oy = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    ox = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    out = torch.empty_like(x)
    for dy in range(2 * pad + 1):
        for dx in range(2 * pad + 1):
            m = (oy == dy) & (ox == dx)
            out[m] = xp[m, :, dy:dy + h, dx:dx + w]
    return out


def run(variant, base_layer4, chm, chs, L3tr, Str, Ytr, L3va, Sva, Yva, seed, device, updates, eval_every=50, bs=256):
    """在相同历史 BC 配置下训练冻结或微调变体并记录验证表现。"""
    torch.manual_seed(seed)
    l4 = copy.deepcopy(base_layer4)
    train_l4 = variant != "frozen"
    for p in l4.parameters():
        p.requires_grad_(train_l4)
    model = FTPolicy(l4, chm, chs).to(device)
    head = [p for n, p in model.named_parameters() if not n.startswith("layer4.")]
    groups = [{"params": head, "lr": 3e-4}]
    if train_l4:
        groups.append({"params": list(model.layer4.parameters()), "lr": 3e-4 if variant == "ft_samelr" else 3e-5})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)

    def set_mode():
        """设置训练模式，同时固定视觉残差块中的批归一化统计。"""
        model.train()
        model.layer4.eval()                                      # BN 固定用预训练的统计量（批内统计会被单一场景带偏）

    def val():
        """关闭梯度评估验证动作损失，按样本数累计。"""
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for i in range(0, len(L3va), 512):
                loss, _ = bp.bc_loss(model(L3va[i:i + 512].float(), Sva[i:i + 512]), Yva[i:i + 512])
                tot += float(loss) * len(L3va[i:i + 512])
        set_mode()
        return tot / len(L3va)

    set_mode()
    curve, step, perm, pos, t0 = [(0, val())], 0, torch.randperm(len(L3tr), generator=g), 0, time.perf_counter()
    while step < updates:
        if pos >= len(perm):
            perm, pos = torch.randperm(len(L3tr), generator=g), 0
        idx = perm[pos:pos + bs].to(device)
        pos += bs
        x = L3tr[idx].float()
        if variant == "ft_lowlr_shift":
            x = random_shift(x)
        loss, _ = bp.bc_loss(model(x, Str[idx]), Ytr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % eval_every == 0:
            curve.append((step, val()))
    drift = float(sum((a - b).pow(2).sum() for a, b in zip(model.layer4.state_dict().values(), base_layer4.to(device).state_dict().values())
                      if a.dtype.is_floating_point) ** 0.5)
    return model, curve, float(loss.detach()), time.perf_counter() - t0, drift


def main():
    """组织本文件执行流程：对比冻结与微调 ResNet18 最后一个残差块的历史 BC 和位置读出结果。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="7,8,9")
    ap.add_argument("--updates", type=int, default=500)
    a = ap.parse_args()
    dev = "cuda"
    REP.mkdir(parents=True, exist_ok=True)
    net = ef.build_visual_encoder().to(dev)
    st = stem(net).eval()
    splits = json.loads((ROOT / "learning/data/manifests/splits.json").read_text(encoding="utf-8"))["tasks"]
    parts = {k: sorted(e for t in splits.values() for e in t[k]) for k in ("train", "val")}   # 测试分区不加载
    n_new, sec = cache_layer3(parts["train"] + parts["val"], st, dev)
    print(f"layer3 缓存：新编码 {n_new} 帧，用时 {sec:.0f}s")

    table = dw.load_table()

    def load(eps, d, suffix):
        """合并指定回合集合的缓存特征，保持回合和帧顺序。"""
        return np.concatenate([np.load(d / f"{CAM}_ep{e:04d}{suffix}")["features"] if suffix == ".npz" else np.load(d / f"{CAM}_ep{e:04d}{suffix}") for e in eps])

    rows = {k: np.concatenate([np.arange(table.first_row[e], table.first_row[e] + table.length[e]) for e in parts[k]]) for k in parts}
    L3 = {k: torch.as_tensor(load(parts[k], L3_DIR, ".npy")).to(dev) for k in parts}             # float16 放在显存里（约 270 MB）
    for k in parts:
        assert len(L3[k]) == len(rows[k])

    # 一致性核对：冻结 layer4(缓存的 layer3) ≈ spatial-bc 缓存的空间特征
    base_l4 = copy.deepcopy(net.layer4).eval()
    with torch.no_grad():
        sp_re = torch.cat([base_l4(L3["val"][i:i + 512].float()) for i in range(0, len(L3["val"]), 512)]).flatten(1).cpu().numpy()
    sp_cached = load(parts["val"], SP_DIR, ".npz").astype(np.float32)
    rel = float(np.abs(sp_re - sp_cached).max() / np.abs(sp_cached).max())
    print(f"一致性核对：冻结 layer4 重算的空间特征 vs 缓存，最大相对差 {rel:.2e}")
    assert rel < 1e-2

    # 按通道标准化的统计量（只用训练集、冻结 layer4 的输出），之后固定不变
    with torch.no_grad():
        sp_tr = torch.cat([base_l4(L3["train"][i:i + 512].float()) for i in range(0, len(L3["train"]), 512)])
    chm, chs = sp_tr.mean((0, 2, 3)).cpu().numpy(), sp_tr.std((0, 2, 3)).cpu().numpy() + 1e-6
    del sp_tr
    ts = json.loads((ROOT / "learning/data/manifests/train_stats.json").read_text(encoding="utf-8"))
    norm = bp.Normalizer.from_train_stats([], [], ts["state"]["mean"], ts["state"]["std"], ts["action"]["mean"], ts["action"]["std"], 1e-6)
    Sn = {k: norm.norm_obs(torch.as_tensor(table.state[rows[k]], dtype=torch.float32)).to(dev) for k in parts}
    Yn = {k: norm.norm_action(torch.as_tensor(table.action[rows[k]], dtype=torch.float32)).to(dev) for k in parts}

    # 探针数据：同一批 1097 张平放的碗图片
    d = np.load(PROBE_NPZ)
    keep = (d["pos"][:, 2] >= pop.Z_OK[0]) & (d["pos"][:, 2] <= pop.Z_OK[1])
    pimgs, ppos = d["imgs"][keep], d["pos"][keep]
    pl3 = layer3_of(torch.as_tensor(pimgs).permute(0, 3, 1, 2), st, dev).to(dev)
    pperm = np.random.default_rng(7).permutation(len(ppos))
    pte, ptr = pperm[: len(ppos) // 5], pperm[len(ppos) // 5:]
    lams = [float(x) for x in np.logspace(-2, 5, 15)]

    def probe_with(l4):
        """探针按通道标准化：先按通道减均值、除标准差（统计量只用探针训练集），这样 pop.probe 内部再按维标准化时，
        训练集恒为 0 的维度不会因为 float16 的微小数值差而在测试集被放大（与 spatial-bc 踩到的是同一个坑）。"""
        with torch.no_grad():
            F = torch.cat([l4(pl3[i:i + 256].float()) for i in range(0, len(pl3), 256)]).cpu().numpy().astype(np.float64)
        m, sd = F[ptr].mean((0, 2, 3)), F[ptr].std((0, 2, 3)) + 1e-6
        F = ((F - m[None, :, None, None]) / sd[None, :, None, None]).reshape(len(F), -1)
        lam, e, _ = pop.probe(F, ppos, ptr, pte, lams, per_dim_scale=False)
        s = pop.summarize(e, ppos[pte])
        return {"lambda": lam, "planar_err_cm_median": s["planar_err_cm_median"], "planar_err_cm_mean": s["planar_err_cm_mean"],
                "frac_planar_err_below_3cm": s["frac_planar_err_below_3cm"], "r2_xy": s["r2_xyz"][:2]}

    res, csv = {"n_train_frames": len(rows["train"]), "n_val_frames": len(rows["val"]), "layer4_params": sum(p.numel() for p in base_l4.parameters()),
                "consistency_rel_diff": rel, "probe_frozen_spatial": probe_with(base_l4), "variants": {}}, []
    print("探针（冻结 layer4，应与 object-probe 的空间特征一致）：", res["probe_frozen_spatial"])
    torch.cuda.reset_peak_memory_stats()
    for v in ("frozen", "ft_lowlr", "ft_samelr", "ft_lowlr_shift"):
        bests, plats, drifts = [], [], []
        for s in [int(x) for x in a.seeds.split(",")]:
            model, curve, last, secs, drift = run(v, base_l4, chm, chs, L3["train"], Sn["train"], Yn["train"], L3["val"], Sn["val"], Yn["val"], s, dev, a.updates)
            best = min(curve[1:], key=lambda c: c[1])
            plat = float(np.mean([l for stp, l in curve if 300 <= stp <= 500]))
            bests.append(best[1]); plats.append(plat); drifts.append(drift)
            csv += [f"{v},{s},{stp},{l:.5f}" for stp, l in curve]
            print(f"  {v:15s} 种子 {s}: best {best[1]:.4f}（第 {best[0]} 步），300–500 平均 {plat:.4f}，最后训练 batch {last:.4f}，layer4 权重移动 {drift:.3f}，{secs:.1f}s")
            if s == 7:
                pr = probe_with(model.layer4.eval())
                print(f"      种子 7 的 layer4 做探针：{pr}")
        res["variants"][v] = {"best_val": [round(b, 4) for b in bests], "plateau_val_300_500": [round(p, 4) for p in plats],
                              "best_mean": round(float(np.mean(bests)), 4), "best_std": round(float(np.std(bests)), 4),
                              "plateau_mean": round(float(np.mean(plats)), 4), "plateau_std": round(float(np.std(plats)), 4),
                              "layer4_weight_drift_l2": [round(x, 3) for x in drifts], "probe_seed7": pr}
    res["peak_vram_mb_training"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    for v, r in res["variants"].items():
        print(f"{v:15s} best {r['best_mean']:.4f}±{r['best_std']:.4f}  平台 {r['plateau_mean']:.4f}±{r['plateau_std']:.4f}  探针中位 {r['probe_seed7']['planar_err_cm_median']}cm")
    print("训练阶段峰值显存", res["peak_vram_mb_training"], "MB")
    (REP / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (REP / "val_curves.csv").write_text("variant,seed,step,val_loss\n" + "\n".join(csv) + "\n", encoding="utf-8")
    print("已写出", REP)


if __name__ == "__main__":
    main()
