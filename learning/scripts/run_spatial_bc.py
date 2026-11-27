"""复现池化视觉向量与空间视觉网格的历史 BC 对照，检查保留位置结构的效果。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/run_spatial_bc.py

做法：
  1. 把训练与验证分区（测试分区不碰）的第三人称相机帧，用与缓存特征完全相同的冻结 ResNet18 和预处理重新编码，
     但去掉全局平均池化，得到 (L, 512, 4, 4)；以 float16 缓存到 wm-robot-lab/data/features_spatial/（被 .gitignore 排除）。
  2. 一致性核对：把空间特征在 4×4 上取平均，应当等于已缓存的池化特征（池化就是取平均）。
  3. 标准化：池化特征按每一维；空间特征按通道（见 main 里的注释：按每一维会出事，flat_perdim 保留作反面对照）。
  4. 三种输入、同样的训练预算（d3-h4 的设置：AdamW lr 3e-4、batch 256、500 次更新、每 50 次评估），3 个种子：
       pooled     池化 512 + 状态 8 → MLP 256-256-7（就是 d3-h4 的基线）
       flat       空间 8192 展平 + 状态 → 同样的 MLP（第一层参数多 16 倍）
       conv1x1    空间特征先过一个可学习的 1×1 卷积把 512 通道压到 32，再展平（32×16=512）+ 状态 → 同样的 MLP
                  （1×1 卷积 = 每个格子共享的线性层，保留"哪个格子"的位置信息，参数很少）
  5. 每个变体记录最好的验证损失与第 300–500 步的平均验证损失（d3-h4 发现 best 的选择有噪声，后者更稳）。
输出：learning/reports/spatial-bc/（metrics.json、val_curves.csv）。只是离线验证损失，不代表闭环成功率。"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/home/denni/Job/learning/src")
import bc_policy as bp
import data_windows as dw
import encode_features as ef
import prediction_baselines as pb

ROOT = Path("/home/denni/Job")
SP_DIR = ROOT / "wm-robot-lab/data/features_spatial"
REP = ROOT / "learning/reports/spatial-bc"
CAM = "image"
C, G = 512, 4                     # 通道数、格子边长（128 输入经过 32 倍下采样 → 4×4）


def cache_spatial(episodes, device):
    """编码并缓存空间特征；已存在的文件跳过。返回新编码的帧数与用时。"""
    SP_DIR.mkdir(parents=True, exist_ok=True)
    net = ef.build_visual_encoder()
    net.avgpool = nn.Identity()                                   # 去掉池化：输出 512×4×4 展平成 8192（顺序为 通道×行×列）
    n, t0 = 0, time.perf_counter()
    for e in episodes:
        out = SP_DIR / f"{CAM}_ep{e:04d}.npz"
        if out.exists():
            continue
        frames = ef.decode_episode(e, CAM)
        z = ef.encode_frames(net, frames, ef.DEFAULT_SIZE, 64, device).numpy()
        assert z.shape == (frames.shape[0], C * G * G) and np.isfinite(z).all()
        np.savez(out, features=z.astype(np.float16), episode_index=e)
        n += frames.shape[0]
    return n, time.perf_counter() - t0


def load_spatial(table, episodes):
    """按示教表行号加载空间特征，仅填指定分区的回合。"""
    rows = np.full((len(table.episode), C * G * G), np.nan, dtype=np.float32)
    for e in episodes:
        z = np.load(SP_DIR / f"{CAM}_ep{e:04d}.npz")["features"].astype(np.float32)
        assert z.shape[0] == table.length[e]
        rows[table.first_row[e]: table.first_row[e] + table.length[e]] = z
    return rows


class Conv1x1Policy(nn.Module):
    """空间特征 (B,512,4,4) → 1×1 卷积压到 k 通道 → ReLU → 展平 (B,16k) 与状态拼接 → 与基线相同的 MLP。"""

    def __init__(self, k=32, state_dim=8):
        """构造逐格子共享的通道压缩层和拼接机械臂状态的动作网络。"""
        super().__init__()
        self.reduce = nn.Conv2d(C, k, kernel_size=1)
        self.mlp = bp.BCPolicy(k * G * G + state_dim)

    def forward(self, obs):
        """把展平的空间网格还原为二维格子，经通道压缩后输出动作。"""
        sp, s = obs[:, :C * G * G].view(-1, C, G, G), obs[:, C * G * G:]
        return self.mlp(torch.cat([torch.relu(self.reduce(sp)).flatten(1), s], 1))


def run(variant, X, Y, Xv, Yv, seed, device, updates=500, eval_every=50, bs=256):
    """固定种子运行池化或空间输入的历史 BC 对照。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = (Conv1x1Policy() if variant == "conv1x1" else bp.BCPolicy(X.shape[1])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    Xd, Yd, Xvd, Yvd = X.to(device), Y.to(device), Xv.to(device), Yv.to(device)
    curve, step, perm, pos = [], 0, torch.randperm(len(X), generator=g), 0

    def val():
        """在评估模式下计算完整验证集的加权动作误差。"""
        model.eval()
        with torch.no_grad():
            tot = 0.0
            for i in range(0, len(Xvd), 1024):
                loss, _ = bp.bc_loss(model(Xvd[i:i + 1024]), Yvd[i:i + 1024])
                tot += float(loss) * len(Xvd[i:i + 1024])
        model.train()
        return tot / len(Xvd)

    curve.append((0, val()))
    best = (float("inf"), 0, None)                                # 按验证损失保留最好的权重（供闭环评估用）
    while step < updates:
        if pos >= len(perm):
            perm, pos = torch.randperm(len(X), generator=g), 0
        idx = perm[pos:pos + bs].to(device)
        pos += bs
        loss, _ = bp.bc_loss(model(Xd[idx]), Yd[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % eval_every == 0:
            curve.append((step, val()))
            if curve[-1][1] < best[0]:
                best = (curve[-1][1], step, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    n_params = sum(p.numel() for p in model.parameters())
    return curve, n_params, float(loss.detach()), best


def main():
    """组织本文件执行流程：复现池化视觉向量与空间视觉网格的历史 BC 对照，检查保留位置结构的效果。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="7,8,9")
    ap.add_argument("--updates", type=int, default=500)
    ap.add_argument("--variants", default="pooled,flat_perdim,flat,conv1x1")
    ap.add_argument("--save-dir", default="", help="给出时：把每个 (变体, 种子) 验证损失最好的权重和标准化参数存到这里，指标也写到这里（不覆盖 spatial-bc 报告）")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    REP.mkdir(parents=True, exist_ok=True)
    splits = json.loads((ROOT / "learning/data/manifests/splits.json").read_text(encoding="utf-8"))["tasks"]
    parts = {k: sorted(e for t in splits.values() for e in t[k]) for k in ("train", "val")}   # 测试分区不加载
    used = parts["train"] + parts["val"]

    n_new, sec = cache_spatial(used, dev)
    print(f"空间特征：新编码 {n_new} 帧，用时 {sec:.0f}s；缓存在 {SP_DIR}")

    table = dw.load_table()
    S = load_spatial(table, used)
    P = pb.load_feature_rows(table, CAM, used, ROOT / "wm-robot-lab/data/features").astype(np.float32)
    tr = np.where(np.isin(table.episode, parts["train"]))[0]
    va = np.where(np.isin(table.episode, parts["val"]))[0]

    # 一致性核对：空间特征在 4×4 上取平均 == 缓存的池化特征（差异只来自 float16 存储）
    pooled_from_sp = S[np.r_[tr, va]].reshape(-1, C, G * G).mean(2)
    diff = float(np.abs(pooled_from_sp - P[np.r_[tr, va]]).max())
    rel = diff / float(np.abs(P[np.r_[tr, va]]).max())
    print(f"一致性核对：空间特征取平均与池化缓存的最大差 {diff:.2e}（相对 {rel:.2e}）")
    assert rel < 5e-3, "空间特征与池化缓存对不上：编码或帧对齐有问题"

    ts = json.loads((ROOT / "learning/data/manifests/train_stats.json").read_text(encoding="utf-8"))
    state, action = table.state.astype(np.float32), table.action.astype(np.float32)

    # 坑（第一次运行踩到）：空间特征是 ReLU 之后的值，有些"通道×格子"在训练集里几乎恒为 0（标准差≈0），
    # 按每一维标准化时除以 (≈0 + 1e-6)，验证集里只要出现一点非零值就被放大上百万倍，验证损失变成几千。
    # 修法：空间特征按"通道"统计均值和标准差（同一通道的 16 个格子共享），这也是卷积特征常用的做法（BatchNorm 就是按通道）。
    sd_dim = S[tr].std(0)
    res_dims = {"spatial_dims_train_std_below_1e-3": int((sd_dim < 1e-3).sum()), "spatial_dims_train_std_zero": int((sd_dim == 0).sum()),
                "pooled_dims_train_std_below_1e-3": int((P[tr].std(0) < 1e-3).sum())}
    print("训练集里标准差很小的维度：", res_dims)

    norms = {}

    def make(Z, name, per_channel=False):
        """根据当前变体建立训练统计量、标准化观测和匹配的策略网络。"""
        if per_channel:
            zc = Z[tr].reshape(-1, C, G * G)
            z_mean, z_std = np.repeat(zc.mean((0, 2)), G * G), np.repeat(zc.std((0, 2)), G * G)   # 展平顺序是 通道×格子，所以每个通道重复 16 次
        else:
            z_mean, z_std = Z[tr].mean(0), Z[tr].std(0)
        norm = bp.Normalizer.from_train_stats(z_mean, z_std, ts["state"]["mean"], ts["state"]["std"],
                                              ts["action"]["mean"], ts["action"]["std"], 1e-6)       # 统计量只用训练集
        norms[name] = norm
        f = lambda r: (norm.norm_obs(torch.as_tensor(np.concatenate([Z[r], state[r]], 1))),
                       norm.norm_action(torch.as_tensor(action[r])))
        return (*f(tr), *f(va))

    data = {"pooled": make(P, "pooled"), "flat_perdim": make(S, "flat_perdim"), "flat": make(S, "flat", per_channel=True)}
    data["conv1x1"] = data["flat"]                                # 同样的标准化后的空间输入，只是模型不同
    norms["conv1x1"] = norms["flat"]
    res, rows = {"n_train_frames": len(tr), "n_val_frames": len(va), "pool_consistency_max_abs_diff": diff, **res_dims, "variants": {}}, []
    for v in a.variants.split(","):
        bests, plateaus = [], []
        for s in [int(x) for x in a.seeds.split(",")]:
            t0 = time.perf_counter()
            curve, n_params, last_train, best_ck = run(v, *data[v], s, dev, a.updates)
            if a.save_dir:
                Path(a.save_dir).mkdir(parents=True, exist_ok=True)
                torch.save({"variant": v, "seed": s, "best_val": best_ck[0], "best_step": best_ck[1], "state_dict": best_ck[2],
                            "normalizer": norms[v].state_dict(), "per_channel_norm": v in ("flat", "conv1x1"), "updates": a.updates},
                           Path(a.save_dir) / f"{v}_seed{s}.pt")
            vals = dict(curve)
            best = min(curve[1:], key=lambda c: c[1])
            plateau = float(np.mean([l for st, l in curve if 300 <= st <= 500]))
            bests.append(best[1]); plateaus.append(plateau)
            rows += [{"variant": v, "seed": s, "step": st, "val_loss": round(l, 5)} for st, l in curve]
            print(f"  {v:8s} 种子 {s}: 参数 {n_params}，best {best[1]:.4f}（第 {best[0]} 步），300–500 步平均 {plateau:.4f}，"
                  f"最后一个训练 batch 损失 {last_train:.4f}，用时 {time.perf_counter() - t0:.1f}s")
        res["variants"][v] = {"n_params": n_params, "best_val": [round(b, 4) for b in bests], "plateau_val_300_500": [round(p, 4) for p in plateaus],
                              "best_mean": round(float(np.mean(bests)), 4), "best_std": round(float(np.std(bests)), 4),
                              "plateau_mean": round(float(np.mean(plateaus)), 4), "plateau_std": round(float(np.std(plateaus)), 4)}
    for v, r in res["variants"].items():
        print(f"{v:8s} best {r['best_mean']:.4f}±{r['best_std']:.4f}   300–500 步平均 {r['plateau_mean']:.4f}±{r['plateau_std']:.4f}   参数 {r['n_params']}")
    if dev == "cuda":
        res["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    out = Path(a.save_dir) if a.save_dir else REP                 # 指定 --save-dir 时不覆盖 spatial-bc 的报告
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "val_curves.csv", "w", encoding="utf-8") as f:
        f.write("variant,seed,step,val_loss\n" + "".join(f"{r['variant']},{r['seed']},{r['step']},{r['val_loss']}\n" for r in rows))
    print("已写出", out)


if __name__ == "__main__":
    main()
