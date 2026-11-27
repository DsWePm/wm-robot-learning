"""分析历史意图动作是否存在多种合理模式，对比简单回归与多峰输出的拟合表现。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/measure_action_modes.py

做法（判定规则在看结果之前定好，写在 logbook）：
  输入两种：obs = 当前画面池化特征 512 + 状态 8；obs+prev = 再加上一步的动作 7（WM 的意图头能看到过去的动作，更接近它的处境）。
  目标：动作前 6 维（连续的末端增量，按训练集标准化）；夹爪是 ±1 开关，单独统计“切换”的步数。
  三个同样大小的网络（MLP 256-256，与 BC 相同）：
     reg  均方误差回归（只给一个“平均”动作）；
     k1   单个高斯（均值 + 每维方差），用负对数似然训练；
     k5   5 个高斯的混合（混合密度网络，能表示几种做法）。
  在验证示教上看：
     ① 负对数似然 k5 比 k1 低多少（低得多 → 分布形状比单峰复杂；但重尾、方差随局面变化也会让它变低，不能单独作证据）；
     ② “分开的两峰”比例：k5 里存在两个权重都 ≥ 0.2、且分离度 D ≥ 2 的分量的验证样本占比。
        D = √2·‖(μ1 − μ2) / √(σ1² + σ2²)‖（Ashman D 的对角多维版；一维时 D > 2 是常用的“干净分开”标准）；
     ③ 用 k5 权重最大的那个峰当预测，误差是否明显小于 reg 的平均预测（真多峰时平均会落在两峰之间，误差更大）。
  判定：输入 obs+prev 下，② ≥ 10% 且 ③ 峰预测误差比平均预测低 ≥ 10% → 多峰；否则单峰（意图头用均方误差）。
  3 个种子；每 200 步在验证集上评估一次，取验证负对数似然（reg 取验证均方误差）最好的那一次。
输出：learning/reports/wm-v1/action_modes.json。"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/home/denni/Job/learning/src")
import data_windows as dw

ROOT = Path("/home/denni/Job")
FEAT = ROOT / "wm-robot-lab/data/features"
REP = ROOT / "learning/reports/wm-v1"
K, NC, STEPS, BS, LR = 5, 6, 4000, 256, 3e-4


def build(table, eps):
    """从训练示教构建观测、历史动作和当前动作标签，供多峰性对照使用。"""
    X, Xp, Y, G, near = [], [], [], [], []
    for e in eps:
        r0, L = table.first_row[e], table.length[e]
        z = np.load(FEAT / f"image_ep{e:04d}.npz")["features"]
        assert z.shape == (L, 512)
        s, a = table.state[r0:r0 + L], table.action[r0:r0 + L]
        prev = np.vstack([np.zeros((1, 7)), a[:-1]])
        X.append(np.hstack([z, s])); Xp.append(prev); Y.append(a[:, :NC]); G.append(a[:, 6])
        closes = np.where((a[:-1, 6] < 0) & (a[1:, 6] > 0))[0]
        g = closes[0] + 1 if len(closes) else -100
        near.append(np.abs(np.arange(L) - g) <= 10)                           # 抓取（第一次闭合）前后 10 步
    return np.vstack(X), np.vstack(Xp), np.vstack(Y), np.concatenate(G), np.concatenate(near)


class Net(nn.Module):
    def __init__(self, d_in, mode):
        """按回归或混合分布模式构建历史动作预测网络。"""
        super().__init__()
        self.mode = mode
        out = NC if mode == "reg" else (1 if mode == "k1" else K) * (1 + 2 * NC)
        self.f = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, out))

    def forward(self, x):
        """输出动作回归值，或混合高斯的权重、均值和尺度。"""
        o = self.f(x)
        if self.mode == "reg":
            return o
        k = 1 if self.mode == "k1" else K
        logit, mu, ls = o[:, :k], o[:, k:k + k * NC].view(-1, k, NC), o[:, k + k * NC:].view(-1, k, NC).clamp(-7, 3)
        return torch.log_softmax(logit, -1), mu, ls


def nll(out, y):
    """计算混合高斯对真实动作的负对数似然。"""
    logw, mu, ls = out
    lp = -0.5 * (((y[:, None] - mu) / ls.exp()) ** 2 + 2 * ls + math.log(2 * math.pi)).sum(-1)    # (B,k)
    return -(torch.logsumexp(logw + lp, -1))


def train(mode, X, Y, Xv, Yv, seed, dev):
    """固定种子训练一种动作输出方式，并返回验证指标及分布参数。"""
    torch.manual_seed(seed)
    net = Net(X.shape[1], mode).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state = float("inf"), None
    for it in range(1, STEPS + 1):
        idx = torch.randint(0, len(X), (BS,), generator=g)
        out = net(X[idx])
        loss = ((out - Y[idx]) ** 2).mean() if mode == "reg" else nll(out, Y[idx]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 200 == 0:
            net.eval()
            with torch.no_grad():
                o = net(Xv)
                v = float(((o - Yv) ** 2).mean()) if mode == "reg" else float(nll(o, Yv).mean())
            net.train()
            if v < best:
                best, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state); net.eval()
    return net, best


def separated(logw, mu, ls, wmin=0.2, dmin=2.0):
    """检查混合分量的距离相对方差是否足够分离，避免把重叠成分当成多峰。"""
    w, var = logw.exp(), (2 * ls).exp()
    B = w.shape[0]
    flag = torch.zeros(B, dtype=torch.bool, device=w.device)
    dmax = torch.zeros(B, device=w.device)
    for i in range(K):
        for j in range(i + 1, K):
            d = math.sqrt(2) * ((mu[:, i] - mu[:, j]) / (var[:, i] + var[:, j]).sqrt()).norm(dim=-1)
            ok = (w[:, i] >= wmin) & (w[:, j] >= wmin)
            flag |= ok & (d >= dmin)
            dmax = torch.where(ok, torch.maximum(dmax, d), dmax)
    return flag, dmax


def main():
    """组织本文件执行流程：分析历史意图动作是否存在多种合理模式，对比简单回归与多峰输出的拟合表现。"""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    table = dw.load_table()
    sp = json.loads((ROOT / "learning/data/manifests/splits.json").read_text(encoding="utf-8"))["tasks"]
    tr = sorted(e for t in sp.values() for e in t["train"])
    va = sorted(e for t in sp.values() for e in t["val"])
    Xo, Xp, Y, G, _ = build(table, tr)
    Xov, Xpv, Yv, Gv, near_v = build(table, va)
    res = {"n_train": len(Y), "n_val": len(Yv),
           "gripper_switch_frac_val": round(float((Gv[1:] != Gv[:-1]).mean()), 4)}
    ym, ys = Y.mean(0), Y.std(0) + 1e-6
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    for name, (A, Av) in {"obs": (Xo, Xov), "obs+prev": (np.hstack([Xo, Xp]), np.hstack([Xov, Xpv]))}.items():
        xm, xs = A.mean(0), A.std(0) + 1e-6
        x, xv, y, yv = T((A - xm) / xs), T((Av - xm) / xs), T((Y - ym) / ys), T((Yv - ym) / ys)
        per_seed = []
        for seed in (0, 1, 2):
            reg, mse_reg = train("reg", x, y, xv, yv, seed, dev)
            k1, nll1 = train("k1", x, y, xv, yv, seed, dev)
            k5, nll5 = train("k5", x, y, xv, yv, seed, dev)
            with torch.no_grad():
                logw, mu, ls = k5(xv)
                flag, dmax = separated(logw, mu, ls)
                top = mu[torch.arange(len(yv)), logw.argmax(-1)]
                mix_mean = (logw.exp()[..., None] * mu).sum(1)
                nv = torch.tensor(near_v, device=dev)
                per_seed.append({
                    "seed": seed, "val_mse_reg": round(mse_reg, 4), "val_nll_k1": round(nll1, 3), "val_nll_k5": round(nll5, 3),
                    "sep_frac": round(float(flag.float().mean()), 4),
                    "sep_frac_near_grasp": round(float(flag[nv].float().mean()), 4),
                    "sep_frac_elsewhere": round(float(flag[~nv].float().mean()), 4),
                    "mse_top_mode": round(float(((top - yv) ** 2).mean()), 4),
                    "mse_mix_mean": round(float(((mix_mean - yv) ** 2).mean()), 4),
                    "top_weight_median": round(float(logw.exp().max(-1).values.median()), 3)})
            print(name, per_seed[-1], flush=True)
        agg = {k: round(float(np.mean([p[k] for p in per_seed])), 4) for k in per_seed[0] if k != "seed"}
        agg["top_mode_vs_reg_mse_change"] = round(agg["mse_top_mode"] / agg["val_mse_reg"] - 1, 3)
        agg["verdict_multimodal"] = bool(agg["sep_frac"] >= 0.10 and agg["top_mode_vs_reg_mse_change"] <= -0.10)
        res[name] = {"per_seed": per_seed, "mean": agg}
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "action_modes.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: (v["mean"] if isinstance(v, dict) else v) for k, v in res.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
