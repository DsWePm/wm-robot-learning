"""D2 教学演示：用真实示教数据（task_index 34、38）演示数据读取、对齐、划分、窗口、标准化、基线与冻结编码器。

    bash scripts/run.sh python /mnt/e/Research/Job/learning/scripts/d2_teaching_demo.py
只读 data/ 的 parquet（已下载）和 outputs/d1h6 的预览图；不写任何文件。
"""
from pathlib import Path

import numpy as np
import pandas as pd

np.set_printoptions(precision=3, suppress=True, linewidth=150)
D = Path("/mnt/e/Research/Job/wm-robot-lab/data/libero_demonstrations/lerobot_libero")
TASKS = {34: "碗在盘子与小碟之间", 38: "碗在桌子中央"}

fr = pd.concat([pd.read_parquet(p) for p in sorted((D / "data").rglob("*.parquet"))], ignore_index=True)
fr = fr[fr.task_index.isin(TASKS)].sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
S = np.stack(fr["observation.state"].to_numpy()).astype(np.float64)
A = np.stack(fr["action"].to_numpy()).astype(np.float64)
EP = fr["episode_index"].to_numpy()
TK = fr["task_index"].to_numpy()

print("=" * 20, "1. 读取与形状")
print("表的列与类型:\n", fr.dtypes.to_string())
print("一行里 observation.state 的 python 类型:", type(fr['observation.state'].iloc[0]), " 内容形状:", np.asarray(fr['observation.state'].iloc[0]).shape)
print(f"两个任务合计 {len(fr)} 帧、{len(set(EP))} 个 episode；S 形状 {S.shape}，A 形状 {A.shape}")

print("\n" + "=" * 20, "2. 时间对齐：动作 a_t 对应 s_t→s_{t+1} 还是 s_{t-1}→s_t")
same_next = EP[1:] == EP[:-1]
dS_fwd = (S[1:] - S[:-1])[same_next]           # s_{t+1}-s_t，配 a_t
a_fwd = A[:-1][same_next]
dS_bwd = (S[1:] - S[:-1])[same_next]           # 同一个差分，配 a_{t+1}（即"上一步的动作"）
a_bwd = A[1:][same_next]


def corr_block(a, ds):
    return np.array([[np.corrcoef(a[:, i], ds[:, j])[0, 1] for j in range(3)] for i in range(3)])


print("动作前3维(行) × 末端位置变化(列) 的相关，动作 a_t 配 s_{t+1}-s_t：\n", corr_block(a_fwd, dS_fwd[:, :3]))
print("动作前3维(行) × 末端位置变化(列) 的相关，动作 a_{t+1} 配 s_{t+1}-s_t：\n", corr_block(a_bwd, dS_fwd[:, :3]))

print("\n夹爪：动作最后一维的取值计数", dict(zip(*np.unique(A[:, 6], return_counts=True))))
width = S[:, 6] - S[:, 7]
print(f"夹爪开度(state第7维-第8维)：动作=-1 时均值 {width[A[:, 6] == -1].mean():.4f}；动作=+1 时均值 {width[A[:, 6] == 1].mean():.4f}")

print("\n" + "=" * 20, "3. 为什么要按 episode 划分：相邻帧几乎一样")
adj = np.abs(S[1:] - S[:-1])[same_next].mean(0)
print("相邻帧状态平均变化 / 全体标准差（逐维，越小越相似）:", adj / S.std(0))

print("\n" + "=" * 20, "4. 按 episode 划分（每任务分层，seed=7，70/15/15）")
rng = np.random.default_rng(7)
split = {}
for t in TASKS:
    eps = np.array(sorted(set(EP[TK == t])))
    rng.shuffle(eps)
    n = len(eps)
    n_val, n_test = max(1, round(0.15 * n)), max(1, round(0.15 * n))
    split.update({int(e): "test" for e in eps[:n_test]})
    split.update({int(e): "val" for e in eps[n_test:n_test + n_val]})
    split.update({int(e): "train" for e in eps[n_test + n_val:]})
    print(f"任务 {t}（{TASKS[t]}）共 {n} 条 -> train {n - n_val - n_test} / val {n_val} / test {n_test}")
part = np.array([split[int(e)] for e in EP])
sets = {k: set(EP[part == k]) for k in ("train", "val", "test")}
print("train∩val、train∩test、val∩test 是否都为空:", not (sets['train'] & sets['val']) and not (sets['train'] & sets['test']) and not (sets['val'] & sets['test']))

H = 5
lens = pd.Series(EP).value_counts()
n_win = {k: int(sum(max(0, lens[e] - H) for e in sets[k])) for k in sets}
print(f"H={H} 的窗口(需要 t..t+{H} 都在同一 episode 内)数量:", n_win, "（一个长 L 的 episode 有 L-H 个）")

print("\n" + "=" * 20, "5. 标准化统计只来自 train")
tr = part == "train"
mu, sd = S[tr].mean(0), S[tr].std(0)
mu_all, sd_all = S.mean(0), S.std(0)
print("train 均值:", mu, "\nall   均值:", mu_all, "\ntrain 标准差:", sd, "\n最小标准差(零方差维度需要加 eps):", sd.min())
amu, asd = A[tr].mean(0), A[tr].std(0)
Sn, An = (S - mu) / (sd + 1e-8), (A - amu) / (asd + 1e-8)

print("\n" + "=" * 20, "6. 一步预测基线（只用 state+action，尚未用图像）")
valid = same_next
X = np.concatenate([Sn[:-1], An[:-1]], 1)[valid]
Y = (Sn[1:] - Sn[:-1])[valid]                      # 要预测的变化量
p_tr, p_va = tr[:-1][valid], (part == "val")[:-1][valid]
Xb = np.concatenate([X, np.ones((len(X), 1))], 1)
lam = 1.0
W = np.linalg.solve(Xb[p_tr].T @ Xb[p_tr] + lam * np.eye(Xb.shape[1]), Xb[p_tr].T @ Y[p_tr])
mse_copy = (Y[p_va] ** 2).mean(0)                   # 复制基线：预测变化量=0
mse_lin = ((Xb[p_va] @ W - Y[p_va]) ** 2).mean(0)
print(f"val 转移数 {p_va.sum()}；各维 MSE（标准化单位）")
print("复制基线(预测不变):", mse_copy, " 平均", round(float(mse_copy.mean()), 5))
print("线性残差回归      :", mse_lin, " 平均", round(float(mse_lin.mean()), 5))

print("\n" + "=" * 20, "7. 冻结编码器要点（随机初始化的 ResNet18，不下载权重）")
import torch
import torchvision
from PIL import Image

torch.manual_seed(0)
net = torchvision.models.resnet18(weights=None)
net.fc = torch.nn.Identity()
print("可训练参数个数（冻结前）:", sum(p.requires_grad for p in net.parameters()))
for p in net.parameters():
    p.requires_grad_(False)
print("冻结后可训练参数个数:", sum(p.requires_grad for p in net.parameters()))
img = Image.open("/mnt/e/Research/Job/wm-robot-lab/outputs/d1h6/ep1272_agentview_first.png").convert("RGB").resize((128, 128))
x = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float().div(255)[None]
x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
x2 = torch.cat([x, x * 0.5], 0)                      # 一个批里放两张不同的图
net.eval()
with torch.no_grad():
    f1, f2 = net(x), net(x)
    f_in_batch = net(x2)[:1]
print("eval+no_grad：特征维度", tuple(f1.shape), " 同图重复编码最大差", float((f1 - f2).abs().max()), " 放进批里再编码的最大差", float((f1 - f_in_batch).abs().max()), " requires_grad:", f1.requires_grad)
net.train()
with torch.no_grad():
    g_alone = net(torch.cat([x, x], 0))[:1]
    g_batch = net(x2)[:1]
print("忘记 eval()（train 模式，BatchNorm 用批内统计）：同一张图在不同批里的特征最大差", float((g_alone - g_batch).abs().max()))
n_frames = int((np.isin(TK, list(TASKS))).sum())
print(f"缓存体积估算：{n_frames} 帧 × 2 路相机 × 512 维 × 4 字节 ≈ {n_frames * 2 * 512 * 4 / 1e6:.0f} MB")
