"""训练线性位置探针，检查冻结视觉特征中能否读出碗的位置；物体坐标仅作诊断标签。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/probe_object_position.py --n 1200

做法（诊断用，用到了仿真里的物体真值，只作标签，不进入任何策略）：
  1. LIBERO-Spatial 任务 0（数据集 task 34）；每个样本先载入一个官方初始状态，再把目标碗（akita_black_bowl_1）在桌面上随机平移 ±12cm、放到桌面静止高度，
     空跑 8 步让它落稳（只保留落稳后平放在桌面上的样本），记录它的真实位置，渲染第三人称相机 256×256（旋转 180° 与示教画面方向一致）。
  2. 用与缓存特征完全相同的预处理（缩到 128、ImageNet 归一化）和冻结 ResNet18 编码，取两种特征：
       pooled  = 全局平均池化后的 512 维（我们现在用的 z）
       spatial = 池化前的 layer4 特征图 4×4×512 = 8192 维（保留空间布局）
  3. 线性探针（岭回归，λ 用训练集内 5 折交叉验证选），预测碗的 (x, y, z)，在留出的 20% 样本上算误差（厘米）。
输出：learning/reports/object-probe/（metrics.json、若干样本图）与 wm-robot-lab/outputs/object-probe/（原始数据 npz）。"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/denni/Job/learning/src")
import encode_features as ef

REST_Z, SETTLE, Z_OK = 0.896, 8, (0.885, 0.905)                               # 桌面上平放的碗高度约 0.896m（试运行实测）；只保留这个范围内的样本
OUT = Path("/home/denni/Job/wm-robot-lab/outputs/object-probe")
REP = Path("/home/denni/Job/learning/reports/object-probe")


def generate(n, seed, shift):
    """在既有配置的仿真状态中采样画面与物体位置，仅制作诊断数据。"""
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    suite = benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(0), camera_heights=256, camera_widths=256, camera_names=["agentview"])
    env.seed(seed)
    env.reset()
    inits = suite.get_task_init_states(0)
    sim = env.env.sim
    jn = [j for j in sim.model.joint_names if "akita_black_bowl_1" in j][0]
    rng = np.random.default_rng(seed)
    imgs, pos, base = [], [], []
    hold = np.array([0, 0, 0, 0, 0, 0, -1.0])
    t0 = time.perf_counter()
    for i in range(n):
        env.set_init_state(inits[i % len(inits)])
        env.env.timestep, env.env.done = 0, False                             # 每个样本都清零回合状态：否则步数累加到上限、或碗落到盘子上被判成功后，环境会拒绝继续执行
        q = sim.data.get_joint_qpos(jn).copy()
        base.append(q[:3].copy())
        q[0] += rng.uniform(-shift, shift)
        q[1] += rng.uniform(-shift, shift)
        q[2] = REST_Z + 0.002                                                   # 直接放到桌面静止高度（初始状态里的 0.97 是悬空、会往下掉）
        sim.data.set_joint_qpos(jn, q)
        sim.forward()
        for _ in range(SETTLE):                                                 # 空跑几步让它落稳
            obs, _, _, _ = env.step(hold)
        imgs.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))      # 旋转 180°，与示教画面方向一致
        pos.append(np.asarray(obs["akita_black_bowl_1_pos"], dtype=np.float64))
        if (i + 1) % 200 == 0:
            print(f"  已生成 {i + 1}/{n}，用时 {time.perf_counter() - t0:.0f}s", flush=True)
    env.close()
    return np.stack(imgs), np.stack(pos), np.stack(base), jn


@torch.no_grad()
def encode(imgs, spatial, device):
    """用冻结 ResNet18 提取池化或空间特征，供位置探针比较。"""
    net = ef.build_visual_encoder()
    if spatial:
        net.avgpool = torch.nn.Identity()                                      # 去掉全局池化：输出 layer4 的 512×4×4，展平成 8192
    net.to(device)
    x = torch.as_tensor(imgs).permute(0, 3, 1, 2)                              # (N,H,W,3) → (N,3,H,W)
    out = []
    for i in range(0, len(x), 64):
        out.append(net(ef.preprocess(x[i:i + 64], ef.DEFAULT_SIZE).to(device)).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def ridge_fit_predict(Xtr, Ytr, Xte, lam):
    """岭回归（截距不惩罚）；特征维度大于样本数时用对偶形式解，省内存。"""
    xm, ym = Xtr.mean(0), Ytr.mean(0)
    A, B = Xtr - xm, Ytr - ym
    n, d = A.shape
    if d > n:
        alpha = np.linalg.solve(A @ A.T + lam * np.eye(n), B)
        W = A.T @ alpha
    else:
        W = np.linalg.solve(A.T @ A + lam * np.eye(d), A.T @ B)
    return (Xte - xm) @ W + ym


def probe(F, P, tr, te, lams, folds=5, seed=0, per_dim_scale=True):
    """由训练分区拟合视觉到物体位置的岭回归，再预测留出样本。"""
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6                               # 标准化只用训练集
    X = (F - mu) / sd if per_dim_scale else F - mu                            # per_dim_scale=False：调用方已按通道标准化，这里只去均值
    idx = np.random.default_rng(seed).permutation(tr)
    fold = np.arange(len(idx)) % folds
    cv = {}
    for lam in lams:
        err = 0.0
        for k in range(folds):
            a, b = idx[fold != k], idx[fold == k]
            err += float(((ridge_fit_predict(X[a], P[a], X[b], lam) - P[b]) ** 2).sum())
        cv[lam] = err
    best = min(cv, key=cv.get)
    pred = ridge_fit_predict(X[tr], P[tr], X[te], best)
    e = pred - P[te]
    return best, e, pred


def summarize(e, P_te):
    """把位置误差转换为厘米并汇总逐轴和水平面指标。"""
    rmse = np.sqrt((e ** 2).mean(0)) * 100
    planar = np.linalg.norm(e[:, :2], axis=1) * 100
    base = np.sqrt(((P_te - P_te.mean(0)) ** 2).mean(0)) * 100
    r2 = 1 - (e ** 2).sum(0) / ((P_te - P_te.mean(0)) ** 2).sum(0)
    return {"rmse_cm_xyz": [round(float(v), 2) for v in rmse], "r2_xyz": [round(float(v), 3) for v in r2],
            "planar_err_cm_mean": round(float(planar.mean()), 2), "planar_err_cm_median": round(float(np.median(planar)), 2),
            "planar_err_cm_p90": round(float(np.percentile(planar, 90)), 2), "frac_planar_err_below_3cm": round(float((planar < 3).mean()), 3),
            "predict_mean_rmse_cm_xyz": [round(float(v), 2) for v in base]}


def main():
    """组织本文件执行流程：训练线性位置探针，检查冻结视觉特征中能否读出碗的位置；物体坐标仅作诊断标签。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--shift", type=float, default=0.12)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    raw = OUT / f"probe_data_n{a.n}_seed{a.seed}.npz"
    if raw.exists():
        d = np.load(raw)
        imgs, P, base, jn = d["imgs"], d["pos"], d["base"], str(d["joint"])
        print("读取已有数据", raw)
    else:
        print(f"生成 {a.n} 个样本（碗在默认位置附近随机平移 ±{a.shift * 100:.0f}cm）")
        imgs, P, base, jn = generate(a.n, a.seed, a.shift)
        np.savez_compressed(raw, imgs=imgs, pos=P, base=base, joint=jn)
    keep = (P[:, 2] >= Z_OK[0]) & (P[:, 2] <= Z_OK[1])                        # 只保留平放在桌面上的（掉到盘子上、翻倒、悬空的剔除）
    print(f"保留平放在桌面上的样本 {keep.sum()}/{len(P)}（剔除 {(~keep).sum()} 个：叠在其他物体上、翻倒或未落稳）")
    n_all = len(P)
    imgs, P = imgs[keep], P[keep]
    n = len(P)
    perm = np.random.default_rng(a.seed).permutation(n)
    te, tr = perm[: n // 5], perm[n // 5:]
    lams = [float(x) for x in np.logspace(-2, 5, 15)]
    res = {"n_generated": n_all, "n": n, "n_train": len(tr), "n_test": len(te), "joint": jn, "shift_m": a.shift, "settle_steps": SETTLE, "z_kept_m": list(Z_OK),
           "pos_std_cm_xyz": [round(float(v), 2) for v in P.std(0) * 100]}
    for name, spatial in (("pooled_512", False), ("spatial_8192", True)):
        t0 = time.perf_counter()
        F = encode(imgs, spatial, dev)
        lam, e, pred = probe(F, P, tr, te, lams)
        res[name] = {"dim": int(F.shape[1]), "lambda": lam, "lambda_at_grid_edge": lam in (lams[0], lams[-1]), **summarize(e, P[te]),
                     "seconds": round(time.perf_counter() - t0, 1)}
        print(f"  {name}: 维度 {F.shape[1]}，λ={lam:.3g}，平面误差 均值 {res[name]['planar_err_cm_mean']}cm 中位 {res[name]['planar_err_cm_median']}cm，"
              f"<3cm 的比例 {res[name]['frac_planar_err_below_3cm']}，R² {res[name]['r2_xyz']}")
    print(f"  参照（永远预测平均位置）RMSE（cm）{res['pooled_512']['predict_mean_rmse_cm_xyz']}；碗位置的标准差（cm）{res['pos_std_cm_xyz']}")
    (REP / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 4, figsize=(12, 3.2))
        for k, i in enumerate(te[:4]):
            axs[k].imshow(imgs[i]); axs[k].axis("off")
            axs[k].set_title(f"bowl x={P[i, 0]:.3f} y={P[i, 1]:.3f}", fontsize=8)
        fig.tight_layout(); fig.savefig(REP / "samples.png", dpi=90); plt.close(fig)
    except Exception as ex:
        print("画图失败（不影响结果）：", ex)
    print("已写出", REP)


if __name__ == "__main__":
    main()
