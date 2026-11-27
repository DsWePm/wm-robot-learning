"""诊断历史扩散动力学的教师强制与滚动误差，区分采样问题和误差累积。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/diag_diffusion_rollout.py               # 几种滚法 + 按 PCA 维度
    bash scripts/run.sh python ~/Job/learning/scripts/diag_diffusion_rollout.py --init-test   # 起点从当前帧加噪（检验偏差来源）

验证分支上，从分支点往后用分支自己的动作滚 16 步，比较几种滚法每一步的画面误差：
  mse            均方误差主模型（mse_seed0）
  diff_single    扩散采样一次，样本接着当输入（评估里的做法）
  diff_mean8     每一步采样 8 次取平均，平均值接着当输入（输入里没有采样的离散）
  diff_tf        每一步都用真实的历史当输入、只预测下一步（教师强制，没有累积）——只量“一步”的误差
另外在第 1 步按 PCA 维度看：扩散样本的离散 vs 均方误差模型的残差，判断样本的“抖动”是否和真实的不确定差不多大。
输出：learning/reports/wm-v1/diag_diffusion_rollout.json。"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/denni/Job/learning/src")
sys.path.insert(0, "/home/denni/Job/learning/scripts")
import wm_data as wd
from eval_wm import H, load

DEV = "cuda"
K = 16
OUT = Path("/home/denni/Job/learning/reports/wm-v1/diag_diffusion_rollout.json")


@torch.no_grad()
def rollout(m, F_, S_, A_, task, fut, n_avg=1, seed=0, tf_feats=None, tf_states=None):
    """给定动作滚 K 步。n_avg > 1：每一步采样 n_avg 次取平均再接着当输入。tf_feats/tf_states 给出时：每一步把输入换成真实的（教师强制）。"""
    g = torch.Generator(device=DEV).manual_seed(seed)
    out = []
    for i in range(K):
        keep = min(m.max_steps, S_.shape[1])
        acts = torch.cat([A_, fut[:, i:i + 1]], 1)
        f_, s_, a_ = F_[:, -keep:], S_[:, -keep:], acts[:, -keep:]
        h = m.encode(f_, s_, a_, task)
        _, cond, ns = m.heads(h, keep)
        nf = torch.stack([m.img_from_cond(cond[:, -1:], f_[:, -1:], 10, g)[:, 0] for _ in range(n_avg)]).mean(0)
        out.append(nf)
        if tf_feats is not None:
            nf, ns_ = tf_feats[:, i], tf_states[:, i]
        else:
            ns_ = ns[:, -1]
        F_, S_, A_ = torch.cat([F_, nf[:, None]], 1), torch.cat([S_, ns_[:, None]], 1), acts
    return torch.stack(out, 1)


def main():
    """组织本文件执行流程：诊断历史扩散动力学的教师强制与滚动误差，区分采样问题和误差累积。"""
    store, idx = wd.load_store()
    mse, norm, _ = load("mse_seed0", DEV)
    dif = load("diffusion_seed0", DEV)[0]
    seqs = [s for s in wd.build_sequences(idx, {"val"}, ("branch",))]
    samp = wd.WindowSampler(store, seqs, norm, 24, H, DEV)

    def frames(rows):
        """按行号从缓存取出标准化视觉、状态和动作，用于相同输入的诊断。"""
        r = torch.as_tensor(rows, device=DEV)
        return samp.feats[r].float() / samp.img_scale, samp.states[r], samp.actions[r]

    ctx = np.stack([s["rows"][s["meta"]["t"] - H + 1: s["meta"]["t"] + 1] for s in seqs])
    fut = np.stack([s["rows"][s["meta"]["t"]: s["meta"]["t"] + K] for s in seqs])
    tgt = np.stack([s["rows"][s["meta"]["t"] + 1: s["meta"]["t"] + K + 1] for s in seqs])
    task = torch.as_tensor([s["task"] for s in seqs], device=DEV)
    f, s, a = frames(ctx)
    fa = frames(fut)[2]
    tf, ts, _ = frames(tgt)
    err = lambda p: ((p - tf) ** 2).mean((-1, -2)).mean(0).cpu().numpy()             # 每一步的误差
    res = {"n_branches": len(seqs), "copy": err(f[:, -1:].expand_as(tf))}
    res["mse"] = err(rollout(mse, f, s, a[:, :-1], task, fa))
    res["diff_single"] = err(rollout(dif, f, s, a[:, :-1], task, fa))
    res["diff_mean8"] = err(rollout(dif, f, s, a[:, :-1], task, fa, n_avg=8))
    res["diff_tf_single"] = err(rollout(dif, f, s, a[:, :-1], task, fa, tf_feats=tf, tf_states=ts))
    res["mse_tf"] = err(rollout(mse, f, s, a[:, :-1], task, fa, tf_feats=tf, tf_states=ts))

    # 第 1 步按 PCA 维度：扩散 8 个样本的离散 vs 均方误差模型的残差（都对 208 条分支、16 格平均）
    with torch.no_grad():
        acts = torch.cat([a[:, :-1], fa[:, :1]], 1)
        _, cond_m, _ = mse.heads(mse.encode(f, s, acts, task), H)
        pm = mse.img_from_cond(cond_m[:, -1:], f[:, -1:])[:, 0]
        _, cond_d, _ = dif.heads(dif.encode(f, s, acts, task), H)
        g = torch.Generator(device=DEV).manual_seed(0)
        S8 = torch.stack([dif.img_from_cond(cond_d[:, -1:], f[:, -1:], 10, g)[:, 0] for _ in range(8)])   # (8,B,16,128)
        resid_m = ((pm - tf[:, 0]) ** 2).mean((0, 1)).cpu().numpy()                 # (128,) 每维
        spread = ((S8 - S8.mean(0)) ** 2).mean((0, 1, 2)).cpu().numpy()
        mean_err = ((S8.mean(0) - tf[:, 0]) ** 2).mean((0, 1)).cpu().numpy()
        true_var = ((tf[:, 0] - tf[:, 0].mean(0)) ** 2).mean((0, 1)).cpu().numpy()
    dims = {"first8": slice(0, 8), "mid": slice(8, 64), "last64": slice(64, 128)}
    res["step1_by_pca_dims"] = {k: {"mse_resid": float(resid_m[v].mean()), "diff_spread": float(spread[v].mean()),
                                    "diff_mean8_err": float(mean_err[v].mean()), "true_var": float(true_var[v].mean())} for k, v in dims.items()}
    out = {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in res.items()}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"验证分支 {len(seqs)} 条，误差按步 1、2、4、8、12、16：")
    for k in ("copy", "mse", "mse_tf", "diff_single", "diff_mean8", "diff_tf_single"):
        v = res[k]
        print(f"  {k:15s}", np.round(v[[0, 1, 3, 7, 11, 15]], 4))
    print("第 1 步按 PCA 维度（每维平均）：")
    for k, d in out["step1_by_pca_dims"].items():
        print(f"  {k:7s}", {kk: round(vv, 4) for kk, vv in d.items()})


if __name__ == "__main__" and "--init-test" not in sys.argv:
    main()


# ------------------------------------------------------------------ 附加诊断：偏差是不是来自“起点忽略了信号”
# 起点 t_max = 0.95 时 √ᾱ ≈ 0.078。PCA 前几维的标准差约 6（整体只按一个标量标准化），真实的 x_t 在这几维里还带着约 0.5 的信号，
# 而采样从纯噪声出发，等于告诉模型“这几维的值约是 0”。检验：起点改成“把当前帧按 t_max 加噪”（下一帧和当前帧很接近），
# 看第 1 步各维的误差、以及 16 步滚动是否还漂。只做诊断，不改评估用的采样器。
from world_model import F_DIM, N_CELLS, cosine_alpha_bar  # noqa: E402


@torch.no_grad()
def ddim_from(den, cond, x_init_clean, tmax, gen, steps=10):
    """从指定噪声层级启动历史 DDIM 采样，保持条件及随机流可对照。"""
    ab0 = cosine_alpha_bar(torch.tensor(tmax, device=DEV)).clamp(1e-5, 1.0)
    eps = torch.randn(cond.shape[0], N_CELLS, F_DIM, device=DEV, generator=gen)
    x = ab0.sqrt() * x_init_clean + (1 - ab0).sqrt() * eps if x_init_clean is not None else eps
    ts = torch.linspace(tmax, 0.0, steps + 1, device=DEV)
    for a, b in zip(ts[:-1], ts[1:]):
        ab_a, ab_b = cosine_alpha_bar(a).clamp(1e-5, 1.0), cosine_alpha_bar(b).clamp(1e-5, 1.0)
        e = den(x, cond, a.expand(x.shape[0]))
        x0 = (x - (1 - ab_a).sqrt() * e) / ab_a.sqrt()
        x = ab_b.sqrt() * x0 + (1 - ab_b).sqrt() * e
    return x


@torch.no_grad()
def extra():
    """补充对比动力学误差与动作条件，读取既有缓存及权重后输出诊断。"""
    store, idx = wd.load_store()
    norm = load("mse_seed0", DEV)[1]
    dif = load("diffusion_seed0", DEV)[0]
    seqs = wd.build_sequences(idx, {"val"}, ("branch",))
    samp = wd.WindowSampler(store, seqs, norm, 24, H, DEV)

    def frames(rows):
        """按行号从缓存取出标准化视觉、状态和动作，用于相同输入的诊断。"""
        r = torch.as_tensor(rows, device=DEV)
        return samp.feats[r].float() / samp.img_scale, samp.states[r], samp.actions[r]

    ctx = np.stack([s["rows"][s["meta"]["t"] - H + 1: s["meta"]["t"] + 1] for s in seqs])
    fut = np.stack([s["rows"][s["meta"]["t"]: s["meta"]["t"] + K] for s in seqs])
    tgt = np.stack([s["rows"][s["meta"]["t"] + 1: s["meta"]["t"] + K + 1] for s in seqs])
    task = torch.as_tensor([s["task"] for s in seqs], device=DEV)
    f, s, a = frames(ctx)
    fa = frames(fut)[2]
    tf = frames(tgt)[0]
    res = {}
    for name, tmax, init in (("noise_0.95", 0.95, False), ("curframe_0.95", 0.95, True), ("curframe_1.0", 1.0, True)):
        g = torch.Generator(device=DEV).manual_seed(0)
        F_, S_, A_ = f, s, a[:, :-1]
        errs, dims = [], None
        for i in range(K):
            keep = min(dif.max_steps, S_.shape[1])
            acts = torch.cat([A_, fa[:, i:i + 1]], 1)
            f_, s_, a_ = F_[:, -keep:], S_[:, -keep:], acts[:, -keep:]
            _, cond, ns = dif.heads(dif.encode(f_, s_, a_, task), keep)
            nf = ddim_from(dif.denoiser, cond[:, -1], f_[:, -1] if init else None, tmax, g)
            errs.append(float(((nf - tf[:, i]) ** 2).mean()))
            if i == 0:
                d = ((nf - tf[:, 0]) ** 2).mean((0, 1)).cpu().numpy()
                dims = {"first8": round(float(d[:8].mean()), 4), "mid": round(float(d[8:64].mean()), 4), "last64": round(float(d[64:].mean()), 4)}
            F_, S_, A_ = torch.cat([F_, nf[:, None]], 1), torch.cat([S_, ns[:, -1:]], 1), acts
        res[name] = {"rollout_err_by_step": np.round(errs, 4).tolist(), "step1_err_by_dims": dims}
        print(f"  {name:14s} 滚动误差（步 1、2、4、8、12、16）{np.round(np.array(errs)[[0, 1, 3, 7, 11, 15]], 4)}  第 1 步各维 {dims}")
    out = json.loads(OUT.read_text(encoding="utf-8"))
    out["init_test"] = res
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__" and "--init-test" in sys.argv:
    extra()
