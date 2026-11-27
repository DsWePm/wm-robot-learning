"""评估历史 WM v1 的多步误差、动作反事实、集成预测和可信度校准。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/eval_wm.py --ckpt mse_seed0 [--ckpt mse_seed1 ...]
    bash scripts/run.sh python ~/Job/learning/scripts/eval_wm.py --ensemble mse_seed0,mse_seed1,mse_seed2      # W9 的集成版本

全部只用测试分区（WM 训练、早停都没见过的 14 条示教及其分支）。
指标（画面特征都在标准化后的 PCA 空间里算，单位与训练损失相同）：
  A. 教师强制的一步损失（各类数据），和“复制当前帧”比。
  B. 测试示教上的滚动预测：上下文 H = 8 帧（当前 + 之前 7 帧），往后 16 步，每 4 步取一个起点。
     给定动作：用示教真实执行的动作（只测动力学）；路 A：动作由意图头自己提（测“想象自己接下来怎么做”）。
     每一步的画面误差、末端位置误差（cm），和“未来 = 现在”（复制当前帧）比。
  C. 反事实测试（测试分支）：同一个分支点（同一段历史）、不同的动作块 → WM 预测的未来是否跟着变、变得对不对。
     - 误差曲线：每条分支用自己的 48 个动作滚动 48 步（超过训练的 24 步窗口时只保留最近 24 步）。
     - 配对辨认：每个分支点，用分支 b 的动作预测的未来，离哪条分支的真实未来最近？选对的比例（4 条时随机 25%）。
       分别用画面特征、末端位置；画面里有机械臂，所以“画面配对”里有一部分只是“手跟着动作走”。
     - 碗的后果：在训练集上拟合一个线性探针（画面特征 → 碗的位置；物体真值只用于诊断），读出预测画面里碗的高度。
       抓取前的分支点上，比较“碗被抬起来（48 步内比分支点时高 ≥ 3 cm）”与“没抬起来”的两条分支：
       WM 预测的抬起高度是否给“真抬起来的那条”更高（成对正确率，随机 50%）。参照：探针读真实未来画面的正确率（上限）。
     - 敏感度：块末（第 16 步），扰动分支与对照分支的“预测差别”和“真实差别”的长度之比与夹角余弦。只用示教训练、不看动作的 WM 比值接近 0。
  D. 可信度（W9）：扩散变体对同一历史采样 n_samples 次，或集成的几个模型各预测一次；离散程度与实际误差的秩相关。
输出：learning/reports/wm-v1/eval_<名字>.json。
暂停：在队列里跑时，网页按“立即暂停”后，评估在几秒内以退出码 75 退出，不写结果（恢复后整段重跑，评估只要几分钟）。"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/denni/Job/learning/src")
sys.path.insert(0, "/home/denni/Job/learning/scripts")
import wm_data as wd
from run_monitor import PAUSE_EXIT, pause_requested
from train_wm import build_model


class PauseRequested(Exception):
    pass


_last_check = [0.0]


def check_pause():
    """最多每 2 秒读一次暂停请求；是“立即暂停”就抛异常，由 main 以退出码 75 退出。"""
    now = time.time()
    if now - _last_check[0] > 2:
        _last_check[0] = now
        if pause_requested() == "now":
            raise PauseRequested

ROOT = Path("/home/denni/Job")
CK = ROOT / "wm-robot-lab/outputs/wm-v1/ckpt"
REP = ROOT / "learning/reports/wm-v1"
H, K, K_LONG, LIFT_CM = 8, 16, 48, 3.0


def load(name, dev):
    """读取历史世界模型、标准化器及配置，并恢复为评估模式。"""
    ck = torch.load(CK / f"{name}.pt", map_location="cpu", weights_only=False)
    norm = wd.Normalizer.from_state_dict(ck["norm"])
    model = build_model(ck["cfg"], norm)
    model.load_state_dict(ck["state_dict"])
    return model.to(dev).eval(), norm, ck


def spearman(a, b):
    """按秩计算两组后果得分的相关程度。"""
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


class Data:
    """测试分区的序列 + 标准化后的整表（GPU）。"""

    def __init__(self, store, idx, norm, dev):
        """加载测试序列及采样器，准备误差还原所需的标准化参数。"""
        self.dev, self.store, self.idx = dev, store, idx
        self.seqs = wd.build_sequences(idx, {"test"}, ("replay", "bc_prefix", "branch"))
        self.samp = wd.WindowSampler(store, self.seqs, norm, 24, H, dev)
        self.norm = norm
        self.s_mean, self.s_std = torch.as_tensor(norm.s_mean, device=dev), torch.as_tensor(norm.s_std, device=dev)

    def frames(self, rows):
        """按缓存行号返回标准化视觉、状态和动作。"""
        r = torch.as_tensor(rows, device=self.dev)
        return self.samp.feats[r].float() / self.samp.img_scale, self.samp.states[r], self.samp.actions[r]

    def eef_cm(self, s):
        """将标准化状态还原成末端位置，并从米转换为厘米。"""
        return (s * self.s_std + self.s_mean)[..., :3] * 100


def img_err(p, t):
    """对空间格子及特征维求视觉预测均方误差。"""
    return ((p - t) ** 2).mean((-1, -2))


@torch.no_grad()
def predict(models, D, ctx_rows, fut_rows, task, k, path_a=False, n_samples=1, diff_steps=10, seed=0):
    """返回 (feats, states, actions) 列表（每个模型 × 每次采样一份），形状 (B,k,...)。fut_rows 给出未来动作所在的行（路 A 时只用来对齐长度）。"""
    check_pause()
    f, s, a = D.frames(ctx_rows)                                                       # (B,h,...)
    fa = D.frames(fut_rows)[2] if not path_a else None
    outs = []
    for m in models:
        g = torch.Generator(device=D.dev).manual_seed(seed)
        reps = n_samples if m.img_head == "diffusion" else 1
        for _ in range(reps):
            outs.append(m.rollout(f, s, a[:, :-1], task, k, future_actions=fa, diff_steps=diff_steps, gen=g))
    return outs


def bowl_probe(store, idx, norm):
    """线性探针：标准化画面特征 (2048) → 碗的位置 (3)。训练分区拟合，验证分区选岭回归系数，返回 (W, b, 测试误差)。"""
    def rows(split):
        """合并满足指定分区条件的真实回放行号，供位置探针取样。"""
        return np.concatenate([np.arange(r["row"], r["row"] + r["length"]) for r in idx if r["split"] == split])
    X = {s: store["feats"][rows(s)].reshape(-1, 16 * 128).astype(np.float32) / norm.img_scale for s in ("train", "val", "test")}
    Y = {s: store["objects"][rows(s), 0].astype(np.float64) for s in ("train", "val", "test")}
    xm, ym = X["train"].mean(0), Y["train"].mean(0)
    Xc = (X["train"] - xm).astype(np.float64)                                          # CPU 上算（显卡上 float64 慢，且占约 1 GB 显存）
    G, XY = Xc.T @ Xc, Xc.T @ (Y["train"] - ym)
    del Xc
    best = None
    for lam in (1e0, 1e1, 1e2, 1e3, 1e4):
        check_pause()
        W = np.linalg.solve(G + lam * np.eye(G.shape[0]), XY)
        err = np.sqrt((((X["val"] - xm) @ W + ym - Y["val"]) ** 2).mean(0)) * 100
        if best is None or err[2] < best[2][2]:
            best = (lam, W, err)
    lam, W, err_val = best
    err_test = np.sqrt((((X["test"] - xm) @ W + ym - Y["test"]) ** 2).mean(0)) * 100
    return {"W": torch.as_tensor(W, dtype=torch.float32, device="cuda"), "xm": torch.as_tensor(xm, device="cuda"), "ym": torch.as_tensor(ym, dtype=torch.float32, device="cuda"),
            "lambda": lam, "rmse_cm_val_xyz": err_val.round(2).tolist(), "rmse_cm_test_xyz": err_test.round(2).tolist()}


def probe_z(P, feats):
    """把空间视觉特征输入已拟合的位置探针，返回以厘米表示的碗高度。"""
    x = feats.reshape(*feats.shape[:-2], 16 * 128) - P["xm"]
    return (x @ P["W"] + P["ym"])[..., 2] * 100                                            # cm


@torch.no_grad()
def teacher_forced(models, D, cfg):
    """A. 测试窗口上的一步损失（每类数据分开），和复制当前帧比。"""
    out = {}
    for kind in ("replay", "bc_prefix", "branch"):
        sel = np.array([i for i, (si, _) in enumerate(D.samp.windows) if D.seqs[si]["meta"]["kind"] == kind])
        sel = sel[np.random.default_rng(0).permutation(len(sel))[:1024]]
        acc = defaultdict(float); n = 0
        for i in range(0, len(sel), 64):
            check_pause()
            b = D.samp.batch(sel[i:i + 64])
            tm = b["trans_mask"][:, :-1]
            acc["copy_img"] += float(((b["feats"][:, 1:] - b["feats"][:, :-1]) ** 2).mean((-1, -2))[tm].mean()) * len(sel[i:i + 64])
            for j, m in enumerate(models):
                g = torch.Generator(device=D.dev).manual_seed(1234)
                if m.img_head == "mse":
                    h = m.encode(b["feats"], b["states"], b["actions"], b["task"])
                    intent, cond, ns = m.heads(h, b["states"].shape[1])
                    pred = m.img_from_cond(cond[:, :-1], b["feats"][:, :-1])
                    e_img = float(img_err(pred, b["feats"][:, 1:])[tm].mean())
                else:
                    h = m.encode(b["feats"], b["states"], b["actions"], b["task"])
                    intent, cond, ns = m.heads(h, b["states"].shape[1])
                    pred = m.img_from_cond(cond[:, :-1], b["feats"][:, :-1], cfg["eval"]["diff_steps"], g)
                    e_img = float(img_err(pred, b["feats"][:, 1:])[tm].mean())
                acc[f"m{j}_img"] += e_img * len(sel[i:i + 64])
                acc[f"m{j}_state"] += float(((ns[:, :-1] - b["states"][:, 1:]) ** 2).mean(-1)[tm].mean()) * len(sel[i:i + 64])
                im = b["intent_mask"]
                if im.any():
                    acc[f"m{j}_intent_cont"] += float(((intent[im][:, :6] - b["actions"][im][:, :6]) ** 2).mean()) * len(sel[i:i + 64])
                    acc[f"m{j}_grip_acc"] += float(((intent[im][:, 6] > 0) == (b["actions"][im][:, 6] > 0)).float().mean()) * len(sel[i:i + 64])
            n += len(sel[i:i + 64])
        r = {k: v / n for k, v in acc.items()}
        out[kind] = {"copy_img": round(r["copy_img"], 4),
                     "img": round(float(np.mean([r[f"m{j}_img"] for j in range(len(models))])), 4),
                     "state": round(float(np.mean([r[f"m{j}_state"] for j in range(len(models))])), 4)}
        if "m0_intent_cont" in r:
            out[kind]["intent_cont"] = round(float(np.mean([r[f"m{j}_intent_cont"] for j in range(len(models))])), 4)
            out[kind]["grip_acc"] = round(float(np.mean([r[f"m{j}_grip_acc"] for j in range(len(models))])), 4)
    return out


@torch.no_grad()
def demo_rollouts(models, D, cfg):
    """B. 测试示教：给定动作 vs 路 A。"""
    res = {}
    for mode in ("given_actions", "path_a"):
        E_img, E_cm, C_img, C_cm, E_act = [], [], [], [], []
        for s in D.seqs:
            if s["meta"]["kind"] != "replay":
                continue
            rows, L = s["rows"], len(s["rows"])
            starts = np.arange(H - 1, L - 1 - K, 4)
            ctx = np.stack([rows[st - H + 1: st + 1] for st in starts])
            fut = np.stack([rows[st: st + K] for st in starts])
            tgt = np.stack([rows[st + 1: st + K + 1] for st in starts])
            task = torch.full((len(starts),), s["task"], device=D.dev)
            outs = predict(models, D, ctx, fut, task, K, path_a=(mode == "path_a"), diff_steps=cfg["eval"]["diff_steps"])
            tf, ts, ta_ = D.frames(tgt)
            cf, cs, _ = D.frames(ctx[:, -1:])
            pf = torch.stack([o[0] for o in outs]).mean(0); ps = torch.stack([o[1] for o in outs]).mean(0)
            E_img.append(img_err(pf, tf).cpu()); E_cm.append((D.eef_cm(ps) - D.eef_cm(ts)).norm(dim=-1).cpu())
            C_img.append(img_err(cf.expand_as(tf), tf).cpu()); C_cm.append((D.eef_cm(cs).expand_as(D.eef_cm(ts)) - D.eef_cm(ts)).norm(dim=-1).cpu())
            if mode == "path_a":
                pa = torch.stack([o[2] for o in outs]).mean(0)
                E_act.append(((pa[..., :6] - D.frames(fut)[2][..., :6]) ** 2).mean(-1).cpu())
        cat = lambda x: torch.cat(x).numpy()
        e, c, ec, cc = cat(E_img), cat(C_img), cat(E_cm), cat(C_cm)
        r = {"n_starts": int(e.shape[0]),
             "img_by_step": e.mean(0).round(4).tolist(), "copy_img_by_step": c.mean(0).round(4).tolist(),
             "eef_cm_by_step": ec.mean(0).round(2).tolist(), "copy_eef_cm_by_step": cc.mean(0).round(2).tolist(),
             "img_ratio_to_copy_by_step": (e.mean(0) / c.mean(0)).round(3).tolist(),
             "first_step_worse_than_copy": next((i + 1 for i in range(K) if e.mean(0)[i] >= c.mean(0)[i]), None)}
        if E_act:
            r["path_a_action_mse_cont_by_step"] = cat(E_act).mean(0).round(3).tolist()
        res[mode] = r
    return res


@torch.no_grad()
def branch_tests(models, D, P, cfg, n_samples):
    """C、D. 测试分支。"""
    br = [s for s in D.seqs if s["meta"]["kind"] == "branch"]
    ctx = np.stack([s["rows"][s["meta"]["t"] - H + 1: s["meta"]["t"] + 1] for s in br])
    fut = np.stack([s["rows"][s["meta"]["t"]: s["meta"]["t"] + K_LONG] for s in br])
    tgt = np.stack([s["rows"][s["meta"]["t"] + 1: s["meta"]["t"] + K_LONG + 1] for s in br])
    task = torch.as_tensor([s["task"] for s in br], device=D.dev)
    outs = predict(models, D, ctx, fut, task, K_LONG, n_samples=n_samples, diff_steps=cfg["eval"]["diff_steps"])
    PF = torch.stack([o[0] for o in outs])                                                # (R,B,48,16,128)
    PS = torch.stack([o[1] for o in outs])
    pf, ps = PF.mean(0), PS.mean(0)
    tf, ts, _ = D.frames(tgt)
    cf, cs, _ = D.frames(ctx[:, -1:])
    e_img, c_img = img_err(pf, tf), img_err(cf.expand_as(tf), tf)
    e_cm = (D.eef_cm(ps) - D.eef_cm(ts)).norm(dim=-1)
    c_cm = (D.eef_cm(cs).expand_as(D.eef_cm(ts)) - D.eef_cm(ts)).norm(dim=-1)
    single_img = img_err(PF[0], tf)                                                        # 只采样一次（扩散）/第一个模型（集成）
    res = {"n_branches": len(br),
           "img_by_step": e_img.mean(0).cpu().numpy().round(4).tolist(), "copy_img_by_step": c_img.mean(0).cpu().numpy().round(4).tolist(),
           "img_single_sample_by_step": single_img.mean(0).cpu().numpy().round(4).tolist(),
           "eef_cm_by_step": e_cm.mean(0).cpu().numpy().round(2).tolist(), "copy_eef_cm_by_step": c_cm.mean(0).cpu().numpy().round(2).tolist(),
           "first_step_worse_than_copy": next((i + 1 for i in range(K_LONG) if e_img.mean(0)[i] >= c_img.mean(0)[i]), None)}
    by_kind = defaultdict(list)
    for i, s in enumerate(br):
        by_kind[s["meta"]["branch_kind"]].append(i)
    res["img_k16_by_branch_kind"] = {k: round(float(e_img[v, :K].mean()), 4) for k, v in by_kind.items()}
    res["copy_img_k16_by_branch_kind"] = {k: round(float(c_img[v, :K].mean()), 4) for k, v in by_kind.items()}

    # 配对辨认（k = 16）
    points = defaultdict(list)
    for i, s in enumerate(br):
        points[(s["meta"]["task"], s["meta"]["episode"], s["meta"]["point"])].append(i)
    hit = {"img": [], "eef": [], "img_late": []}
    for key, ids in points.items():
        if len(ids) < 2:
            continue
        for b in ids:
            d_img = [float(img_err(pf[b, :K], tf[c, :K]).mean()) for c in ids]
            d_late = [float(img_err(pf[b, 8:K], tf[c, 8:K]).mean()) for c in ids]
            d_eef = [float((D.eef_cm(ps[b, :K]) - D.eef_cm(ts[c, :K])).norm(dim=-1).mean()) for c in ids]
            hit["img"].append(ids[int(np.argmin(d_img))] == b); hit["img_late"].append(ids[int(np.argmin(d_late))] == b)
            hit["eef"].append(ids[int(np.argmin(d_eef))] == b)
    res["match_acc"] = {k: round(float(np.mean(v)), 3) for k, v in hit.items()}
    res["match_chance"] = round(float(np.mean([1 / len(v) for v in points.values() if len(v) >= 2])), 3)

    # 碗的后果（抓取前的点）
    z0_true = probe_z(P, cf[:, 0])                                                         # 分支点画面读出的碗高
    zt = torch.as_tensor(D.store["objects"][tgt, 0, 2] * 100, device=D.dev)               # 真实碗高 (B,48)
    zt0 = torch.as_tensor(D.store["objects"][ctx[:, -1], 0, 2] * 100, device=D.dev)
    true_rise = (zt.max(1).values - zt0)
    pred_rise = (probe_z(P, pf).max(1).values - z0_true)
    probe_true_rise = (probe_z(P, tf).max(1).values - z0_true)
    copy_rise = torch.zeros_like(true_rise)
    lifted = true_rise >= LIFT_CM
    pair_acc = {"wm": [], "probe_on_true_frames": []}
    for key, ids in points.items():
        if br[ids[0]]["meta"]["point_kind"] != "grasp":
            continue
        for i in ids:
            for j in ids:
                if lifted[i] and not lifted[j]:
                    pair_acc["wm"].append(float(pred_rise[i] > pred_rise[j]) + 0.5 * float(pred_rise[i] == pred_rise[j]))
                    pair_acc["probe_on_true_frames"].append(float(probe_true_rise[i] > probe_true_rise[j]))
    g_ids = [i for i, s in enumerate(br) if s["meta"]["point_kind"] == "grasp"]
    res["bowl"] = {"n_grasp_branches": len(g_ids), "n_lifted": int(lifted[g_ids].sum()),
                   "n_pairs_lifted_vs_not": len(pair_acc["wm"]),
                   "pair_acc_wm": round(float(np.mean(pair_acc["wm"])), 3) if pair_acc["wm"] else None,
                   "pair_acc_probe_on_true_frames": round(float(np.mean(pair_acc["probe_on_true_frames"])), 3) if pair_acc["wm"] else None,
                   "rise_corr_wm_vs_true": round(float(np.corrcoef(pred_rise[g_ids].cpu(), true_rise[g_ids].cpu())[0, 1]), 3),
                   "rise_corr_probe_true_frames_vs_true": round(float(np.corrcoef(probe_true_rise[g_ids].cpu(), true_rise[g_ids].cpu())[0, 1]), 3),
                   "lifted_acc_wm": round(float(((pred_rise[g_ids] >= LIFT_CM) == lifted[g_ids]).float().mean()), 3),
                   "lifted_acc_probe_true_frames": round(float(((probe_true_rise[g_ids] >= LIFT_CM) == lifted[g_ids]).float().mean()), 3),
                   "lifted_acc_always_majority": round(float(max(lifted[g_ids].float().mean(), 1 - lifted[g_ids].float().mean())), 3)}

    # 敏感度：块末（第 16 步），扰动 vs 对照
    ratio, cos = defaultdict(list), defaultdict(list)
    for key, ids in points.items():
        ctrl = [i for i in ids if br[i]["meta"]["branch_kind"] == "control"]
        if not ctrl:
            continue
        c0 = ctrl[0]
        for i in ids:
            if i == c0:
                continue
            dp = (pf[i, K - 1] - pf[c0, K - 1]).flatten(); dt = (tf[i, K - 1] - tf[c0, K - 1]).flatten()
            kd = br[i]["meta"]["branch_kind"]
            ratio[kd].append(float(dp.norm() / dt.norm().clamp(min=1e-6)))
            cos[kd].append(float(torch.nn.functional.cosine_similarity(dp, dt, dim=0)))
    res["sensitivity_k16"] = {k: {"n": len(v), "norm_ratio_median": round(float(np.median(v)), 3), "cos_median": round(float(np.median(cos[k])), 3)}
                              for k, v in sorted(ratio.items())}

    # 可信度（W9）
    if PF.shape[0] > 1:
        spread = (PF - pf[None]).pow(2).mean((-1, -2)).mean(0)                               # (B,48)
        err = e_img
        ks = slice(0, K)
        res["calibration"] = {"n_members": int(PF.shape[0]),
                              "spearman_spread_vs_error_k16": round(spearman(spread[:, ks].flatten().cpu().numpy(), err[:, ks].flatten().cpu().numpy()), 3),
                              "spearman_within_step_mean_k16": round(float(np.mean([spearman(spread[:, i].cpu().numpy(), err[:, i].cpu().numpy()) for i in range(K)])), 3),
                              "spread_by_step": spread.mean(0).cpu().numpy().round(4).tolist()}
        q = torch.quantile(spread[:, ks].flatten(), torch.tensor([0.25, 0.5, 0.75], device=D.dev))
        bins = torch.bucketize(spread[:, ks].flatten(), q)
        res["calibration"]["error_by_spread_quartile_k16"] = [round(float(err[:, ks].flatten()[bins == i].mean()), 4) for i in range(4)]
    return res


def main():
    """组织本文件执行流程：评估历史 WM v1 的多步误差、动作反事实、集成预测和可信度校准。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--ensemble", default="", help="逗号分隔的几个 ckpt，当作一个集成评估（W9）")
    ap.add_argument("--n-samples", type=int, default=0, help="扩散采样次数（默认用配置的 n_samples）")
    a = ap.parse_args()
    dev = "cuda"
    store, idx = wd.load_store()
    jobs = [[c] for c in a.ckpt] + ([a.ensemble.split(",")] if a.ensemble else [])
    REP.mkdir(parents=True, exist_ok=True)
    probe = None
    for names in jobs:
        loaded = [load(n, dev) for n in names]
        models = [m for m, _, _ in loaded]
        norm, ck = loaded[0][1], loaded[0][2]
        cfg = ck["cfg"]
        D = Data(store, idx, norm, dev)
        if probe is None:
            probe = bowl_probe(store, idx, norm)
            print("碗位置探针（验证选 λ）：", {k: v for k, v in probe.items() if k not in ("W", "xm", "ym")}, flush=True)
        n_s = a.n_samples or cfg["eval"]["n_samples"]
        out = {"models": names, "variant": ck["variant"], "best_val": [l[2]["best_val"] for l in loaded], "best_step": [l[2]["best_step"] for l in loaded],
               "probe": {k: v for k, v in probe.items() if k not in ("W", "xm", "ym")}}
        out["teacher_forced"] = teacher_forced(models, D, cfg)
        print("A", json.dumps(out["teacher_forced"], ensure_ascii=False), flush=True)
        out["demo_rollout"] = demo_rollouts(models, D, cfg)
        print("B", {m: (r["img_ratio_to_copy_by_step"][0], r["img_ratio_to_copy_by_step"][-1], r["first_step_worse_than_copy"]) for m, r in out["demo_rollout"].items()}, flush=True)
        out["branches"] = branch_tests(models, D, probe, cfg, n_s)
        bb = out["branches"]
        print("C", {"match": bb["match_acc"], "chance": bb["match_chance"], "bowl": bb["bowl"], "sens": bb["sensitivity_k16"],
                    "calib": {k: v for k, v in bb.get("calibration", {}).items() if "by_step" not in k}}, flush=True)
        tag = names[0] if len(names) == 1 else "ensemble_" + "+".join(names)
        (REP / f"eval_{tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        del models, loaded
        torch.cuda.empty_cache()


if __name__ == "__main__":
    try:
        main()
    except PauseRequested:
        print("收到“立即暂停”：评估中止，没写结果（恢复后重跑）", flush=True)
        sys.exit(PAUSE_EXIT)
