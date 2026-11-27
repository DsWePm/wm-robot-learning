"""在 LIBERO 中运行历史 BC 策略，记录动作、成功率、轨迹和可选录像。

cd ~/Job/wm-robot-lab
    # 1) 训练并保存模型（每个变体 3 个种子，各约 3 秒）
    bash scripts/run.sh python ~/Job/learning/scripts/run_spatial_bc.py --variants pooled,conv1x1 --save-dir ~/Job/wm-robot-lab/outputs/closed-loop-bc/ckpt
    # 2) 冒烟测试：核对状态约定 + 每个任务 2 个初始状态
    bash scripts/run.sh python ~/Job/learning/scripts/eval_bc_closed_loop.py --check-state --seeds 7 --n-init 2 --video 1 --tag smoke
    # 3) 正式评估（E1 协议：每个任务 50 个官方初始状态 × 3 个种子）
    bash scripts/run.sh python ~/Job/learning/scripts/eval_bc_closed_loop.py --video 2

E1 协议（2026-11-11 用户同意）：每个任务用 LIBERO 的 50 个官方初始状态各跑 1 次；3 个训练种子；指标：成功率、成功所需步数。
回合上限 220 步（示教长度中位数 109、最长 168）；开始前执行 10 步“不动”让物体落稳。
策略的输入与训练时一致：第三人称相机画面旋转 180°，渲染 256×256 再按缓存特征的预处理缩到 128；状态 8 维。
夹爪：网络输出连续值，> 0 视为闭合（+1），否则张开（−1）。
固定物体（柜子、炉子）的摆放：每个 (任务, 初始状态) 用固定种子（--layout-base，默认 0），所有变体和种子看到同一个场景，结果可复现。
输出：learning/reports/closed-loop-bc[-tag]/（metrics.json、episodes.csv），视频在 wm-robot-lab/outputs/closed-loop-bc/videos/。"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/denni/Job/learning/src")
sys.path.insert(0, "/home/denni/Job/learning/scripts")
import bc_policy as bp
from run_monitor import RunLogger
import closed_loop as cl
import data_windows as dw
import encode_features as ef
from run_spatial_bc import Conv1x1Policy

ROOT = Path("/home/denni/Job")
CKPT = ROOT / "wm-robot-lab/outputs/closed-loop-bc/ckpt"
VID = ROOT / "wm-robot-lab/outputs/closed-loop-bc/videos"


class BCRunner:
    """把保存的 BC 模型包装成闭环策略：画面 → 冻结 ResNet18（池化或空间）→ 拼上状态 → 标准化 → 网络 → 还原动作。"""

    def __init__(self, ckpt_path, encoders, dev):
        """加载历史 BC 权重和标准化器，选择匹配的池化或空间视觉编码器。"""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.variant, self.dev = ck["variant"], dev
        self.spatial = self.variant in ("flat", "conv1x1", "flat_perdim")
        self.model = (Conv1x1Policy() if self.variant == "conv1x1" else bp.BCPolicy(8192 + 8 if self.spatial else 520))
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(dev).eval()
        self.norm = bp.Normalizer.from_state_dict(ck["normalizer"])
        self.encoder = encoders["spatial" if self.spatial else "pooled"]
        self.best_val, self.best_step = ck["best_val"], ck["best_step"]

    def reset(self):
        """提供公共策略接口需要的复位钩子；该无记忆 BC 没有待清空状态。"""
        pass

    @torch.no_grad()
    def act(self, obs):
        """编码当前真实画面和机械臂状态，输出还原并裁剪后的七维动作。"""
        x = torch.as_tensor(cl.obs_image(obs)[None]).permute(0, 3, 1, 2)
        z = self.encoder(ef.preprocess(x, ef.DEFAULT_SIZE).to(self.dev)).flatten(1).cpu().double()
        s = torch.as_tensor(cl.state_from_obs(obs))[None]
        o = self.norm.norm_obs(torch.cat([z, s], 1).float())
        a = self.norm.denorm_action(self.model(o.to(self.dev)).cpu()).numpy()[0].astype(np.float64)
        a[6] = 1.0 if a[6] > 0 else -1.0
        return np.clip(a, -1.0, 1.0)


def build_encoders(dev):
    """构造冻结的池化与空间编码器，供不同历史策略共用。"""
    pooled = ef.build_visual_encoder().to(dev)
    spatial = ef.build_visual_encoder()
    spatial.avgpool = torch.nn.Identity()                      # 与 run_spatial_bc.py 缓存空间特征时一致
    return {"pooled": pooled, "spatial": spatial.to(dev)}


def check_state(table, splits):
    """核对 state_from_obs 与数据集 observation.state 的约定：按起始末端位置匹配初始状态，重放第一条训练示教，逐维比较。"""
    out = {}
    for task in cl.SUITE_ID:
        env, inits = cl.make_env(task, 128)
        e = sorted(splits[str(task)]["train"])[0]
        r0, L = table.first_row[e], table.length[e]
        S, A = table.state[r0:r0 + L], table.action[r0:r0 + L]
        P = np.array([cl.reset_to(env, init)["robot0_eef_pos"] for init in inits])
        init = inits[int(np.argmin(np.linalg.norm(P - S[0, :3], axis=1)))]
        obs = cl.reset_to(env, init)
        sim = [cl.state_from_obs(obs)]
        for a in A[:-1]:
            obs, _, _, _ = env.step(a)
            sim.append(cl.state_from_obs(obs))
            if cl.success(env):
                break
        sim = np.array(sim)
        n = len(sim)
        out[task] = {"episode": e, "steps_compared": n,
                     "pos_err_cm_mean": round(float(np.linalg.norm(sim[:, :3] - S[:n, :3], axis=1).mean() * 100), 3),
                     "axisangle_abs_err_mean": [round(float(v), 4) for v in np.abs(sim[:, 3:6] - S[:n, 3:6]).mean(0)],
                     "axisangle_dataset_range": [[round(float(v), 3) for v in S[:n, 3:6].min(0)], [round(float(v), 3) for v in S[:n, 3:6].max(0)]],
                     "gripper_abs_err_mean": round(float(np.abs(sim[:, 6:8] - S[:n, 6:8]).mean()), 5)}
        print(f"状态约定核对 任务 {task}：", out[task], flush=True)
        env.close()
    return out


def main():
    """组织本文件执行流程：在 LIBERO 中运行历史 BC 策略，记录动作、成功率、轨迹和可选录像。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="pooled,conv1x1")
    ap.add_argument("--seeds", default="7,8,9")
    ap.add_argument("--tasks", default="34,38")
    ap.add_argument("--n-init", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=220)
    ap.add_argument("--settle", type=int, default=10)
    ap.add_argument("--video", type=int, default=2, help="每个 (变体, 任务) 用第一个种子录前几个回合的视频")
    ap.add_argument("--check-state", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--layout-base", type=int, default=0,
                    help="固定物体摆放种子的基数；-1 表示不固定（与 LIBERO 官方评估相同，2026-11-11 第一次正式评估用的就是 -1）")
    ap.add_argument("--out", default="", help="结果目录；默认 learning/reports/closed-loop-bc[-tag]")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rep = Path(a.out) if a.out else ROOT / f"learning/reports/closed-loop-bc{'-' + a.tag if a.tag else ''}"
    rep.mkdir(parents=True, exist_ok=True)
    VID.mkdir(parents=True, exist_ok=True)
    splits = json.loads((ROOT / "learning/data/manifests/splits.json").read_text(encoding="utf-8"))["tasks"]
    res = {"protocol": {k: getattr(a, k) for k in ("variants", "seeds", "tasks", "n_init", "max_steps", "settle", "layout_base")}}
    if a.check_state:
        res["state_check"] = check_state(dw.load_table(), splits)

    encoders = build_encoders(dev)
    variants, seeds, tasks = a.variants.split(","), [int(s) for s in a.seeds.split(",")], [int(t) for t in a.tasks.split(",")]
    runners = {(v, s): BCRunner(CKPT / f"{v}_seed{s}.pt", encoders, dev) for v in variants for s in seeds}
    res["checkpoints"] = {f"{v}_seed{s}": {"best_val": round(r.best_val, 4), "best_step": r.best_step} for (v, s), r in runners.items()}
    rows, t_start, n_total, n_done = [], time.perf_counter(), len(tasks) * len(variants) * len(seeds) * a.n_init, 0
    # 监视网页（monitor_server.py）：进度按回合计；每 10 个回合记一次各变体到目前为止的成功率（图里每个变体一条线）
    mon = RunLogger(f"closed-loop/{a.tag or 'bc'}", total=n_total, unit="回合", group="closed-loop",
                    meta={"variants": a.variants, "seeds": a.seeds, "tasks": a.tasks, "n_init": a.n_init, "layout_base": a.layout_base})
    for task in tasks:
        env, inits = cl.make_env(task, 256)
        for v in variants:
            for s in seeds:
                for i in range(a.n_init):
                    rec = s == seeds[0] and i < a.video
                    ls = cl.layout_seed(task, i, a.layout_base) if a.layout_base >= 0 else None
                    r = cl.run_episode(env, inits[i], runners[(v, s)], a.max_steps, a.settle, record=rec, layout_seed=ls)
                    rows.append({"variant": v, "seed": s, "task": task, "init": i, "success": int(r["success"]), "steps": r["steps"],
                                 "seconds": round(r["seconds"], 2), "layout_seed": -1 if ls is None else ls})
                    if rec:
                        try:
                            import imageio
                            imageio.mimsave(VID / f"{a.tag + '_' if a.tag else ''}{v}_task{task}_init{i}_{'success' if r['success'] else 'fail'}.mp4",
                                            r["frames"], fps=20)
                        except Exception as ex:
                            print("视频保存失败（不影响结果）：", ex, flush=True)
                    n_done += 1
                    el = time.perf_counter() - t_start
                    mon.progress(n_done)
                    if n_done % 10 == 0 or n_done == n_total:
                        mon.log(n_done, {**{f"{vv}/success_rate": float(np.mean([q["success"] for q in rows if q["variant"] == vv]))
                                            for vv in variants if any(q["variant"] == vv for q in rows)},
                                         "episodes_per_min": n_done / (el / 60)}, note=f"任务 {task}，{v} 种子 {s}")
                    print(f"[{n_done}/{n_total}] {v} 种子{s} 任务{task} 初始{i}: {'成功' if r['success'] else '失败'} {r['steps']} 步 "
                          f"（已用 {el / 60:.1f} 分，预计还要 {el / n_done * (n_total - n_done) / 60:.1f} 分）", flush=True)
        env.close()

    summ = {}
    for v in variants:
        per_seed = []
        for s in seeds:
            sr = {t: float(np.mean([r["success"] for r in rows if r["variant"] == v and r["seed"] == s and r["task"] == t])) for t in tasks}
            per_seed.append({"seed": s, "per_task": sr, "mean_over_tasks": float(np.mean(list(sr.values())))})
        means = [p["mean_over_tasks"] for p in per_seed]
        steps = [r["steps"] for r in rows if r["variant"] == v and r["success"]]
        summ[v] = {"success_rate_mean_over_seeds": round(float(np.mean(means)), 4), "success_rate_std_over_seeds": round(float(np.std(means)), 4),
                   "per_task_mean_over_seeds": {t: round(float(np.mean([p["per_task"][t] for p in per_seed])), 4) for t in tasks},
                   "per_seed": per_seed, "steps_to_success_median": float(np.median(steps)) if steps else None,
                   "n_episodes": len([r for r in rows if r["variant"] == v])}
        print(f"{v}: 成功率 {summ[v]['success_rate_mean_over_seeds']:.3f} ± {summ[v]['success_rate_std_over_seeds']:.3f}，"
              f"各任务 {summ[v]['per_task_mean_over_seeds']}，成功所需步数中位数 {summ[v]['steps_to_success_median']}", flush=True)
    res["summary"] = summ
    mon.finish("done", summary={v: summ[v]["success_rate_mean_over_seeds"] for v in variants})
    res["sim_policy_steps_per_second"] = round(sum(r["steps"] for r in rows) / max(1e-9, sum(r["seconds"] for r in rows)), 2)
    (rep / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(rep / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("已写出", rep, "；策略 + 仿真每秒", res["sim_policy_steps_per_second"], "步")


if __name__ == "__main__":
    main()
