"""逐步重放示教并比较状态、图像及时间对齐，验证一个数据帧对应一个控制步。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/audit_replay_alignment.py --per-task 10

只读训练和验证分区（测试分区不碰）。输出 learning/reports/replay-alignment.json。
  1. 初始状态匹配：渲染每个任务 LIBERO 的 50 个官方初始状态（第三人称相机，旋转 180° 与示教一致），用同一个冻结 ResNet18
     编码，与每条示教第 0 帧的缓存特征比距离。最近的距离若远小于第二近，说明示教从（某个）官方初始状态出发。
  2. 重放：从匹配到的初始状态出发，把示教动作逐个送进仿真，比较末端位置轨迹与示教记录的状态。两种时间对齐假设：
       H1：数据集一帧 = 仿真一个控制步（每个动作执行 1 次）
       H2：数据集一帧 = 仿真两个控制步（每个动作执行 2 次，对应“20 Hz 仿真、10 fps 数据”）
     误差小、能复现成功的那个假设就是对的。同时比较重放画面与示教画面的特征相似度。
  3. 确定性：同一条示教用 H1 重放两次，看末端轨迹是否完全一样。
  4. 仿真速度：记录每秒能执行多少个控制步（含 256×256 渲染），用于估算扰动数据和强化学习的耗时。"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/denni/Job/learning/src")
import data_windows as dw
import encode_features as ef

ROOT = Path("/home/denni/Job")
FEAT = ROOT / "wm-robot-lab/data/features"
SUITE_ID = {34: 0, 38: 2}          # 数据集任务号 → LIBERO-Spatial 里的任务号（见 configs/tasks.yaml）


def make_env(suite_task_id, size):
    """创建用于对齐审计的双相机 LIBERO 仿真环境。"""
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    suite = benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
    task = suite.get_task(suite_task_id)
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(suite_task_id), camera_heights=size, camera_widths=size,
                             camera_names=["agentview"])
    env.seed(0)
    env.reset()
    if hasattr(env.env, "horizon"):
        env.env.horizon = 100000                                   # 避免 H2 的长重放撞到回合步数上限
    return env, suite.get_task_init_states(suite_task_id), task.name


def reset_to(env, init):
    """设置指定初始状态并清零回合计数，返回审计起点观测。"""
    obs = env.set_init_state(init)
    env.env.timestep, env.env.done = 0, False
    if obs is None:
        obs = env.env._get_observations(force_update=True)
    return obs


def success(env):
    """读取环境任务判定，旧接口不可用时按未成功处理。"""
    try:
        return bool(env.env._check_success())
    except Exception:
        return False


def img(obs):
    """将固定相机像素翻转到与示教缓存一致的方向。"""
    return np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])   # 旋转 180°，与示教画面方向一致


@torch.no_grad()
def encode(imgs, net, dev):
    """分批预处理并编码真实相机帧，返回 CPU 特征。"""
    x = torch.as_tensor(np.stack(imgs)).permute(0, 3, 1, 2)
    return torch.cat([net(ef.preprocess(x[i:i + 64], ef.DEFAULT_SIZE).to(dev)).cpu() for i in range(0, len(x), 64)]).numpy()


def replay(env, init, actions, repeat):
    """执行指定动作展开方式，收集位置、夹爪、画面及首次成功步。"""
    obs = reset_to(env, init)
    pos, grip, frames, done_at, steps = [obs["robot0_eef_pos"].copy()], [obs["robot0_gripper_qpos"].copy()], [img(obs)], None, 0
    t0 = time.perf_counter()
    for t, a in enumerate(actions):
        for _ in range(repeat):
            obs, _, _, _ = env.step(a)
            steps += 1
            if success(env):
                done_at = t
                break
        pos.append(obs["robot0_eef_pos"].copy()); grip.append(obs["robot0_gripper_qpos"].copy()); frames.append(img(obs))
        if done_at is not None:
            break                                                  # 成功后环境会拒绝继续执行，停在这里
    return np.array(pos), np.array(grip), frames, done_at, steps, time.perf_counter() - t0


def main():
    """组织本文件执行流程：逐步重放示教并比较状态、图像及时间对齐，验证一个数据帧对应一个控制步。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-task", type=int, default=10, help="每个任务重放多少条（取训练分区的前几条）")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = ef.build_visual_encoder().to(dev)
    table = dw.load_table()
    sp = json.loads((ROOT / "learning/data/manifests/splits.json").read_text(encoding="utf-8"))["tasks"]
    res = {"per_task": {}, "episodes": []}
    total_steps, total_sec = 0, 0.0

    for task, sid in SUITE_ID.items():
        env, inits, name = make_env(sid, 256)
        expected = {34: "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
                    38: "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate"}[task]
        assert name == expected, f"任务对不上：{name} != {expected}"
        # 1. 初始状态匹配
        init_imgs, init_pos = [], []
        for init in inits:
            obs = reset_to(env, init)
            init_imgs.append(img(obs)); init_pos.append(obs["robot0_eef_pos"].copy())
        Zi = encode(init_imgs, net, dev)
        eps = sorted(sp[str(task)]["train"] + sp[str(task)]["val"])
        match = {}
        for e in eps:
            z0 = np.load(FEAT / f"image_ep{e:04d}.npz")["features"][0]
            d = np.linalg.norm(Zi - z0, axis=1)
            o = np.argsort(d)
            match[e] = {"init": int(o[0]), "d1": float(d[o[0]]), "d2": float(d[o[1]]), "median": float(np.median(d))}
        ratios = [m["d1"] / m["d2"] for m in match.values()]
        used = [m["init"] for m in match.values()]
        res["per_task"][task] = {"suite_task_id": sid, "n_inits": len(inits), "n_episodes_matched": len(eps),
                                 "nearest_over_second_ratio": {"median": round(float(np.median(ratios)), 3), "max": round(float(np.max(ratios)), 3)},
                                 "nearest_dist_median": round(float(np.median([m["d1"] for m in match.values()])), 3),
                                 "all_dist_median": round(float(np.median([m["median"] for m in match.values()])), 3),
                                 "distinct_inits_used": len(set(used)),
                                 "init_eef_pos_spread_cm": round(float(np.ptp(np.array(init_pos), axis=0).max() * 100), 3)}
        print(f"任务 {task}：初始状态匹配", res["per_task"][task], flush=True)

        # 2. 重放（H1、H2）
        for k, e in enumerate(sorted(sp[str(task)]["train"])[: a.per_task]):
            r0, L = table.first_row[e], table.length[e]
            S, A = table.state[r0:r0 + L], table.action[r0:r0 + L]
            Z = np.load(FEAT / f"image_ep{e:04d}.npz")["features"]
            init = inits[match[e]["init"]]
            row = {"task": task, "episode": e, "length": int(L), "init": match[e]["init"], "match_ratio": round(match[e]["d1"] / match[e]["d2"], 3)}
            for label, rep in (("H1", 1), ("H2", 2)):
                pos, grip, frames, done_at, steps, sec = replay(env, init, A, rep)
                total_steps += steps; total_sec += sec
                n = min(len(pos), L)
                err = np.linalg.norm(pos[:n] - S[:n, :3], axis=1) * 100
                F = encode(frames[:n], net, dev)
                cos = (F * Z[:n]).sum(1) / (np.linalg.norm(F, axis=1) * np.linalg.norm(Z[:n], axis=1))
                row[label] = {"success": done_at is not None, "success_at_frame": done_at,
                              "eef_err_cm": {"start": round(float(err[0]), 2), "mean": round(float(err.mean()), 2),
                                             "at_quarter": round(float(err[n // 4]), 2), "at_half": round(float(err[n // 2]), 2),
                                             "end": round(float(err[-1]), 2)},
                              "gripper_qpos_err_mean": round(float(np.abs(grip[:n] - S[:n, 6:8]).mean()), 4),
                              "feature_cosine": {"mean": round(float(cos.mean()), 4), "min": round(float(cos.min()), 4)}}
            res["episodes"].append(row)
            print(f"  ep{e}: H1 成功={row['H1']['success']} 误差均值={row['H1']['eef_err_cm']['mean']}cm 余弦={row['H1']['feature_cosine']['mean']} | "
                  f"H2 成功={row['H2']['success']} 误差均值={row['H2']['eef_err_cm']['mean']}cm 余弦={row['H2']['feature_cosine']['mean']}", flush=True)
            if k == 0:                                             # 3. 确定性
                p1 = replay(env, init, A, 1)[0]
                p2 = replay(env, init, A, 1)[0]
                m = min(len(p1), len(p2))
                res["per_task"][task]["determinism_max_diff_cm"] = float(np.abs(p1[:m] - p2[:m]).max() * 100)
                print("  确定性：两次重放末端位置最大差（cm）", res["per_task"][task]["determinism_max_diff_cm"], flush=True)
        env.close()

    for label in ("H1", "H2"):
        rows = [r[label] for r in res["episodes"]]
        res[f"summary_{label}"] = {"success_rate": round(float(np.mean([r["success"] for r in rows])), 3),
                                   "eef_err_cm_mean_median": round(float(np.median([r["eef_err_cm"]["mean"] for r in rows])), 2),
                                   "eef_err_cm_end_median": round(float(np.median([r["eef_err_cm"]["end"] for r in rows])), 2),
                                   "feature_cosine_mean_median": round(float(np.median([r["feature_cosine"]["mean"] for r in rows])), 4)}
        print(label, res[f"summary_{label}"])
    res["sim_steps_per_second_with_256_render"] = round(total_steps / total_sec, 2)
    print("仿真速度（含 256×256 渲染）：每秒", res["sim_steps_per_second_with_256_render"], "步")
    out = ROOT / "learning/reports/replay-alignment.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("已写出", out)


if __name__ == "__main__":
    main()
