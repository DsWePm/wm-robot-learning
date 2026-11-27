"""从示教或历史 BC 起点在仿真中采集 D4 动作扰动及对应真实后果。

cd ~/Job/wm-robot-lab
    # 冒烟：任务 34 训练分区的第 1 条示教
    bash scripts/run.sh python ~/Job/learning/scripts/collect_branches.py --tasks 34 --splits train --max-demos 1 --out /tmp/d4-smoke
    # 正式：按 (任务, 示教) 列表拆成 4 片并行
    bash scripts/run.sh python ~/Job/learning/scripts/collect_branches.py --shard 0 --n-shards 4

每条示教（任务 34、38 的训练、验证、测试分区全部，共 91 条）：
  1. 按起始末端位置匹配官方初始状态；固定物体摆放种子 = closed_loop.layout_seed(任务, 初始状态)。
  2. 在仿真里完整重放示教动作并记录（我们自己渲染的示教数据，供 WM 训练）。
  3. 从记录里取 3 个重放分支点（抓取前 2 个、松开前 1 个；没有松开时刻改为全程均匀），前缀不合理就重抽（最多 3 次）。
  4. 让 BC 策略（conv1x1，种子轮换）从同一初始状态跑一段，在其中均匀取 1 个分支点。
  5. 每个分支点 4 条分支：control、translate、gripper、其他一种；每条 = reset → 重放前缀 → 16 步动作块 → BC 接着跑 32 步。
     每条分支开始时核对：重放到分支点的状态与第 2 步记录的状态是否逐位相同（确定性检查）。
输出：<out>/<任务>/ep<示教>/{replay.npz, bc_prefix.npz, b<点>_<k>.npz}；<out>/manifest_shard<i>.csv。"""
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
import branching as br
import closed_loop as cl
import data_windows as dw
from eval_bc_closed_loop import CKPT, BCRunner, build_encoders

ROOT = Path("/home/denni/Job")
OBJ_KEYS = ["akita_black_bowl_1_pos", "akita_black_bowl_2_pos", "plate_1_pos", "glazed_rim_porcelain_ramekin_1_pos", "cookies_1_pos"]
BC_SEEDS = (7, 8, 9)
BC_SETTLE = 10                 # BC 跑分支点前先“不动”10 步（与 E1 一致）；重放示教不加（与 D1 一致）
BC_T_RANGE = (10, 100)         # BC 分支点在 BC 轨迹的第 10..100 步里均匀取（不含落稳的 10 步）


def step(env, a):
    """执行一个动作并解除环境结束标记，使固定长度分支能完整记录。"""
    obs, _, _, _ = env.step(np.asarray(a, dtype=np.float64))
    env.env.done = False       # LIBERO 在成功时把回合标成结束；分支要继续记录到 48 步，所以清掉
    return obs


class Recorder:
    def __init__(self):
        """建立相机、机械臂、物体、成功标记和动作的轨迹缓冲。"""
        self.img, self.state, self.obj, self.succ, self.act = [], [], [], [], []

    def add(self, env, obs, a=None):
        """保存一次真实观测和对应动作，保持所有轨迹字段同步。"""
        self.img.append(cl.obs_image(obs))
        self.state.append(cl.state_from_obs(obs))
        self.obj.append(np.stack([obs[k] for k in OBJ_KEYS]))
        self.succ.append(cl.success(env))
        if a is not None:
            self.act.append(np.asarray(a, dtype=np.float64))

    def save(self, path, **extra):
        """将已记录分支压缩保存为 NumPy 文件。"""
        np.savez_compressed(path, images=np.array(self.img, dtype=np.uint8), states=np.array(self.state),
                            objects=np.array(self.obj), success=np.array(self.succ), actions=np.array(self.act).reshape(-1, 7),
                            obj_keys=np.array(OBJ_KEYS), **extra)

    def arrays(self):
        """导出状态、物体位置和成功轨迹，供分支后果判定。"""
        return np.array(self.state), np.array(self.obj), np.array(self.succ)


def match_inits(env, task, inits):
    """重置各候选初始状态，返回其末端位置供匹配示教起点。"""
    return np.array([cl.reset_to(env, x, cl.layout_seed(task, k))["robot0_eef_pos"].copy() for k, x in enumerate(inits)])


def run_branch(env, init, layout, prefix, chunk, policy, ref_state, n_cont=br.CONT, policy_chunk=False):
    """reset → 重放前缀 → 动作块（或策略闭环 16 步）→ 策略接着跑 n_cont 步。返回 (Recorder, 前缀是否逐位相同, 实际执行的块)。"""
    obs = cl.reset_to(env, init, layout)
    for a in prefix:
        obs = step(env, a)
    bitexact = bool(np.array_equal(cl.state_from_obs(obs), ref_state))
    rec = Recorder()
    rec.add(env, obs)
    policy.reset()
    executed = []
    for i in range(br.CHUNK):
        a = policy.act(obs) if policy_chunk else chunk[i]
        obs = step(env, a)
        rec.add(env, obs, a)
        executed.append(np.asarray(a, dtype=np.float64))
    for _ in range(n_cont):
        a = policy.act(obs)
        obs = step(env, a)
        rec.add(env, obs, a)
    return rec, bitexact, np.array(executed)


def main():
    """组织本文件执行流程：从示教或历史 BC 起点在仿真中采集 D4 动作扰动及对应真实后果。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="34,38")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--max-demos", type=int, default=0, help="每个任务最多几条示教（0 = 全部）；冒烟测试用")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "wm-robot-lab/outputs/d4-branches"))
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    table = dw.load_table()
    sp = json.loads((ROOT / "learning/data/manifests/splits.json").read_text(encoding="utf-8"))["tasks"]
    tasks, splits = [int(t) for t in a.tasks.split(",")], a.splits.split(",")
    jobs = []
    for task in tasks:
        for s in splits:
            eps = sorted(sp[str(task)][s])
            for e in (eps[: a.max_demos] if a.max_demos else eps):
                jobs.append((task, s, e))
    jobs = jobs[a.shard::a.n_shards]
    print(f"本片 {len(jobs)} 条示教", flush=True)
    enc = build_encoders(dev)
    policies = {s: BCRunner(CKPT / f"conv1x1_seed{s}.pt", enc, dev) for s in BC_SEEDS}
    rows, t_start, envs = [], time.perf_counter(), {}
    mf = out / f"manifest_shard{a.shard}.csv"

    for j, (task, split, e) in enumerate(jobs):
        if task not in envs:
            env, inits = cl.make_env(task, 256)
            envs[task] = (env, inits, match_inits(env, task, inits))
        env, inits, P = envs[task]
        r0, L = table.first_row[e], table.length[e]
        A = table.action[r0:r0 + L]
        k_init = int(np.argmin(np.linalg.norm(P - table.state[r0, :3], axis=1)))
        init, layout = inits[k_init], cl.layout_seed(task, k_init)
        rng = np.random.default_rng([a.seed, task, e])
        d = out / str(task) / f"ep{e:04d}"
        d.mkdir(parents=True, exist_ok=True)
        base_meta = {"task": task, "split": split, "episode": e, "init": k_init, "layout_seed": layout, "length": int(L),
                     "init_match_cm": round(float(np.linalg.norm(P[k_init] - table.state[r0, :3])) * 100, 3)}

        # 2. 完整重放示教并记录
        obs = cl.reset_to(env, init, layout)
        rep = Recorder(); rep.add(env, obs)
        for act in A:
            obs = step(env, act)
            rep.add(env, obs, act)
        rep.save(d / "replay.npz")
        S_rep, O_rep, succ_rep = rep.arrays()
        grasp, release = br.gripper_keypoints(A)
        check = lambda kind, t: br.prefix_ok(kind, t, O_rep[:, 0], S_rep[:, :3], succ_rep, rest=br.REST_T)
        points = [dict(src="replay", kind=k, t=t, offset=o, reason=why, keypoint=(grasp if k == "grasp" else release if k == "release" else None))
                  for k, t, o, why in br.sample_points(L, grasp, release, rng, check)]

        # 4. BC 跑一段，取 1 个分支点
        bc_seed = BC_SEEDS[j % len(BC_SEEDS)]
        pol = policies[bc_seed]
        t_bc = int(rng.integers(BC_T_RANGE[0], BC_T_RANGE[1] + 1))
        obs = cl.reset_to(env, init, layout)
        bcr = Recorder(); bcr.add(env, obs)
        for _ in range(BC_SETTLE):
            obs = step(env, cl.NOOP); bcr.add(env, obs, cl.NOOP)
        pol.reset()
        for i in range(t_bc):
            act = pol.act(obs)
            obs = step(env, act); bcr.add(env, obs, act)
            if cl.success(env):
                break
        S_bc, O_bc, succ_bc = bcr.arrays()
        t_end = len(bcr.act)
        if succ_bc[-1]:
            t_end -= 1                                                  # 分支点不取已经成功的状态
        bcr.save(d / "bc_prefix.npz", bc_seed=bc_seed)
        A_bc = np.array(bcr.act)
        points.append(dict(src="bc", kind="bc", t=(t_end if t_end >= BC_SETTLE + BC_T_RANGE[0] else None), offset=None,
                           reason=("ok" if t_end >= BC_SETTLE + BC_T_RANGE[0] else "bc_success_too_early"), keypoint=None, bc_seed=bc_seed))

        # 5. 每个分支点 4 条分支
        for pi, pt in enumerate(points):
            meta = {**base_meta, "point": pi, "point_src": pt["src"], "point_kind": pt["kind"], "t": pt["t"], "offset": pt["offset"],
                    "keypoint": pt["keypoint"], "check": pt["reason"]}
            if pt["t"] is None:
                rows.append({**meta, "branch": -1, "kind": "skipped"}); continue
            t = pt["t"]
            if pt["src"] == "replay":
                prefix, ref, cont_seed = A[:t], S_rep[t], BC_SEEDS[(j + pi) % len(BC_SEEDS)]
                base_chunk, from_bc, z_rest = A[t:t + br.CHUNK], False, float(O_rep[br.REST_T, 0, 2])
            else:
                prefix, ref, cont_seed = A_bc[:t], S_bc[t], pt["bc_seed"]
                base_chunk, from_bc, z_rest = None, True, float(O_bc[BC_SETTLE, 0, 2])
            cont = policies[cont_seed]
            other = br.choose_other(rng, from_bc)
            kinds = ["control", "translate", "gripper", other]
            for bk, kind in enumerate(kinds):
                tb = time.perf_counter()
                if kind == "control" and from_bc or kind == "bc":
                    rec, bitexact, executed = run_branch(env, init, layout, prefix, None, cont, ref, policy_chunk=True)
                    params = {"policy_seed": cont_seed}
                    if kind == "control":
                        base_chunk = executed                          # BC 分支点：扰动以 BC 自己的 16 步为基础块
                else:
                    if kind == "control":
                        chunk, params = np.array(base_chunk), {}
                    else:
                        chunk, params = br.PERTURB[kind](base_chunk, rng)
                    rec, bitexact, _ = run_branch(env, init, layout, prefix, chunk, cont, ref)
                f = d / f"b{pi}_{bk}.npz"
                rec.save(f, prefix_len=t)
                S_b, O_b, succ_b = rec.arrays()
                oc = br.outcome(O_b[:, 0], O_b[:, 2], succ_b, z_rest)
                rows.append({**meta, "branch": bk, "kind": kind, "params": json.dumps(params, ensure_ascii=False), "cont_seed": cont_seed,
                             "prefix_bitexact": int(bitexact), **oc, "min_eef_z": round(float(S_b[:, 2].min()), 4),
                             "file": str(f.relative_to(out)), "seconds": round(time.perf_counter() - tb, 1)})
        el = time.perf_counter() - t_start
        print(f"[{j + 1}/{len(jobs)}] 任务{task} {split} ep{e}: 分支点 {[p['t'] for p in points]}（{[p['kind'] for p in points]}）"
              f"，已用 {el / 60:.1f} 分，预计还要 {el / (j + 1) * (len(jobs) - j - 1) / 60:.1f} 分", flush=True)
        with open(mf, "w", newline="", encoding="utf-8") as fh:              # 每条示教后重写一次，中断也不丢
            keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
            w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    for env, _, _ in envs.values():
        env.close()
    print("完成", mf, flush=True)


if __name__ == "__main__":
    main()
