"""核对示教初始状态匹配与仿真重放的确定性，比较重复重放的位置差异。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/audit_init_match_determinism.py

只读训练和验证分区。输出 learning/reports/init-match-determinism.json。
  1. 每个任务 50 个官方初始状态的末端位置 vs 每条示教第 0 帧记录的末端位置：最近距离若接近 0，说明示教从官方初始状态出发。
  2. 用这样匹配到的初始状态重放（每帧 = 一个控制步，D1 已验证），看误差和成功率是否比按画面匹配更好。
  3. 确定性：同一条示教连续重放 3 次，三种“回到初始状态”的方式：
       A 只调用 set_init_state；B 先 env.reset() 再 set_init_state；C 同 A，另把 MuJoCo 的 qacc_warmstart 清零。"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/denni/Job/learning/src")
sys.path.insert(0, "/home/denni/Job/learning/scripts")
import data_windows as dw
from audit_replay_alignment import SUITE_ID, make_env, reset_to, success

ROOT = Path("/home/denni/Job")


def replay_pos(env, init, actions, mode):
    """按指定复位方式恢复初始状态并重放动作，返回逐步末端位置。"""
    if mode == "B":
        env.reset()
    obs = reset_to(env, init)
    if mode == "C":
        env.env.sim.data.qacc_warmstart[:] = 0
    pos, done_at = [obs["robot0_eef_pos"].copy()], None
    for t, a in enumerate(actions):
        obs, _, _, _ = env.step(a)
        pos.append(obs["robot0_eef_pos"].copy())
        if success(env):
            done_at = t
            break
    return np.array(pos), done_at


def main():
    """组织本文件执行流程：核对示教初始状态匹配与仿真重放的确定性，比较重复重放的位置差异。"""
    table = dw.load_table()
    sp = json.loads((ROOT / "learning/data/manifests/splits.json").read_text(encoding="utf-8"))["tasks"]
    res = {}
    for task, sid in SUITE_ID.items():
        env, inits, _ = make_env(sid, 128)
        P = np.array([reset_to(env, init)["robot0_eef_pos"].copy() for init in inits])
        eps = sorted(sp[str(task)]["train"] + sp[str(task)]["val"])
        d1s, d2s, chosen = [], [], {}
        for e in eps:
            s0 = table.state[table.first_row[e], :3]
            d = np.linalg.norm(P - s0, axis=1) * 100
            o = np.argsort(d)
            d1s.append(d[o[0]]); d2s.append(d[o[1]]); chosen[e] = int(o[0])
        r = {"nearest_eef_dist_cm": {"median": round(float(np.median(d1s)), 3), "max": round(float(np.max(d1s)), 3), "min": round(float(np.min(d1s)), 3)},
             "second_eef_dist_cm_median": round(float(np.median(d2s)), 3), "distinct_inits_used": len(set(chosen.values())), "n_episodes": len(eps)}
        print(f"任务 {task} 按末端位置匹配：", r, flush=True)

        rows = []
        for e in sorted(sp[str(task)]["train"])[:10]:
            r0, L = table.first_row[e], table.length[e]
            S, A = table.state[r0:r0 + L], table.action[r0:r0 + L]
            pos, done_at = replay_pos(env, inits[chosen[e]], A, "A")
            n = min(len(pos), L)
            err = np.linalg.norm(pos[:n] - S[:n, :3], axis=1) * 100
            rows.append({"episode": e, "init": chosen[e], "start_cm": round(float(err[0]), 3), "mean_cm": round(float(err.mean()), 2),
                         "end_cm": round(float(err[-1]), 2), "success": done_at is not None})
            print("  ", rows[-1], flush=True)
        r["replay_with_eef_match"] = {"rows": rows, "success_rate": float(np.mean([x["success"] for x in rows])),
                                      "mean_err_cm_median": float(np.median([x["mean_cm"] for x in rows]))}

        e = sorted(sp[str(task)]["train"])[0]
        r0, L = table.first_row[e], table.length[e]
        A = table.action[r0:r0 + L]
        det = {}
        for mode in ("A", "B", "C"):
            runs = [replay_pos(env, inits[chosen[e]], A, mode)[0] for _ in range(3)]
            m = min(len(x) for x in runs)
            det[mode] = round(float(max(np.abs(runs[i][:m] - runs[j][:m]).max() for i in range(3) for j in range(i + 1, 3)) * 100), 4)
        r["determinism_max_diff_cm"] = {"episode": e, **det}
        print(f"  确定性（三次重放末端位置最大差，cm）：", r["determinism_max_diff_cm"], flush=True)
        res[task] = r
        env.close()
    out = ROOT / "learning/reports/init-match-determinism.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("已写出", out)


if __name__ == "__main__":
    main()
