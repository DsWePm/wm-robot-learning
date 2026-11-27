"""为历史 BC 闭环失败分类，记录接近、抓取和搬运阶段的真实位置与接触证据。

把每个回合归到一个阶段；并核对重放结果（成功与否、步数）是否与正式评估的 episodes.csv 完全一致（跨进程可复现）。

两个任务的目标都是 (On akita_black_bowl_1 plate_1)。阶段（按顺序判断，阈值是经验值，见 THRESH）：
  success         成功
  wrong_bowl      另一只碗被抬起（抓错碗），而目标碗没被抬起
  no_lift         目标碗从未被抬起超过 3 cm（没抓起来：没够到、没抓住、抓空）
  lift_not_over   目标碗抬起过，但在抬起状态下从没到过盘子上方（水平距离 < 6 cm）——抓起后掉了或送错方向
  over_not_placed 抬着目标碗到过盘子上方，但最后没有成功放上去（悬停不放、放偏、松手太早或太晚）

用法（在 ~/Job/wm-robot-lab 下）：
    bash scripts/run.sh python ~/Job/learning/scripts/diagnose_closed_loop_failures.py --tasks 38 --variants pooled --seeds 7 --out /tmp/x
输出：<out>/stages.csv（每回合一行）与 <out>/summary.json。"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/denni/Job/learning/src")
sys.path.insert(0, "/home/denni/Job/learning/scripts")
import closed_loop as cl
from eval_bc_closed_loop import CKPT, BCRunner, build_encoders

THRESH = {"lift_m": 0.03, "over_plate_xy_m": 0.06, "carry_lift_m": 0.02}
TARGET, OTHER, PLATE = "akita_black_bowl_1_pos", "akita_black_bowl_2_pos", "plate_1_pos"


def classify(log, success):
    """根据碗、手和其他物体的真实轨迹，为既有 BC 回合标注失败阶段。"""
    b = np.array(log["bowl"]); o = np.array(log["other"]); p = np.array(log["plate"])
    lift = b[:, 2] - b[0, 2]
    lift_other = o[:, 2] - o[0, 2]
    xy = np.linalg.norm(b[:, :2] - p[:, :2], axis=1)
    info = {"max_lift_cm": round(float(lift.max()) * 100, 1), "max_lift_other_cm": round(float(lift_other.max()) * 100, 1),
            "min_xy_to_plate_cm_while_lifted": round(float(xy[lift > THRESH["carry_lift_m"]].min()) * 100, 1)
            if (lift > THRESH["carry_lift_m"]).any() else None,
            "final_xy_to_plate_cm": round(float(xy[-1]) * 100, 1), "final_bowl_height_cm": round(float(lift[-1]) * 100, 1)}
    if success:
        return "success", info
    if lift.max() < THRESH["lift_m"] and lift_other.max() >= THRESH["lift_m"]:
        return "wrong_bowl", info
    if lift.max() < THRESH["lift_m"]:
        return "no_lift", info
    carried_over = ((lift > THRESH["carry_lift_m"]) & (xy < THRESH["over_plate_xy_m"])).any()
    return ("over_not_placed" if carried_over else "lift_not_over"), info


def main():
    """组织本文件执行流程：为历史 BC 闭环失败分类，记录接近、抓取和搬运阶段的真实位置与接触证据。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="pooled,conv1x1")
    ap.add_argument("--seeds", default="7,8,9")
    ap.add_argument("--tasks", default="34,38")
    ap.add_argument("--n-init", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=220)
    ap.add_argument("--settle", type=int, default=10)
    ap.add_argument("--layout-base", type=int, default=0)
    ap.add_argument("--episodes-csv", default=str(Path.home() / "Job/learning/reports/closed-loop-bc/episodes.csv"),
                    help="正式评估的结果，用来核对重放是否逐个一致")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ref = {}
    if Path(a.episodes_csv).exists():
        for r in csv.DictReader(open(a.episodes_csv, encoding="utf-8")):
            ref[(r["variant"], int(r["seed"]), int(r["task"]), int(r["init"]))] = (int(r["success"]), int(r["steps"]))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = build_encoders(dev)
    variants, seeds, tasks = a.variants.split(","), [int(s) for s in a.seeds.split(",")], [int(t) for t in a.tasks.split(",")]
    rows = []
    for task in tasks:
        env, inits = cl.make_env(task, 256)
        for v in variants:
            for s in seeds:
                runner = BCRunner(CKPT / f"{v}_seed{s}.pt", enc, dev)
                for i in range(a.n_init):
                    log = {"bowl": [], "other": [], "plate": []}

                    def on_step(t, obs, act):
                        """逐控制步记录目标物体、干扰物体和末端位置及接触信息。"""
                        log["bowl"].append(obs[TARGET].copy()); log["other"].append(obs[OTHER].copy()); log["plate"].append(obs[PLATE].copy())

                    r = cl.run_episode(env, inits[i], runner, a.max_steps, a.settle, layout_seed=cl.layout_seed(task, i, a.layout_base),
                                       on_step=on_step)
                    stage, info = classify(log, r["success"])
                    k = (v, s, task, i)
                    match = None if k not in ref else (ref[k] == (int(r["success"]), r["steps"]))
                    rows.append({"variant": v, "seed": s, "task": task, "init": i, "success": int(r["success"]), "steps": r["steps"],
                                 "stage": stage, "matches_eval": match, **info})
                    print(f"{v} 种子{s} 任务{task} 初始{i}: {stage}（与正式评估一致：{match}）", flush=True)
        env.close()
    with open(out / "stages.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    summ = {"thresholds": THRESH, "n": len(rows), "n_compared": sum(r["matches_eval"] is not None for r in rows),
            "n_mismatch": sum(r["matches_eval"] is False for r in rows), "by_variant_task": {}}
    for v in variants:
        for t in tasks:
            rr = [r for r in rows if r["variant"] == v and r["task"] == t]
            summ["by_variant_task"][f"{v}_{t}"] = {st: sum(r["stage"] == st for r in rr)
                                                   for st in ("success", "wrong_bowl", "no_lift", "lift_not_over", "over_not_placed")}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
