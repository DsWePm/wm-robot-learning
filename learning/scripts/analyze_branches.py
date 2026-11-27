"""汇总 D4 扰动分支的覆盖、起点和后果，生成数据质量报告。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/analyze_branches.py
    bash scripts/run.sh python ~/Job/learning/scripts/analyze_branches.py --rerun 15     # 另外抽 15 条开环分支在仿真里重跑，核对逐位一致

输出：learning/reports/d4-branches/{manifest.csv, stats.json}。
“与对照的差别”：同一个分支点上，每条扰动分支和 control 分支比较——
  后果类别（抬起、到盘子上方、成功）是否不同；48 步结束时碗的位置、末端的位置相差多少厘米。"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/home/denni/Job")
DATA = ROOT / "wm-robot-lab/outputs/d4-branches"
REP = ROOT / "learning/reports/d4-branches"


def b(x):
    """把 CSV 中的布尔字符串或数字标记转换为布尔值。"""
    return str(x) in ("True", "1")


def main():
    """组织本文件执行流程：汇总 D4 扰动分支的覆盖、起点和后果，生成数据质量报告。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--rerun", type=int, default=0, help="抽多少条开环分支（control／translate／gripper）在仿真里重跑核对")
    a = ap.parse_args()
    data = Path(a.data)
    REP.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(data.glob("manifest_shard*.csv")):
        rows += list(csv.DictReader(open(f, encoding="utf-8")))
    keys = list(rows[0].keys())
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(REP / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)

    br_rows = [r for r in rows if r["kind"] != "skipped"]
    sk = [r for r in rows if r["kind"] == "skipped"]
    demos = {(r["task"], r["episode"]) for r in rows}
    out = {"n_demos": len(demos), "n_points_planned": len({(r["task"], r["episode"], r["point"]) for r in rows}),
           "n_points_skipped": len(sk), "skip_reasons": Counter(f"{r['point_kind']}:{r['check'].split('_')[0]}" for r in sk),
           "n_branches": len(br_rows),
           "branches_by_split_task": Counter(f"{r['split']}_{r['task']}" for r in br_rows),
           "prefix_bitexact": f"{sum(b(r['prefix_bitexact']) for r in br_rows)}/{len(br_rows)}",
           "seconds_per_branch_median": float(np.median([float(r["seconds"]) for r in br_rows])),
           "min_eef_z": {"min": min(float(r["min_eef_z"]) for r in br_rows),
                         "n_below_0.90": sum(float(r["min_eef_z"]) < 0.90 for r in br_rows)}}

    # 各类分支的后果
    by = defaultdict(list)
    for r in br_rows:
        by[(r["point_kind"], r["kind"])].append(r)
    out["outcome_by_point_and_kind"] = {
        f"{pk}|{k}": {"n": len(v), "lifted": round(np.mean([b(r["lifted"]) for r in v]), 3),
                      "over_plate": round(np.mean([b(r["over_plate"]) for r in v]), 3),
                      "success_any": round(np.mean([b(r["success_any"]) for r in v]), 3)}
        for (pk, k), v in sorted(by.items())}

    # 与同一分支点的 control 比较
    pts = defaultdict(dict)
    for r in br_rows:
        pts[(r["task"], r["episode"], r["point"])][r["kind"]] = r
    diff_cls, dist = defaultdict(list), defaultdict(list)
    for key, kinds in pts.items():
        c = kinds.get("control")
        if c is None:
            continue
        cz = np.load(data / c["file"])
        for k, r in kinds.items():
            if k == "control":
                continue
            cls = lambda x: (b(x["lifted"]), b(x["over_plate"]), b(x["success_any"]))
            pk = r["point_kind"]
            diff_cls[(pk, k)].append(cls(r) != cls(c))
            z = np.load(data / r["file"])
            dist[(pk, k)].append((float(np.linalg.norm(z["objects"][-1, 0] - cz["objects"][-1, 0]) * 100),
                                  float(np.linalg.norm(z["states"][-1, :3] - cz["states"][-1, :3]) * 100),
                                  float(np.linalg.norm(z["states"][16, :3] - cz["states"][16, :3]) * 100)))
    out["vs_control"] = {}
    for key in sorted(diff_cls):
        dd = np.array(dist[key])
        out["vs_control"][f"{key[0]}|{key[1]}"] = {
            "n": len(diff_cls[key]), "outcome_class_differs": round(float(np.mean(diff_cls[key])), 3),
            "bowl_final_diff_cm_median": round(float(np.median(dd[:, 0])), 2),
            "eef_final_diff_cm_median": round(float(np.median(dd[:, 1])), 2),
            "eef_diff_after_chunk_cm_median": round(float(np.median(dd[:, 2])), 2)}

    # 每个分支点：有没有至少一条扰动分支的后果类别与 control 不同；一个点上出现了几种后果类别
    cls_of = lambda x: (b(x["lifted"]), b(x["over_plate"]), b(x["success_any"]))
    per_kind = defaultdict(lambda: [[], []])
    for key, kinds in pts.items():
        c = kinds.get("control")
        if c is None:
            continue
        pk = c["point_kind"]
        per_kind[pk][0].append(any(cls_of(r) != cls_of(c) for k, r in kinds.items() if k != "control"))
        per_kind[pk][1].append(len({cls_of(r) for r in kinds.values()}))
    out["per_point"] = {pk: {"points": len(v[0]), "share_with_any_outcome_diff": round(float(np.mean(v[0])), 3),
                             "mean_distinct_outcome_classes": round(float(np.mean(v[1])), 2)} for pk, v in sorted(per_kind.items())}

    # 抽查：开环分支重跑，核对逐位一致
    if a.rerun:
        sys.path.insert(0, str(ROOT / "learning/src"))
        import closed_loop as cl
        rng = np.random.default_rng(0)
        cand = [r for r in br_rows if r["kind"] in ("control", "translate", "gripper") and r["point_src"] == "replay"]
        pick = [cand[i] for i in rng.choice(len(cand), size=min(a.rerun, len(cand)), replace=False)]
        res, envs = [], {}
        for r in sorted(pick, key=lambda x: x["task"]):
            task = int(r["task"])
            if task not in envs:
                envs[task] = cl.make_env(task, 256)
            env, inits = envs[task]
            rep = np.load(data / str(task) / f"ep{int(r['episode']):04d}" / "replay.npz")
            z = np.load(data / r["file"])
            t = int(r["t"])
            obs = cl.reset_to(env, inits[int(r["init"])], int(r["layout_seed"]))
            for act in rep["actions"][:t]:
                obs, *_ = env.step(act); env.env.done = False
            st = [cl.state_from_obs(obs)]
            for act in z["actions"][:16]:
                obs, *_ = env.step(act); env.env.done = False
                st.append(cl.state_from_obs(obs))
            res.append(bool(np.array_equal(np.array(st), z["states"][:17])))
        out["rerun_open_loop_bitexact"] = f"{sum(res)}/{len(res)}"

    (REP / "stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
