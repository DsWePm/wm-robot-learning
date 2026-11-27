"""比较历史闭环策略的成功率、配对差异和失败阶段。

用法（在 ~/Job/wm-robot-lab 下）：
    bash scripts/run.sh python ~/Job/learning/scripts/analyze_closed_loop.py
    bash scripts/run.sh python ~/Job/learning/scripts/analyze_closed_loop.py --dir ~/Job/learning/reports/closed-loop-bc --a pooled --b conv1x1

输出：<dir>/stats.json，并在终端打印摘要。"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def wilson(k, n, z=1.96):
    """根据成功次数与总次数计算二项成功率的 Wilson 区间。"""
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(p, 4), round(center - half, 4), round(center + half, 4)


def mcnemar(a, b):
    """统计同起点两策略的不一致结果，计算配对成功差异的检验概率。"""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10 = int((a & ~b).sum())   # A 成功、B 失败
    n01 = int((~a & b).sum())   # A 失败、B 成功
    m = n10 + n01
    if m == 0:
        return n10, n01, 1.0
    tail = sum(math.comb(m, i) for i in range(min(n10, n01) + 1)) * 0.5 ** m
    return n10, n01, round(min(1.0, 2 * tail), 4)


def main():
    """组织本文件执行流程：比较历史闭环策略的成功率、配对差异和失败阶段。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path.home() / "Job/learning/reports/closed-loop-bc"))
    ap.add_argument("--a", default="pooled")
    ap.add_argument("--b", default="conv1x1")
    ap.add_argument("--max-steps", type=int, default=220)
    ap.add_argument("--compare", default="", help="另一次评估的目录（例如场景摆放不固定的那次）：逐回合比较同一模型、同一初始状态的结果")
    args = ap.parse_args()
    d = Path(args.dir)

    rows = list(csv.DictReader(open(d / "episodes.csv", encoding="utf-8")))
    res = {}                                   # 索引为变体、种子、任务和初始状态；值为成功标记与执行步数。
    for r in rows:
        res[(r["variant"], int(r["seed"]), int(r["task"]), int(r["init"]))] = (int(r["success"]), int(r["steps"]))
    variants = sorted({k[0] for k in res})
    seeds = sorted({k[1] for k in res})
    tasks = sorted({k[2] for k in res})
    inits = sorted({k[3] for k in res})
    out = {"n_rows": len(rows), "variants": variants, "seeds": seeds, "tasks": tasks, "n_init": len(inits)}

    # 1) 成功率 + Wilson 区间（把同一变体 3 个种子的回合合在一起；注意回合之间不独立，区间偏窄）
    rate = {}
    for v in variants:
        e = {"overall": None, "per_task": {}, "per_seed": {}}
        ks = [res[k][0] for k in res if k[0] == v]
        e["overall"] = {"k": sum(ks), "n": len(ks), "p_lo_hi": wilson(sum(ks), len(ks))}
        for t in tasks:
            ks = [res[k][0] for k in res if k[0] == v and k[2] == t]
            e["per_task"][t] = {"k": sum(ks), "n": len(ks), "p_lo_hi": wilson(sum(ks), len(ks))}
        for s in seeds:
            for t in tasks:
                ks = [res[(v, s, t, i)][0] for i in inits]
                e["per_seed"][f"{s}_{t}"] = {"k": sum(ks), "n": len(ks), "p_lo_hi": wilson(sum(ks), len(ks))}
        seed_means = [np.mean([res[(v, s, t, i)][0] for t in tasks for i in inits]) for s in seeds]
        e["seed_means"] = [round(float(x), 4) for x in seed_means]
        e["seed_mean_std_ddof0"] = [round(float(np.mean(seed_means)), 4), round(float(np.std(seed_means)), 4)]
        rate[v] = e
    out["rate"] = rate

    # 2) 配对比较：同一 (种子, 任务, 初始状态) 上 A 与 B 的结果
    A, B = args.a, args.b
    pair = {}
    keys = [(s, t, i) for s in seeds for t in tasks for i in inits]
    a = [res[(A, *k)][0] for k in keys]
    b = [res[(B, *k)][0] for k in keys]
    n10, n01, p = mcnemar(a, b)
    pair["overall"] = {"A_only": n10, "B_only": n01, "both": int(sum(x and y for x, y in zip(a, b))),
                       "neither": int(sum((not x) and (not y) for x, y in zip(a, b))), "p": p}
    for t in tasks:
        kk = [k for k in keys if k[1] == t]
        n10, n01, p = mcnemar([res[(A, *k)][0] for k in kk], [res[(B, *k)][0] for k in kk])
        pair[f"task{t}"] = {"A_only": n10, "B_only": n01, "p": p}
    for s in seeds:
        kk = [k for k in keys if k[0] == s]
        n10, n01, p = mcnemar([res[(A, *k)][0] for k in kk], [res[(B, *k)][0] for k in kk])
        pair[f"seed{s}"] = {"A_only": n10, "B_only": n01, "p": p}
    seed_diff = [rate[B]["seed_means"][j] - rate[A]["seed_means"][j] for j in range(len(seeds))]
    pair["seed_mean_diff_B_minus_A"] = [round(x, 4) for x in seed_diff]
    out["paired"] = {"A": A, "B": B, **pair}

    # 3) 初始状态难度：每个 (任务, 初始状态) 被多少个模型（变体 × 种子）做成
    diff = {}
    for t in tasks:
        cnt = {i: sum(res[(v, s, t, i)][0] for v in variants for s in seeds) for i in inits}
        hist = np.bincount(list(cnt.values()), minlength=len(variants) * len(seeds) + 1).tolist()
        ca = [sum(res[(A, s, t, i)][0] for s in seeds) for i in inits]
        cb = [sum(res[(B, s, t, i)][0] for s in seeds) for i in inits]
        r = float(np.corrcoef(ca, cb)[0, 1]) if np.std(ca) > 0 and np.std(cb) > 0 else None
        diff[t] = {"hist_models_solved": hist, "never_solved": [i for i in inits if cnt[i] == 0],
                   "corr_A_B_per_init": None if r is None else round(r, 3)}
    # 同一变体内不同种子之间：同一个初始状态，种子 x 成功时种子 y 也成功的程度
    seed_agree = {}
    for v in variants:
        rs = []
        for j in range(len(seeds)):
            for jj in range(j + 1, len(seeds)):
                x = [res[(v, seeds[j], t, i)][0] for t in tasks for i in inits]
                y = [res[(v, seeds[jj], t, i)][0] for t in tasks for i in inits]
                rs.append(round(float(np.corrcoef(x, y)[0, 1]), 3))
        seed_agree[v] = rs
    out["init_difficulty"] = diff
    out["seed_pair_corr_same_variant"] = seed_agree

    # 4) 成功所需步数：只看成功回合；看有没有贴着上限成功的（上限是否卡住了成功）
    steps = {}
    for v in variants:
        for t in tasks:
            s = np.array([res[k][1] for k in res if k[0] == v and k[2] == t and res[k][0]])
            if len(s) == 0:
                steps[f"{v}_{t}"] = None
                continue
            steps[f"{v}_{t}"] = {"n": int(len(s)), "median": float(np.median(s)), "p90": float(np.percentile(s, 90)),
                                 "max": int(s.max()), "n_over_180": int((s > 180).sum())}
    out["steps_success"] = steps

    # 5) 与另一次评估逐回合比较：同一模型、同一初始状态，只有场景摆放（柜子、炉子的位置）不同
    if args.compare:
        other = {}
        for r in csv.DictReader(open(Path(args.compare) / "episodes.csv", encoding="utf-8")):
            other[(r["variant"], int(r["seed"]), int(r["task"]), int(r["init"]))] = int(r["success"])
        cmp = {}
        for v in variants:
            ks = [k for k in res if k[0] == v and k in other]
            x = np.array([res[k][0] for k in ks], dtype=int)
            y = np.array([other[k] for k in ks], dtype=int)
            px, py = x.mean(), y.mean()
            cmp[v] = {"n": len(ks), "this_k": int(x.sum()), "other_k": int(y.sum()), "both": int((x & y).sum()),
                      "neither": int(((1 - x) & (1 - y)).sum()), "only_this": int((x & (1 - y)).sum()),
                      "only_other": int(((1 - x) & y).sum()), "flip_rate": round(float((x != y).mean()), 4),
                      "flip_rate_if_independent": round(float(px * (1 - py) + py * (1 - px)), 4),
                      "p_success_here_given_success_there": round(float(x[y == 1].mean()), 4) if (y == 1).any() else None,
                      "mcnemar_this_vs_other": mcnemar(x, y)}
        out["compare"] = {"other_dir": args.compare, **cmp}

    (d / "stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
