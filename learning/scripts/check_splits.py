"""检查训练、验证和测试回合互斥、窗口边界及统计量只来自训练分区。

bash scripts/run.sh python /home/denni/Job/learning/scripts/check_splits.py
有任何一项失败，退出码为 1。"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/denni/Job/learning/src")
import data_windows as dw

M = Path("/home/denni/Job/learning/data/manifests")
splits = json.loads((M / "splits.json").read_text(encoding="utf-8"))
stats = json.loads((M / "train_stats.json").read_text(encoding="utf-8"))
table = dw.load_table()
by_task = table.episodes_by_task()
results = []


def check(name, ok, detail=""):
    """检查给定条件并记录结果；失败时保留诊断提示。"""
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def parts_of(sp):
    """把按任务保存的划分合并为训练、验证和测试回合集合。"""
    return {k: {e for t in sp.values() for e in t[k]} for k in ("train", "val", "test")}


def disjoint_and_complete(sp):
    """核对各分区互不重叠，且合并后覆盖原有全部回合。"""
    p = parts_of(sp)
    all_eps = {e for v in by_task.values() for e in v}
    ok_disjoint = not (p["train"] & p["val"]) and not (p["train"] & p["test"]) and not (p["val"] & p["test"])
    ok_complete = (p["train"] | p["val"] | p["test"]) == all_eps
    return ok_disjoint, ok_complete


tasks_sp = {int(t): v for t, v in splits["tasks"].items()}
print("== 1. 划分")
ok_d, ok_c = disjoint_and_complete(tasks_sp)
check("train / val / test 的 episode 两两无交集", ok_d)
check("三个分区合起来正好是两个任务的全部 episode，没有遗漏", ok_c, f"共 {sum(len(v) for v in by_task.values())} 个")
check("每个任务都至少有 1 个验证和 1 个测试 episode", all(len(v["val"]) >= 1 and len(v["test"]) >= 1 for v in tasks_sp.values()),
      str({t: {k: len(v[k]) for k in ("train", "val", "test")} for t, v in tasks_sp.items()}))
check("分区内的 episode 确实属于对应任务", all(set(v[k]) <= set(by_task[t]) for t, v in tasks_sp.items() for k in ("train", "val", "test")))
regen = dw.split_episodes(by_task, splits["meta"]["seed"], splits["meta"]["ratios"]["val"], splits["meta"]["ratios"]["test"])
check("同一个种子重新划分，得到与 splits.json 完全相同的分区（可复现）", all(regen[t][k] == tasks_sp[t][k] for t in regen for k in ("train", "val", "test")))

print("\n== 2. 窗口（单步 H=1 与 H=5）")
for H in (1, 5):
    for part in ("train", "val", "test"):
        eps = sorted(parts_of(tasks_sp)[part])
        st = dw.window_starts(table, eps, H)
        expected = sum(max(0, table.length[e] - H) for e in eps)
        in_eps = np.isin(table.episode[st], eps) & np.isin(table.episode[st + H], eps)
        same_ep = table.episode[st] == table.episode[st + H]
        exact = table.frame[st + H] - table.frame[st] == H
        in_bounds = st.max() + H < len(table.episode)
        # 完备性：分区内凡是 t 与 t+H 同属一个 episode 的行，都应当是窗口起点
        rows = np.where(np.isin(table.episode, eps))[0]
        rows = rows[rows + H < len(table.episode)]
        should = rows[table.episode[rows] == table.episode[rows + H]]
        check(f"H={H} {part}：窗口数 = Σ(L-H)，且与暴力枚举一致", len(st) == expected and set(st) == set(should), f"{len(st)} 个")
        check(f"H={H} {part}：窗口的起点和终点都在本分区内、同一个 episode、帧号差恰为 H、不越界", in_eps.all() and same_ep.all() and exact.all() and in_bounds)
    last_e = max(parts_of(tasks_sp)["train"])
    st = dw.window_starts(table, [last_e], H)
    check(f"H={H}：每个 episode 最后一个起点是 L-1-H（最后 H 行不当起点）", st[-1] - table.first_row[last_e] == table.length[last_e] - 1 - H)

print("\n== 3. 统计量只来自训练分区")
train_eps = parts_of(tasks_sp)["train"]
re = dw.compute_stats(table, train_eps)
same = all(np.allclose(re[k][s], stats[k][s], atol=1e-12, rtol=0) for k in ("state", "action", "delta_state") for s in ("mean", "std"))
check("用训练分区重新计算，与 train_stats.json 完全一致", same)
check("train_stats.json 记录的 episode 摘要与训练分区一致", stats["episodes_sha256"] == dw.episodes_digest(train_eps) and stats["n_episodes"] == len(train_eps))
std_all = {k: np.array(stats[k]["std"]) for k in ("state", "action", "delta_state")}
check("零方差维度的登记与重新计算一致（标准化时统一加 eps）", stats["zero_variance_dims"] == re["zero_variance_dims"],
      f"登记的零方差维度 {stats['zero_variance_dims']}；最小标准差 state {std_all['state'].min():.4f} action {std_all['action'].min():.4f} delta {std_all['delta_state'].min():.5f}")
fin = True
for part in ("train", "val", "test"):
    mask = np.isin(table.episode, sorted(parts_of(tasks_sp)[part]))
    z = dw.normalize(table.state[mask], stats["state"]["mean"], stats["state"]["std"])
    za = dw.normalize(table.action[mask], stats["action"]["mean"], stats["action"]["std"])
    fin &= bool(np.isfinite(z).all() and np.isfinite(za).all())
check("三个分区用训练统计标准化后全部有限", fin)

print("\n== 4. 反向测试：故意制造错误，确认上面的断言抓得住")
bad = copy.deepcopy(tasks_sp)
t0 = sorted(bad)[0]
leak = bad[t0]["val"][0]
bad[t0]["train"].append(leak)
check("把一个验证 episode 同时放进训练集 → 交集检查应当报警", not disjoint_and_complete(bad)[0])
bad2 = copy.deepcopy(tasks_sp)
bad2[t0]["test"].pop()
check("丢掉一个测试 episode → 完备性检查应当报警", not disjoint_and_complete(bad2)[1])
first = min(table.length)       # 编号最小的 episode 后面一定还有别的 episode
raised = False
try:
    dw.get_window(table, table.first_row[first] + table.length[first] - 5, 5)    # 起点 L-5：终点已经跨进下一个 episode
except AssertionError:
    raised = True
check("取一个越过 episode 末尾的窗口 → get_window 应当报错", raised)
with_val = dw.compute_stats(table, train_eps | parts_of(tasks_sp)["val"])
check("把验证集也算进统计 → 结果应当与 train_stats.json 不同（说明统计确实对数据来源敏感）",
      not np.allclose(with_val["state"]["mean"], stats["state"]["mean"], atol=1e-12, rtol=0))

n_fail = results.count(False)
print(f"\n== 汇总：{len(results) - n_fail}/{len(results)} 项通过，{n_fail} 项失败")
sys.exit(1 if n_fail else 0)
