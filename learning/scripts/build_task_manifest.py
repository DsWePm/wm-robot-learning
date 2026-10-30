"""d2-h3：建立 数据集任务编号 → LIBERO 任务 → BDDL → 语言 → episode 清单 的映射，写出 configs/tasks.yaml，并打印两个任务的场景差异。

    .\\start-wm-lab.ps1 python /mnt/e/Research/Job/learning/scripts/build_task_manifest.py
"""
import difflib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from libero.libero import benchmark

ROOT = Path("/mnt/e/Research/Job")
D = ROOT / "wm-robot-lab/data/libero_demonstrations/lerobot_libero"
OUT = ROOT / "learning/configs/tasks.yaml"
SAMPLING_CAP = 50          # 路线图：每任务初始最多 50 条
MIN_FOR_CLOSED_LOOP = 3    # 路线图：每任务至少能读 3 条示教
PAIRS = {34: 0, 38: 2}     # 数据集 task_index -> libero_spatial 套件内序号

suite = benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
tasks_tab = pd.read_parquet(D / "meta/tasks.parquet").reset_index()
text_of = dict(zip(tasks_tab["task_index"], tasks_tab["index"]))
meta = pd.read_parquet(D / "meta/episodes/chunk-000/file-000.parquet")
fr = pd.concat([pd.read_parquet(p, columns=["episode_index", "task_index"]) for p in sorted((D / "data").rglob("*.parquet"))])
ep_task = fr.drop_duplicates("episode_index").set_index("episode_index")["task_index"]
meta = meta.merge(ep_task.rename("task_index"), left_on="episode_index", right_index=True)


def parse_bddl(path):
    s = Path(path).read_text()
    init = re.findall(r"\(On (\S+) main_table_(\S+)\)", s.split("(:init")[1].split("(:goal")[0])
    goal = re.search(r"\(:goal\s*(.*?)\n\s*\)\s*\n", s, re.S).group(1).strip()
    return {"language_in_bddl": re.search(r"\(:language (.*?)\)\n", s).group(1),
            "init_regions": {obj: reg for obj, reg in init}, "goal": re.sub(r"\s+", " ", goal)}


cards = {}
for tk, sid in PAIRS.items():
    task = suite.get_task(sid)
    assert text_of[tk] == task.language, "数据集语言与 LIBERO 任务语言不一致"
    bddl = suite.get_task_bddl_file_path(sid)
    m = meta[meta.task_index == tk].sort_values("episode_index")
    L = m["length"].to_numpy()
    cards[tk] = {
        "libero_suite": "libero_spatial",
        "libero_task_id_in_suite": sid,
        "libero_task_name": task.name,
        "bddl_file": f"bddl_files/libero_spatial/{task.name}.bddl",
        "language_dataset": text_of[tk],
        "language_libero": task.language,
        "language_source": "数据集 meta/tasks.parquet 与 LIBERO task.language 逐字相同（原始字段，非手工映射）",
        **parse_bddl(bddl),
        "success_definition": "环境 check_success()：goal 中 On(akita_black_bowl_1, plate_1) 成立，即碗中心 z 不高于盘子中心、两者接触、水平距离 < 0.03 m（读自 LIBERO 源码）",
        "demo_episodes": {"count": int(len(m)), "used_cap": min(int(len(m)), SAMPLING_CAP),
                          "length_frames": {"min": int(L.min()), "mean": round(float(L.mean()), 1), "max": int(L.max())},
                          "meets_min_for_closed_loop": bool(len(m) >= MIN_FOR_CLOSED_LOOP),
                          "episode_ids": [int(x) for x in m.episode_index]},
    }

a, b = (suite.get_task_bddl_file_path(s) for s in PAIRS.values())
diff = [l for l in difflib.unified_diff(open(a).read().splitlines(), open(b).read().splitlines(), "task34", "task38", lineterm="", n=0)
        if l[:1] in "+-" and not l.startswith(("+++", "---"))]

doc = {
    "note": "d2-h3 生成；脚本 learning/scripts/build_task_manifest.py。示教被视为成功示教（LIBERO 示教均为成功演示），未逐条回放验证。",
    "sampling_cap_per_task": SAMPLING_CAP,
    "min_demos_for_closed_loop": MIN_FOR_CLOSED_LOOP,
    "policy_inputs_exclude": ["task_index", "episode_index", "libero_task_id_in_suite", "task name"],
    "policy_inputs_include": ["两路相机图像", "observation.state", "语言指令（来自原始字段）"],
    "scene_difference_between_tasks": diff,
    "shrink_rule": "若某任务可用示教少于 3 条，则收缩为单任务（保留示教更多的任务）；语言结论本来就取消（见 task-cards.md）",
    "tasks": cards,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False, default_flow_style=None, width=140), encoding="utf-8")
print("已写出", OUT)
for tk, c in cards.items():
    print(f"task_index {tk} | 套件序号 {c['libero_task_id_in_suite']} | 示教 {c['demo_episodes']['count']} 条 | 长度 {c['demo_episodes']['length_frames']}")
    print("   初始摆放:", c["init_regions"])
print("两个 BDDL 的全部差异行：")
for l in diff:
    print("  ", l)
