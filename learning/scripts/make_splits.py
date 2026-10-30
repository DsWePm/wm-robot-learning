"""d2-h4：生成 data/manifests/splits.json 与 train_stats.json。

    .\\start-wm-lab.ps1 python /mnt/e/Research/Job/learning/scripts/make_splits.py
再运行 check_splits.py 做断言。种子与分区 ID 一旦写入就冻结，不要为了让验证/测试结果更好看而重新划分。
"""
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, "/mnt/e/Research/Job/learning/src")
import data_windows as dw

SEED, VAL_FRAC, TEST_FRAC = 7, 0.15, 0.15
REVISION = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
OUT = Path("/mnt/e/Research/Job/learning/data/manifests")
OUT.mkdir(parents=True, exist_ok=True)

table = dw.load_table()
split = dw.split_episodes(table.episodes_by_task(), SEED, VAL_FRAC, TEST_FRAC)
frames = lambda eps: int(sum(table.length[e] for e in eps))
doc = {
    "meta": {"created": str(date.today()), "dataset": "lerobot/libero", "revision": REVISION, "seed": SEED,
             "ratios": {"train": 1 - VAL_FRAC - TEST_FRAC, "val": VAL_FRAC, "test": TEST_FRAC},
             "rule": "按 episode 划分，任务分层：每任务 episode 编号排序后用 numpy default_rng(seed) 打乱，前 n_test 个为测试、接着 n_val 个为验证、其余训练；"
                     "n_val = max(1, round(0.15 n))，n_test 同理；任务按 task_index 升序依次消耗同一个随机数生成器。",
             "usage": "测试分区不用于选择模型或调参；示教 episode 的测试分区不等同于闭环仿真的测试 init 池。"},
    "tasks": {str(t): {**{k: v for k, v in parts.items()},
                       "counts": {k: len(v) for k, v in parts.items()},
                       "frames": {k: frames(v) for k, v in parts.items()}} for t, parts in split.items()},
}
(OUT / "splits.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")

train = [e for parts in split.values() for e in parts["train"]]
stats = {"meta": {"computed_from": "仅训练分区的 episode（两个任务合并）", "dataset": "lerobot/libero", "revision": REVISION,
                  "note": "action 第 7 维是 ±1 的夹爪开关，可以不标准化；delta_state 为 s_{t+1}-s_t，供一步预测基线使用。"},
         **dw.compute_stats(table, train)}
(OUT / "train_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")

print("已写出", OUT)
for t, parts in doc["tasks"].items():
    print(f"任务 {t}: episode {parts['counts']}  帧数 {parts['frames']}")
print(f"训练统计：{stats['n_episodes']} 个 episode、{stats['n_frames']} 帧、{stats['n_transitions']} 个单步转移；零方差维度 {stats['zero_variance_dims']}")
