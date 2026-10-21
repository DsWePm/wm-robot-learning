"""d1-h6：只拉 lerobot/libero 的 meta 文件（固定 revision），并汇总两个目标任务的 episode 信息。

不下载 data/ 与 videos/。在 wm-robot-lab 环境里运行：
    bash scripts/run.sh python /mnt/e/Research/Job/learning/scripts/fetch_meta.py
"""
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, snapshot_download

REPO = "lerobot/libero"
REV = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
LOCAL = Path("/mnt/e/Research/Job/wm-robot-lab/data/libero_demonstrations/lerobot_libero")
MAX_META_MB = 50

TARGET_TASKS = [
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "pick up the black bowl from table center and place it on the plate",
]

api = HfApi()
entries = [e for e in api.list_repo_tree(REPO, repo_type="dataset", revision=REV, path_in_repo="meta", recursive=True)
           if hasattr(e, "size")]
total = sum(e.size for e in entries)
for e in entries:
    print(f"{e.size / 1e6:8.3f} MB  {e.path}")
print(f"meta 合计 {total / 1e6:.3f} MB")
if total > MAX_META_MB * 1e6:
    raise SystemExit(f"meta 超过 {MAX_META_MB} MB，停止，请人工确认")

snapshot_download(REPO, repo_type="dataset", revision=REV, allow_patterns=["meta/**"], local_dir=LOCAL)
print("已下载到", LOCAL)

tasks = pd.read_parquet(LOCAL / "meta/tasks.parquet")
print("\n== tasks 表列:", list(tasks.columns), "行数:", len(tasks), "index 名:", tasks.index.name)
tasks = tasks.reset_index()
text_col = "task" if "task" in tasks.columns else tasks.columns[0]
idx_col = "task_index"
tasks["_norm"] = tasks[text_col].astype(str).str.strip().str.lower()
for t in TARGET_TASKS:
    hit = tasks[tasks["_norm"] == t]
    print(f"\n目标任务: {t}\n  -> 命中 {len(hit)} 行:", hit[[idx_col, text_col]].to_dict("records"))

eps = pd.read_parquet(LOCAL / "meta/episodes/chunk-000/file-000.parquet")
print("\n== episodes 表列:", list(eps.columns), "行数:", len(eps))

# episodes 表没有任务列，任务编号在逐帧的 data parquet 里（共约 20 MB，不含图像）
snapshot_download(REPO, repo_type="dataset", revision=REV, allow_patterns=["data/**"], local_dir=LOCAL)
frames = pd.concat([pd.read_parquet(p) for p in sorted((LOCAL / "data").rglob("*.parquet"))], ignore_index=True)
print("\n== data 合计帧数:", len(frames), "列:", list(frames.columns))
ep_task = frames.groupby("episode_index")["task_index"].agg(["nunique", "first"])
print("每个 episode 只对应一个任务:", bool((ep_task["nunique"] == 1).all()))
eps = eps.merge(ep_task["first"].rename("task_index"), left_on="episode_index", right_index=True)

for t in TARGET_TASKS:
    ti = int(tasks[tasks["_norm"] == t].iloc[0][idx_col])
    sel = eps[eps["task_index"] == ti]
    print(f"\n任务 task_index={ti}: episode 数 {len(sel)}")
    print("  长度(帧) min/mean/max:", sel["length"].min(), round(sel["length"].mean(), 1), sel["length"].max())

ti = int(tasks[tasks["_norm"] == TARGET_TASKS[0]].iloc[0][idx_col])
ep = eps[eps["task_index"] == ti].iloc[0]
rows = frames[frames["episode_index"] == int(ep["episode_index"])].sort_values("frame_index")
print(f"\n== 示例 episode_index={int(ep['episode_index'])}（task_index={ti}）元数据")
print(ep.to_string())
print("\n帧数:", len(rows), " 时间戳范围:", float(rows["timestamp"].iloc[0]), "~", float(rows["timestamp"].iloc[-1]))
print("相邻时间戳间隔(秒) 唯一值:", sorted(set(rows["timestamp"].diff().dropna().round(4))))
import numpy as np
st = np.stack(rows["observation.state"].to_numpy())
ac = np.stack(rows["action"].to_numpy())
np.set_printoptions(precision=3, suppress=True, linewidth=140)
print("state 形状", st.shape, "各维最小:", st.min(0), "最大:", st.max(0))
print("action 形状", ac.shape, "各维最小:", ac.min(0), "最大:", ac.max(0))
print("前 3 帧 state:\n", st[:3], "\n前 3 帧 action:\n", ac[:3])
