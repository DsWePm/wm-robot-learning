"""筛出末帧仍满足任务成功条件的原始完整示教，生成当前联合监督训练白名单；文件名沿用旧称路线三。"""
import argparse
import csv
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))
import wm_data

OUTPUT = LEARNING / "data/manifests/route-three-replays.csv"
SPLITS = ("train", "val")
FIELDS = ("split", "task", "episode", "name", "kind", "row", "length", "control_steps")


def successful_replays(store, index):
    """保留动作与帧对齐、末帧任务成功的完整原始示教，排除有意扰动分支。"""
    success = store["success"]
    features, states, actions = store["feats"], store["states"], store["actions"]
    if success.ndim != 1 or not len(success) == len(features) == len(states) == len(actions):
        raise ValueError("The WM cache arrays must have the same frame count.")

    selected = []
    seen = set()
    for row in index:
        if row["kind"] != "replay" or row["split"] not in SPLITS:
            continue

        start = row["row"]
        stop = start + row["length"]
        episode = (row["task"], row["episode"])
        if start < 0 or row["length"] < 2 or stop > len(success):
            raise ValueError(f"Invalid cached frame span for replay {episode}.")
        if not success[stop - 1]:
            continue
        if episode in seen:
            raise ValueError(f"Duplicate selected replay {episode}.")

        # 缓存第 t 行的动作对应执行后第 t+1 行的观测。
        executed_actions = actions[start:stop - 1]
        aligned = (features[start:stop], states[start:stop], executed_actions)
        if any(not np.isfinite(array).all() for array in aligned):
            raise ValueError(f"Nonfinite observation or action in replay {episode}.")

        seen.add(episode)
        selected.append({**{field: row[field] for field in FIELDS[:-1]},
                         "control_steps": row["length"] - 1})

    empty_splits = set(SPLITS) - {row["split"] for row in selected}
    if empty_splits:
        raise ValueError(f"No successful replays found for {', '.join(sorted(empty_splits))}.")
    return sorted(selected, key=lambda row: (row["split"], row["task"], row["episode"]))


def write_manifest(path, rows):
    """原子写入筛选后的成功示教白名单及统计字段。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", newline="", delete=False) as output:
        draft = Path(output.name)
        try:
            writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            output.close()
            draft.replace(path)
        finally:
            draft.unlink(missing_ok=True)


def main():
    """检查原始回放缓存并生成当前联合监督训练使用的白名单。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    store, index = wm_data.load_store()
    rows = successful_replays(store, index)
    write_manifest(args.output, rows)
    for split in SPLITS:
        partition = [row for row in rows if row["split"] == split]
        controls = sum(row["control_steps"] for row in partition)
        print(f"{split}: {len(partition)} replays, {controls} aligned control steps")
    print(args.output)


if __name__ == "__main__":
    main()

