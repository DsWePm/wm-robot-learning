"""只读排查既有D4训练记录的重新合爪与完整松爪撤离证据，列出待复查教材，不生成动作标签或开训。"""

import csv
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

LEARNING = Path(__file__).resolve().parents[1]
LAB = LEARNING.parent / "wm-robot-lab"
sys.path.insert(0, str(LEARNING / "src"))
from branching import CHUNK
from holding_data import file_digest, write_json
from route_one_subgoals import ReleaseCriteria, select_release_subgoals
from prepare_route_one_recovery_review import command_retry_candidates


def audit(output):
    """仅扫描原训练分区，描述候选与挑战起点重叠；不把BC接续或扰动动作自动当成正确示教。"""
    manifest = LEARNING / "reports/d4-branches/manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    records = [row for row in all_rows if row["split"] == "train" and row["kind"] != "skipped"]
    baseline = LAB / "outputs/route-one/release-withdraw-seed7-20261125"
    criteria = ReleaseCriteria(**yaml.safe_load((baseline/"release-criteria.yaml").read_text())["release"])
    spec = yaml.safe_load((LEARNING/"configs/holding-judge-wrist.yaml").read_text())
    challenge_starts = {(int(task), int(init)) for task, ids in spec["challenge"]["starts"].items() for init in ids}
    original = LEARNING / "data/manifests/route-three-replays.csv"
    with original.open(encoding="utf-8-sig", newline="") as stream:
        existing = {(int(r["task"]),int(r["episode"])) for r in csv.DictReader(stream) if r["split"] == "train"}
    counts, rows = Counter(), []
    counts["historical_skipped_rows_without_trace"] = sum(row["split"] == "train" and row["kind"] == "skipped" for row in all_rows)
    for record in records:
        path = LAB / "outputs/d4-branches" / record["file"]
        with np.load(path, allow_pickle=False) as z:
            states, objects, success, actions = z["states"], z["objects"], z["success"], z["actions"]
        if len(actions) != len(states)-1:
            raise ValueError("旧D4记录观测与动作不对齐。")
        retries = command_retry_candidates(actions[:, 6], success)
        # 前CHUNK步是旧分支控制／扰动；其后才是原BC策略接续。
        retries = [event for event in retries if event["first_reopening_action"] >= CHUNK
                   and event["reclose_action"] >= CHUNK]
        selected = select_release_subgoals(
            hand_xyz=states[:, :3], bowl_xyz=objects[:, 0], plate_xyz=objects[:, 2],
            success=success, gripper_widths=np.abs(states[:, 6]-states[:, 7]),
            gripper_commands=actions[:, 6], criteria=criteria)
        completed = any("stable_withdrawal" in point.reasons for point in selected.candidates)
        counts["scanned"] += 1
        counts["command_retry_candidates"] += bool(retries)
        counts["full_completion_candidates"] += completed
        counts["both_retry_and_completion"] += bool(retries) and completed
        if retries or completed:
            task, episode, initial = int(record["task"]), int(record["episode"]), int(record["init"])
            rows.append({
                "task":task,"episode":episode,"initial_state":initial,"file":str(path),"split":"train",
                "branch_kind":record["kind"],"branch_start_in_origin":int(record["t"]),
                "command_retries_in_bc_suffix":retries,"stable_withdrawal_recorded":completed,
                "current_challenge_initial_overlap":(task,initial) in challenge_starts,
                "origin_in_current_43_train":(task,episode) in existing,
                "holding_failure_confirmed":False,"correct_recovery_actions_confirmed":False,
                "source_sha256":file_digest(path),
            })
    result = {
        "description":"训练记录只读筛查；开合爪命令不是实际掉落证据；完整成功也不能证明每条BC动作正确。",
        "counts":dict(counts),"perturbed_prefix_action_count":CHUNK,
        "criteria":asdict(criteria),"candidates":rows,"new_training_labels_generated":False,
        "new_collection_started":False,"test_trajectories_read":False,"manifest_sha256":file_digest(manifest),
    }
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/"audit.json",result)
    print(json.dumps({"counts":dict(counts),"both_retry_completion_records":[r for r in rows
                     if r["command_retries_in_bc_suffix"] and r["stable_withdrawal_recorded"]]},
                     ensure_ascii=False,indent=2))


def main():
    """只执行待审阅资料整理，不修改旧数据划分或监督标签。"""
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    audit(args.out)


if __name__=="__main__":
    main()
