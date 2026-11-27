"""只读生成恢复开发／测试候选清单，核对初始场景隔离；不运行仿真、筛选模型结果或启动训练。"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

LEARNING = Path(__file__).resolve().parents[1]
LAB = LEARNING.parent / "wm-robot-lab"
sys.path.insert(0, str(LEARNING / "src"))
from holding_data import file_digest, write_json
from prepare_recovery_training import write_csv


def inventory(output):
    """按旧D4分区与初始摆放分组准备候选；资格仍待按已批准物理规则重放确认。"""
    path = LEARNING / "reports/d4-branches/manifest.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    test_origins = {(int(row["task"]), int(row["init"])) for row in rows if row["split"] == "test"}
    train_origins = {(int(row["task"]), int(row["init"])) for row in rows if row["split"] == "train"}
    strict = {(34, 29), (34, 48), (38, 42), (38, 49)}
    if strict & train_origins:
        raise ValueError("候选最终测试初始场景在原训练分区出现过。")
    with (LEARNING / "configs/route-one-release-eval.yaml").open() as stream:
        import yaml
        challenge = yaml.safe_load(stream)["starts"]
    challenge_origins = {(int(task), int(initial)) for task, initials in challenge.items() for initial in initials}
    if strict & challenge_origins:
        raise ValueError("候选最终测试起点与旧10回合开发挑战重叠。")
    with (LAB / "data/recovery-training/combined-20261127/sequences.csv").open() as stream:
        recovery_origins = {(int(row["task"]), int(row["initial_state"])) for row in csv.DictReader(stream)}
    candidates = []
    for row in rows:
        origin = int(row["task"]), int(row["init"])
        if row["kind"] == "skipped" or row["point_src"] != "replay" or not row["file"]:
            continue
        role = ("development" if row["split"] == "val" and origin not in test_origins
                else "test" if row["split"] == "test" and origin in strict else None)
        if role is None:
            continue
        if origin in recovery_origins:
            raise ValueError("恢复评估候选与恢复训练初始场景重叠。")
        prefix = LAB / f"outputs/d4-branches/{row['task']}/ep{int(row['episode']):04d}/replay.npz"
        branch = LAB / "outputs/d4-branches" / row["file"]
        if not prefix.is_file() or not branch.is_file():
            raise FileNotFoundError(branch)
        candidates.append({"role": role, "split": row["split"], "task": row["task"],
                           "episode": row["episode"], "initial_state": row["init"],
                           "layout_seed": row["layout_seed"], "branch_start": row["t"],
                           "source_kind": row["kind"], "failure_file": row["file"],
                           "prefix_file": str(prefix), "branch_file": str(branch),
                           "failure_confirmed": False, "selected_for_rollout": False,
                           "model_rollout_executed": False})
    candidates.sort(key=lambda row: (row["role"], int(row["task"]), int(row["initial_state"]),
                                     int(row["episode"]), row["failure_file"]))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "evaluation-candidates.csv", candidates)
    origins = {role: sorted({(int(row["task"]), int(row["initial_state"]))
                             for row in candidates if row["role"] == role})
               for role in ("development", "test")}
    counts = Counter(row["role"] for row in candidates)
    result = {"status": "proposed_scope_not_executed", "candidate_branches": dict(counts),
              "origins": origins, "maximum_qualified_cases": {role: len(values) * 2 for role, values in origins.items()},
              "failure_types": ["no_prior_confirmed_hold", "held_lost_while_close_command"],
              "selection_rule": "按(task,init,failure_type)各取文件名／帧号排序第一条物理确认失败；筛选不读取待测策略表现",
              "qualification": "沿用最近8步、手抬3cm、碗相对落后1.5cm及3帧无夹爪接触；历史未曾环境成功",
              "insufficient_coverage": "如某任务或失效类型缺合格案例，明确报告缺口，不临时加扰动、放宽阈值或移动测试分区",
              "development_scene_is_new_to_all_training": False,
              "development_scope_note": "7个初始摆放未进入22条恢复教材；其中6个在旧正常训练出现过，不能称全部未见摆放",
              "strict_test_disjoint_from_raw_training_and_old_challenge": True,
              "recovery_test_counts_not_claimed_as_observed": True,
              "new_simulation_executed": False, "training_started": False,
              "source_manifest_sha256": file_digest(path),
              "candidate_csv_sha256": file_digest(output / "evaluation-candidates.csv"),
              "source_sha256": file_digest(Path(__file__))}
    write_json(output / "evaluation-inventory.json", result)
    print(__import__("json").dumps(result, ensure_ascii=False, indent=2))


def main():
    """仅保存候选范围与待确认的确定性筛选约定，不执行接触核验或模型闭环。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inventory(args.out)


if __name__ == "__main__":
    main()
