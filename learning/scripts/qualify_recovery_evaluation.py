"""按用户已确认范围补接触核验恢复评估现场，固定案例并保存双相机真实历史；不生成老师动作或训练标签。"""

import argparse
import csv
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import yaml

LEARNING = Path(__file__).resolve().parents[1]
LAB = LEARNING.parent / "wm-robot-lab"
sys.path.insert(0, str(LEARNING / "src"))
from audit_recovery_expansion import ContactReplay, load_physical, make_contact_env
from collect_holding_contacts import compare_frame
from collect_recovery_teacher_pilot import restore_context
from eval_route_one_closed_loop import check_continuous_bowl_following
from holding_data import file_digest, write_json
from holding_labels import causal_holding_labels
from route_one_holding_runner import make_holding_env
import closed_loop as cl


def read_candidates(path):
    """读取事先公开的140分支范围，禁止扩入训练区、新扰动或未确认摆放。"""
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    counts = Counter(row["role"] for row in rows)
    if counts != {"development": 104, "test": 36}:
        raise ValueError("恢复评估候选范围与用户确认不符。")
    if len({row["failure_file"] for row in rows}) != len(rows):
        raise ValueError("恢复评估存在重复分支。")
    return rows


def combined_physical(row):
    """合并旧真实示教前缀和原失败分支，保留实际动作及全部物理帧，不合成新动作。"""
    prefix, branch = load_physical(Path(row["prefix_file"])), load_physical(Path(row["branch_file"]))
    count = int(row["branch_start"])
    if prefix["obj_keys"].tolist() != branch["obj_keys"].tolist():
        raise ValueError("原前缀与分支物体顺序不一致。")
    merged = {name: np.concatenate([prefix[name][:count], branch[name]]) for name in
              ("states", "objects", "success", "actions")}
    merged["obj_keys"] = prefix["obj_keys"]
    candidates = []
    heights = merged["objects"][:, merged["obj_keys"].tolist().index("akita_black_bowl_1_pos"), 2]
    for frame in range(1, len(branch["states"])):
        absolute = count + frame
        result = check_continuous_bowl_following(merged["states"], merged["actions"], heights,
                                                absolute, 8, 3, .015)
        if result["bowl_lagging"] and not merged["success"][:absolute + 1].any():
            candidates.append(frame)
    return prefix, branch, candidates


def inspect(env, initials, row, directory):
    """先按旧物理记录筛线索，再精确重放与核对接触；不观察新策略表现。"""
    prefix, branch, frames = combined_physical(row)
    if not frames:
        return {"source": row, "candidate_frames": [], "eligible_frames": [],
                "alignment_exact": None, "error": "", "reason": "no_original_lag_evidence"}
    keys = prefix["obj_keys"].tolist()
    observation = cl.reset_to(env, initials[int(row["initial_state"])], int(row["layout_seed"]))
    replay = ContactReplay(env, observation, keys)
    compare_frame(env.env, observation, prefix, 0, keys)
    count = int(row["branch_start"])
    for index, action in enumerate(prefix["actions"][:count]):
        replay.step(action)
        compare_frame(env.env, replay.obs, prefix, index + 1, keys)
    compare_frame(env.env, replay.obs, branch, 0, keys)
    for index, action in enumerate(branch["actions"][:max(frames)]):
        replay.step(action)
        compare_frame(env.env, replay.obs, branch, index + 1, keys)
    arrays = replay.arrays()
    labels = causal_holding_labels(arrays, replay.metadata())
    eligible = []
    heights = arrays["objects"][:, keys.index("akita_black_bowl_1_pos"), 2]
    for frame in frames:
        absolute = count + frame
        evidence = check_continuous_bowl_following(arrays["states"], arrays["actions"], heights,
                                                  absolute, 8, 3, .015)
        if labels["labels"][absolute] != 0 or not evidence["bowl_lagging"] or arrays["success"][:absolute + 1].any():
            continue
        held = np.flatnonzero(labels["labels"][:absolute] == 1)
        last = int(held[-1]) if len(held) else None
        closed = bool(np.all(arrays["actions"][last:absolute, 6] > 0)) if last is not None else False
        kind = ("held_lost_while_close_command" if closed else "held_reopened_then_empty") if last is not None else "no_prior_confirmed_hold"
        eligible.append({"branch_frame": frame, "absolute_frame": absolute, "failure_type": kind,
                         "last_confirmed_held_frame": last, **evidence})
    stem = f"{row['role']}-task{row['task']}-ep{row['episode']}-{Path(row['failure_file']).stem}"
    evidence_path = directory / (stem + ".npz")
    np.savez_compressed(evidence_path, **arrays, holding_labels=labels["labels"],
                        any_gripper_contact=labels["any_gripper_contact"])
    return {"source": row, "candidate_frames": frames, "eligible_frames": eligible,
            "alignment_exact": True, "error": "", "evidence_file": str(evidence_path),
            "evidence_sha256": file_digest(evidence_path),
            "source_sha256": file_digest(row["branch_file"]), "prefix_sha256": file_digest(row["prefix_file"])}


def select_cases(results):
    """按确认的原episode、文件名、帧号顺序，每摆放每失败类型仅取第一条合格现场。"""
    allowed = {"no_prior_confirmed_hold", "held_lost_while_close_command"}
    choices = []
    for record in results:
        for frame in record.get("eligible_frames", []):
            if frame["failure_type"] not in allowed:
                continue
            row = record["source"]
            choices.append({"role": row["role"], "task": int(row["task"]),
                            "initial_state": int(row["initial_state"]), "layout_seed": int(row["layout_seed"]),
                            "episode": int(row["episode"]), "failure_file": row["failure_file"],
                            "source_kind": row["source_kind"], "branch_start": int(row["branch_start"]),
                            "prefix_file": row["prefix_file"], "branch_file": row["branch_file"],
                            "source_sha256": record["source_sha256"], "prefix_sha256": record["prefix_sha256"],
                            "contact_evidence_file": record["evidence_file"],
                            "contact_evidence_sha256": record["evidence_sha256"], **frame})
    choices.sort(key=lambda row: (row["role"], row["task"], row["initial_state"], row["failure_type"],
                                  row["episode"], row["failure_file"], row["branch_frame"]))
    selected = {}
    for row in choices:
        key = row["role"], row["task"], row["initial_state"], row["failure_type"]
        if key not in selected:
            selected[key] = row
    return list(selected.values())


def capture_histories(selected, directory):
    """只执行原前缀到已锁定失败帧，保存完整两路真实历史；不执行任何待测策略动作。"""
    records = []
    for task in (34, 38):
        env, initials = make_holding_env(task)
        try:
            for row in selected:
                if row["task"] != task:
                    continue
                source = {"episode": str(row["episode"]), "t": str(row["branch_start"]),
                          "init": str(row["initial_state"]), "layout_seed": str(row["layout_seed"])}
                case = SimpleNamespace(task=task, failure_file=row["failure_file"], branch_frame=row["branch_frame"])
                recorder, evidence = restore_context(case, source, env, initials)
                labels = recorder.holding_labels()
                prior = np.flatnonzero(labels["labels"][:-1] == 1)
                closed = bool(np.all(np.asarray(recorder.actions)[int(prior[-1]):, 6] > 0)) if len(prior) else False
                kind = ("held_lost_while_close_command" if closed else "held_reopened_then_empty") if len(prior) else "no_prior_confirmed_hold"
                if kind != row["failure_type"] or len(recorder.actions) != row["absolute_frame"]:
                    raise ValueError("双相机重放与已锁定失败类别／帧号不一致。")
                stem = f"{row['role']}-task{task}-init{row['initial_state']}-{row['failure_type']}"
                observations = directory / (stem + "-observations.npz")
                audit = directory / (stem + "-audit.npz")
                np.savez_compressed(observations, images=np.asarray(recorder.images),
                                    wrist_images=np.asarray(recorder.wrist_images),
                                    states=np.asarray(recorder.states), actions=np.asarray(recorder.actions))
                np.savez_compressed(audit, **recorder.audit_arrays(), holding_labels=labels["labels"])
                updated = {**row, "case_id": stem, "context_file": str(observations),
                           "context_sha256": file_digest(observations), "audit_file": str(audit),
                           "audit_sha256": file_digest(audit), "context_frames": len(recorder.states),
                           "context_actions": len(recorder.actions), "context_alignment_exact": True,
                           "context_only_no_policy_actions": True}
                records.append(updated)
                print(json.dumps({"phase": "capture_history", "case_id": stem,
                                  "frames": len(recorder.states), "failure_type": kind}, ensure_ascii=False), flush=True)
        finally:
            env.close()
    return records


def qualify(config_path, output):
    """依据已确认配方核验全部候选并锁定现场；某任务缺开发案例时不伪造通过。"""
    config = yaml.safe_load(Path(config_path).read_text())
    if config["approval"]["status"] != "confirmed_by_user" or config["approval"]["recovery_evaluation"] is not True:
        raise ValueError("恢复评估范围尚未确认，不能运行核验。")
    source = LEARNING / "reports/recovery-training-inputs-20261127/evaluation-candidates.csv"
    rows = read_candidates(source)
    output.mkdir(parents=True, exist_ok=False)
    evidence_dir = output / "contact-evidence"
    evidence_dir.mkdir()
    histories = output / "real-histories"
    histories.mkdir()
    started, results = time.perf_counter(), []
    for task in (34, 38):
        env, initials = make_contact_env(task)
        try:
            for row in rows:
                if int(row["task"]) != task:
                    continue
                record = inspect(env, initials, row, evidence_dir)
                results.append(record)
                write_json(output / "progress.json", {"checked": len(results), "total": len(rows),
                           "qualified_branch_records": sum(bool(item["eligible_frames"]) for item in results)})
                print(json.dumps({"phase": "contact_qualification", "checked": len(results),
                                  "file": row["failure_file"], "qualified_frames": len(record["eligible_frames"])},
                                  ensure_ascii=False), flush=True)
        finally:
            env.close()
    write_json(output / "all-candidate-audits.json", results)
    selected = select_cases(results)
    write_json(output / "selected-before-history-capture.json", selected)
    development = [row for row in selected if row["role"] == "development"]
    if {row["task"] for row in development} != {34, 38}:
        write_json(output / "coverage-gap.json", {"selected": selected,
                   "reason": "某任务没有合格恢复开发案例，按用户确认方案不开训、不自动扩范围。"})
        raise RuntimeError("恢复开发任务覆盖不足，训练前置条件未满足。")
    captured = capture_histories(selected, histories)
    final = {"status": "qualified_frozen_before_policy_runs",
             "authorization": "2026-11-27 用户确认确认，开始了；执行整套已列恢复核验及训练方案。",
             "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
             "candidate_source": str(source), "candidate_source_sha256": file_digest(source),
             "candidate_count": len(rows), "development_candidate_count": 104, "test_candidate_count": 36,
             "development_cases": [row for row in captured if row["role"] == "development"],
             "test_cases": [row for row in captured if row["role"] == "test"],
             "counts_by_role_and_type": dict(Counter(f"{row['role']}/{row['failure_type']}" for row in captured)),
             "missing_types_reported_without_filling": {role: sorted({"no_prior_confirmed_hold", "held_lost_while_close_command"}
                 - {row["failure_type"] for row in captured if row["role"] == role}) for role in ("development", "test")},
             "policy_comparison_before_case_lock": False, "teacher_actions_collected": 0,
             "new_perturbations": False, "training_started": False, "shutdown_requested": False,
             "source_sha256": file_digest(Path(__file__)), "seconds": time.perf_counter() - started}
    destination = Path(config["evaluation"]["qualified_manifest"])
    write_json(destination, final)
    write_json(output / "qualified-evaluation.json", final)
    config["evaluation"].update(status="physically_qualified_and_locked",
                                qualified_manifest_sha256=file_digest(destination))
    Path(config_path).write_text("# 用户已确认，恢复评估现场已核验锁定。\n" +
                                 yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(json.dumps({"status": final["status"], "development_cases": len(final["development_cases"]),
                      "test_cases": len(final["test_cases"]), "missing": final["missing_types_reported_without_filling"],
                      "seconds": final["seconds"]}, ensure_ascii=False), flush=True)


def main():
    """只执行获准的旧动作核验与历史录制，不启动模型训练或策略恢复测试。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    qualify(args.config, args.out)


if __name__ == "__main__":
    main()
