"""只读整理既有示教的重抓线索与模型输入证据，核对连续检测；不生成正式训练配方、不启动训练或仿真。"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

LEARNING = Path(__file__).resolve().parents[1]
LAB = LEARNING.parent / "wm-robot-lab"
sys.path.insert(0, str(LEARNING / "src"))

from eval_route_one_closed_loop import check_continuous_bowl_following
from train_route_one import load_samplers, file_digest
from joint_data import MANIFEST
from route_one_subgoals import HISTORY_FRAMES
from holding_observation import prepare_holding_observation


def read_rows(path):
    """读取既有CSV，不修改源标签或示教白名单。"""
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    """将离线审阅结果写入指定目录，使用真实换行而不是转义字符串尾巴。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")


def command_retry_candidates(commands, success):
    """找首次放盘前的合爪、张开、再合爪序列；只作为复查线索，不直接认定滑落。"""
    commands = np.asarray(commands)
    first_success = int(np.flatnonzero(success)[0]) if np.any(success) else len(success)
    closing = np.flatnonzero((commands > 0) & ~np.r_[False, commands[:-1] > 0])
    candidates = []
    for close in closing[1:]:
        opened = np.flatnonzero(commands[:close] < 0)
        last_open = int(opened[-1]) if opened.size else -1
        previous_closes = np.flatnonzero(commands[:max(last_open, 0)] > 0)
        if close >= first_success or not previous_closes.size:
            continue
        previous_close = int(previous_closes[-1])
        first_reopening = int(np.flatnonzero(commands[previous_close + 1:close] < 0)[0] + previous_close + 1)
        candidates.append({"earlier_close_action": previous_close, "first_reopening_action": first_reopening,
                           "reclose_action": int(close), "first_environment_success_frame": first_success})
    return candidates


def collect_existing_candidates():
    """扫描全部既有训练／验证示教，分开记录命令重试线索，不把验证动作混入训练。"""
    candidates = []
    counts = {}
    for record in read_rows(MANIFEST):
        split, task, episode = record["split"], int(record["task"]), int(record["episode"])
        counts[split] = counts.get(split, 0) + 1
        path = LAB / f"outputs/d4-branches/{task}/ep{episode:04d}/replay.npz"
        with np.load(path, allow_pickle=False) as replay:
            events = command_retry_candidates(replay["actions"][:, 6], replay["success"])
            if events:
                candidates.append({"split": split, "task": task, "episode": episode, "replay": str(path),
                                   "source_sha256": file_digest(path), "frames": len(replay["states"]),
                                   "events": events, "confirmed_all_recovery_modes": False})
    return counts, candidates


def inspect_saved_detection(validation, settings):
    """将既有9000次轨迹交给新检测核对提示及真值；不重新执行，不推断重算后的成功率。"""
    result = []
    for row in read_rows(validation / "episodes.csv"):
        if row["checkpoint"] != "9000":
            continue
        decisions = json.loads((validation / row["decisions"]).read_text())
        with np.load(validation / row["trace"], allow_pickle=False) as replay:
            states, actions = replay["states"], replay["actions"]
            heights = replay["camera_bowl_height_m"]
            truth_heights = replay["objects"][:, 0, 2]
            evidence = []
            for check in decisions["checks"]:
                current = check_continuous_bowl_following(
                    states, actions, heights, check["end_step"], settings["comparison_steps"],
                    settings["confirmation_steps"], settings["carried_bowl_drift_m"],
                )
                # 真值只用于离线核对提示，不进入部署检测或模型批次。
                truth = check_continuous_bowl_following(
                    states, actions, truth_heights, check["end_step"], settings["comparison_steps"],
                    settings["confirmation_steps"], settings["carried_bowl_drift_m"],
                )
                evidence.append({"control_start": check["start_step"], "control_end": check["end_step"],
                                 "old_bowl_lagging": check["bowl_lagging"],
                                 "sim_truth_bowl_lagging": truth["bowl_lagging"],
                                 "sim_truth_bowl_rise_cm": truth["bowl_rise_cm"], **current})
        result.append({"task": int(row["task"]), "init": int(row["init"]),
                       "original_full_task_success": bool(int(row["full_task_success"])),
                       "old_check_count": len(decisions["checks"]),
                       "old_checks_shorter_than_confirmation": sum(
                           c["end_step"] - c["start_step"] < settings["confirmation_steps"]
                           for c in decisions["checks"]),
                       "old_detected_ends": [c["end_step"] for c in decisions["checks"] if c["bowl_lagging"]],
                       "continuous_detected_ends_on_unchanged_trace": [
                           c["control_end"] for c in evidence if c["bowl_lagging"]],
                       "checks": evidence, "counterfactual_reexecution_performed": False})
    return result


def inspect_sample_flow(baseline, candidates, output):
    """用9000次原标准化与原标签核对恢复片段，展示历史、目标、长度、未来动作的实际张量。"""
    checkpoint = torch.load(baseline["checkpoint"], map_location="cpu", weights_only=False)
    if checkpoint["step"] != 9000 or file_digest(Path(baseline["checkpoint"])) != baseline["sha256"]:
        raise ValueError("恢复准备必须使用用户指定的9000次基线。")
    labels = Path(baseline["checkpoint"]).parent / "subgoals.csv"
    if file_digest(labels) != checkpoint["snapshot"]["labels_sha256"]:
        raise ValueError("9000次原标签摘要发生变化。")
    train, _, normalizer, _ = load_samplers(labels, "cpu")
    for key, value in normalizer.state_dict().items():
        np.testing.assert_array_equal(np.asarray(value), np.asarray(checkpoint["normalizer"][key]))
    all_labels = read_rows(labels)
    reviews, selected_rows = [], []
    for item in candidates:
        if item["split"] != "train":
            continue
        # 当前筛出的原示教含真实再抓过程；不把早先失败的合爪当新恢复目标。
        start = min(event["first_reopening_action"] for event in item["events"])
        clip = [r for r in all_labels if r["split"] == "train" and int(r["task"]) == item["task"]
                and int(r["episode"]) == item["episode"] and int(r["start_frame"]) >= start]
        if not clip:
            raise ValueError("既有标签中缺少恢复审阅片段。")
        for r in clip:
            selected_rows.append({**r, "review_status": "existing_training_window_not_new_data"})
        sequence_index = next(i for i, s in enumerate(train.seqs)
                              if int(s["meta"]["task"]) == item["task"]
                              and int(s["meta"]["episode"]) == item["episode"])
        selected_starts = sorted({start, *(event["reclose_action"] for event in item["events"]),
                                  *(int(r["goal_frame"]) for r in clip
                                    if int(r["goal_frame"]) < item["frames"] - 1)})
        samples = []
        for frame in selected_starts:
            record = next(r for r in clip if int(r["start_frame"]) == frame)
            positions = np.flatnonzero((train.windows[:, 0] == sequence_index)
                                      & (train.windows[:, 1] + HISTORY_FRAMES - 1 == frame))
            if positions.size != 1:
                raise ValueError("窗口索引必须唯一对应恢复片段的真实当前帧。")
            index = int(positions[0])
            batch = train.batch(np.asarray([index], dtype=np.int64))
            goal_frame = int(record["goal_frame"])
            assert train.goal_rows[index] == train.seqs[sequence_index]["rows"][goal_frame]
            assert int(batch["remaining_steps"][0]) == goal_frame - frame
            assert int(batch["future_mask"].sum()) == int(record["chunk_steps"])
            assert not any("object" in key or "success" in key for key in batch)
            holding = prepare_holding_observation(**{key: batch[key] for key in
                ("history_features", "history_states", "history_actions", "history_mask")})
            assert all(not value.requires_grad for value in holding)
            assert all(torch.isfinite(value).all() for value in batch.values()
                       if isinstance(value, torch.Tensor) and value.is_floating_point())
            samples.append({"current_frame": frame, "goal_frame": goal_frame,
                            "goal_reasons_for_human_review_only": record["goal_reasons"],
                            "remaining_steps": int(batch["remaining_steps"][0]),
                            "valid_future_steps": int(batch["future_mask"].sum()),
                            "tensor_shapes": {k: list(v.shape) for k, v in batch.items()
                                              if isinstance(v, torch.Tensor)},
                            "objects_or_success_in_model_batch": False,
                            "holding_interface_shapes": {name: list(value.shape) for name, value in
                                                          holding._asdict().items()},
                            "holding_inputs_detached": True})
        reviews.append({"task": item["task"], "episode": item["episode"], "split": "train",
                        "review_start_frame": start, "last_observation_frame": item["frames"] - 1,
                        "existing_window_count": len(clip), "new_independent_demonstrations": 0,
                        "approved_for_new_training": False, "samples": samples})
    if selected_rows:
        with (output / "existing-recovery-windows-review.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(selected_rows[0]))
            writer.writeheader()
            writer.writerows(selected_rows)
    return reviews


def main():
    """生成待审阅恢复资料及既有轨迹检测核对；整个入口不创建模型优化器或执行仿真。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "recovery-preparation.json").exists():
        raise SystemExit("审阅结果已存在，请显式指定新的输出目录，避免覆盖。")
    baseline = yaml.safe_load(args.baseline.read_text(encoding="utf-8"))
    source_config = yaml.safe_load((Path(baseline["checkpoint"]).parent / "training-config.yaml").read_text())
    counts, candidates = collect_existing_candidates()
    checks = inspect_saved_detection(args.validation, source_config["labels"])
    reviews = inspect_sample_flow(baseline, candidates, args.out)
    result = {"baseline": baseline, "replays_scanned": counts, "command_retry_candidates": candidates,
              "recovery_window_reviews": reviews, "saved_trace_detection_audit": checks,
              "training_started": False, "new_simulation_started": False,
              "new_recovery_data_collected": False, "formal_labels_changed": False,
              "recovery_policy_trained": False}
    write_json(args.out / "recovery-preparation.json", result)
    print(json.dumps({"scanned": counts, "train_candidates": sum(c["split"] == "train" for c in candidates),
                      "validation_candidates_excluded_from_training": sum(c["split"] == "val" for c in candidates),
                      "reviews": [{"task": r["task"], "episode": r["episode"],
                                   "existing_windows": r["existing_window_count"]} for r in reviews],
                      "detection": [{"task": c["task"], "init": c["init"],
                                    "old": c["old_detected_ends"],
                                    "continuous": c["continuous_detected_ends_on_unchanged_trace"]} for c in checks],
                      "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
