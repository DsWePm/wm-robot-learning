"""汇合22条已通过补抓示教，冻结编码相机与持物分数并制作完整老师动作标签；不创建优化器或启动训练。"""

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

LEARNING = Path(__file__).resolve().parents[1]
LAB = LEARNING.parent / "wm-robot-lab"
sys.path.insert(0, str(LEARNING / "src"))
from holding_data import file_digest, load_baseline, write_json
from holding_observation import prepare_holding_observation
from holding_runtime import HoldingThresholds, WristHoldingRuntime
from prepare_holding_wrist_features import raw_spatial_features
from route_one_subgoals import (MAX_CHUNK_STEPS, SUBGOAL_FIELDS, ReleaseCriteria,
                               SubgoalCriteria, merge_subgoal_candidates,
                               select_release_subgoals, select_subgoals)
from run_grasp_policy_pilot import Observer


def write_csv(path, rows, fields=None):
    """按明确列名写UTF-8清单；用于独立准备目录，不覆盖原43／10与19条清单。"""
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields or rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def accepted_records():
    """合并原19条和修复后三条，核对唯一失败现场，拒绝把原三条失败版本再次列入。"""
    bulk = json.loads((LAB / "outputs/recovery-teacher/expansion-20261127/summary.json").read_text())
    repair = json.loads((LAB / "outputs/recovery-teacher/repair-three-20261127/summary.json").read_text())
    rows = [record for record in bulk["records"] if record["accepted"]] + repair["cases"]
    if len(rows) != 22 or not all(row["accepted"] for row in rows):
        raise ValueError("本轮仅准备已验收的19＋3条恢复教材。")
    if len({row["case"]["failure_file"] for row in rows}) != len(rows):
        raise ValueError("同一失败现场出现两个版本，不能重复计数或混入旧失败老师。")
    return rows


def validate_observations(record, arrays):
    """验证动作与后观测、历史／老师掩码和摘要，旧错误动作必须全部不监督。"""
    expected = {"images", "wrist_images", "states", "actions", "action_supervision_mask"}
    if set(arrays) != expected:
        raise ValueError("原始模型观测文件字段不符。")
    length, handoff = len(arrays["states"]), record["context_actions"]
    actions, mask = arrays["actions"], arrays["action_supervision_mask"]
    if (arrays["states"].shape != (length, 8) or actions.shape != (length - 1, 7)
            or mask.dtype != np.bool_ or mask.shape != (length - 1,)
            or mask[:handoff].any() or not mask[handoff:].all()
            or int(mask.sum()) != record["eligible_teacher_action_labels"]
            or not np.isfinite(arrays["states"]).all() or not np.isfinite(actions).all()):
        raise ValueError("动作对齐、完整老师动作数或历史不监督约定被破坏。")
    for name in ("images", "wrist_images"):
        if arrays[name].dtype != np.uint8 or arrays[name].shape != (length, 256, 256, 3):
            raise ValueError("两路相机均须保持原256×256 RGB观测。")


def recovery_subgoal_rows(record, arrays, audit, offset, criteria, release):
    """沿用既定选帧／松爪／撤离规则，只为老师动作制作目标和步数标签，末段全保留。"""
    keys = audit["obj_keys"].tolist()
    bowl = audit["objects"][:, keys.index("akita_black_bowl_1_pos")]
    plate = audit["objects"][:, keys.index("plate_1_pos")]
    hand, actions = arrays["states"][:, :3], arrays["actions"]
    points = select_subgoals(hand, bowl, plate, audit["success"], criteria)
    opened = select_release_subgoals(
        hand, bowl, plate, audit["success"],
        np.abs(arrays["states"][:, 6] - arrays["states"][:, 7]), actions[:, 6], release)
    points = merge_subgoal_candidates(points, opened.candidates)
    if not points or points[-1].frame != len(hand) - 1:
        raise ValueError("选帧未覆盖完整示教末尾。")
    rows, start = [], 0
    for point in points:
        for frame in range(start, point.frame):
            if not arrays["action_supervision_mask"][frame]:
                continue
            remaining = point.frame - frame
            if not arrays["action_supervision_mask"][frame:point.frame].all():
                raise ValueError("目标跨过不允许监督的动作。")
            rows.append({"split": "train", "task": record["case"]["task"],
                         "episode": record["case_id"], "replay_row": offset,
                         "start_frame": frame, "goal_frame": point.frame,
                         "remaining_steps": remaining, "chunk_steps": min(remaining, MAX_CHUNK_STEPS),
                         "goal_reasons": ", ".join(point.reasons),
                         "goal_evidence": json.dumps(point.evidence)})
        start = point.frame
    return rows, [{"frame": point.frame, "reasons": point.reasons} for point in points
                  if point.frame > record["context_actions"]]


@torch.inference_mode()
def causal_probabilities(model, features, states, actions, normalizer, device):
    """批量重现腕部判断器的连续八帧因果窗口；当前帧动作和未来帧均不能进入输入。"""
    nt = normalizer.to_torch(device)
    features = torch.as_tensor(features, device=device).float() / normalizer.img_scale
    states = (torch.as_tensor(states, device=device).float() - nt["s_mean"]) / nt["s_std"]
    actions = torch.as_tensor(np.r_[actions, np.zeros((1, 7), np.float32)], device=device).float()
    actions = (actions - nt["a_mean"]) / nt["a_std"]
    outputs = []
    for first in range(0, len(features), 64):
        current = torch.arange(first, min(first + 64, len(features)), device=device)
        local = current[:, None] - 7 + torch.arange(8, device=device)[None]
        valid, rows = local >= 0, local.clamp_min(0)
        available = valid[:, :-1] & valid[:, 1:]
        observed = prepare_holding_observation(
            history_features=features[rows] * valid[..., None, None],
            history_states=states[rows] * valid[..., None],
            history_actions=actions[rows[:, :-1]] * available[..., None],
            history_mask=valid)
        outputs.append(model(observed).sigmoid().cpu().numpy())
    return np.concatenate(outputs)


def prepare(output, device):
    """只写新准备目录，核对冻结源文件，产生可供训练入口加载的独立缓存和证据。"""
    config = yaml.safe_load((LEARNING / "configs/route-one-holding-finetune.yaml").read_text())
    normalizer = load_baseline(config)
    if file_digest(config["holding"]["checkpoint"]) != config["holding"]["sha256"]:
        raise ValueError("腕部判断器摘要不符。")
    observer = Observer(normalizer, device)
    runtime = WristHoldingRuntime(config["holding"]["checkpoint"], observer,
                                  thresholds=HoldingThresholds(config["holding"]["lower"], config["holding"]["upper"]))
    baseline = torch.load(config["baseline"]["checkpoint"], map_location="cpu", weights_only=False)
    criteria = SubgoalCriteria(**baseline["snapshot"]["config"]["labels"])
    release = ReleaseCriteria(**yaml.safe_load((LEARNING / "configs/route-one-release-subgoals.yaml").read_text())["release"])
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    records, sequences, labels, manifest, targets = accepted_records(), [], [], [], []
    cache = {key: [] for key in ("feats", "states", "actions", "supervision_mask", "holding")}
    offset = context = teacher = 0
    with torch.inference_mode():
        for number, record in enumerate(records, 1):
            directory = Path(record["data_directory"])
            for name in ("observations.npz", "audit.npz"):
                if file_digest(directory / name) != record["files"][name]:
                    raise ValueError(f"原始恢复数据摘要变化：{directory / name}")
            with np.load(directory / "observations.npz", allow_pickle=False) as saved:
                arrays = {key: saved[key] for key in saved.files}
            validate_observations(record, arrays)
            with np.load(directory / "audit.npz", allow_pickle=False) as saved:
                audit = {key: saved[key] for key in ("objects", "success", "obj_keys")}
            local_labels, points = recovery_subgoal_rows(record, arrays, audit, offset, criteria, release)
            labels.extend(local_labels)
            targets.append({"case_id": record["case_id"], "targets": points})
            views = {}
            for view in ("images", "wrist_images"):
                batches = [raw_spatial_features(observer, arrays[view][start:start + 32]).cpu().numpy()
                           for start in range(0, len(arrays["states"]), 32)]
                views[view] = np.concatenate(batches)
            scores = causal_probabilities(runtime.model, views["wrist_images"], arrays["states"],
                                          arrays["actions"], normalizer, device)
            certain = (scores <= config["holding"]["lower"]) | (scores >= config["holding"]["upper"])
            holding = np.stack((scores, certain.astype(np.float32)), axis=-1)
            length = len(arrays["states"])
            cache["feats"].append(views["images"])
            cache["states"].append(arrays["states"].astype(np.float32))
            cache["actions"].append(np.r_[arrays["actions"].astype(np.float32), np.full((1, 7), np.nan, np.float32)])
            cache["supervision_mask"].append(np.r_[arrays["action_supervision_mask"], False])
            cache["holding"].append(holding)
            sequences.append({"split": "train", "task": record["case"]["task"],
                              "episode": record["case_id"], "case_id": record["case_id"],
                              "row": offset, "length": length, "kind": "replay", "name": "replay",
                              "initial_state": record["origin"]["init"],
                              "failure_file": record["case"]["failure_file"],
                              "failure_type": record["failure_type"],
                              "context_actions": record["context_actions"],
                              "teacher_actions": record["teacher_actions"]})
            manifest.append({**sequences[-1], "data_directory": str(directory),
                             "observations_sha256": record["files"]["observations.npz"],
                             "audit_sha256": record["files"]["audit.npz"],
                             "prepared_only": True, "training_approved": False})
            offset += length
            context += record["context_actions"]
            teacher += record["teacher_actions"]
            print(f"Prepared {number}/22 {record['case_id']}: {len(local_labels)} teacher windows", flush=True)
        if (offset, context, teacher, len(labels)) != (5028, 1272, 3734, 3734):
            raise ValueError("22条教材的观测／历史／老师动作总量不符。")
        np.savez_compressed(output / "training-observations.npz", **{key: np.concatenate(value) for key, value in cache.items()})
        write_csv(output / "sequences.csv", sequences)
        write_csv(output / "subgoals.csv", labels, SUBGOAL_FIELDS)
        write_csv(output / "manifest.csv", manifest)
        write_json(output / "targets.json", targets)
        protocol = {"status": "prepared_pending_recipe_confirmation", "episodes": 22, "frames": offset,
                    "context_actions_not_supervised": context, "teacher_actions": teacher,
                    "windows": len(labels), "normalizer": normalizer.state_dict(),
                    "baseline_sha256": file_digest(config["baseline"]["checkpoint"]),
                    "holding_sha256": file_digest(config["holding"]["checkpoint"]),
                    "pca_sha256": file_digest(LAB / "data/wm_features/pca.npz"),
                    "lower": config["holding"]["lower"], "upper": config["holding"]["upper"],
                    "subgoal_criteria": asdict(criteria), "release_criteria": asdict(release),
                    "source_sha256": file_digest(Path(__file__)),
                    "holding_inputs_from_predictions_only": True, "privileged_truth_in_training_cache": False,
                    "optimizer_created": False, "training_started": False, "shutdown_requested": False,
                    "seconds": time.perf_counter() - started,
                    "artifacts_sha256": {name: file_digest(output / name) for name in
                                         ("training-observations.npz", "sequences.csv", "subgoals.csv", "manifest.csv", "targets.json")}}
        if protocol["baseline_sha256"] != config["baseline"]["sha256"] or protocol["holding_sha256"] != config["holding"]["sha256"]:
            raise ValueError("准备过程改变了冻结权重。")
        write_json(output / "protocol.json", protocol)
        print(json.dumps(protocol, ensure_ascii=False), flush=True)


def main():
    """只执行离线编码和标签准备；无训练、仿真接管、扩量或关机入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    prepare(args.out, args.device)


if __name__ == "__main__":
    main()
