"""只读核验首轮新架构退步：检查已执行动作、保存状态，并从原观测重放抓取前计划；禁止更新权重或新建仿真。"""

import argparse
import hashlib
import json
import sys
from collections import deque
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))
from instruction import InstructionFeatures, encode_instructions
from route_one_subgoals import HISTORY_FRAMES
import route_one_holding_runner as runtime
import closed_loop as control

LAB = LEARNING.parent / "wm-robot-lab"
RUN = LAB / "outputs/route-one/fresh-rope2d-muon-stage1-seed7-20261211"
EVALUATION = LAB / "outputs/route-one/evaluation-fresh-stage-one-20261211"


def digest(path):
    """计算原文件摘要，用于证明排查前后没有改写权重和正式配方。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def forbidden_action(*args, **kwargs):
    """拦截优化器更新和仿真环境创建，避免诊断意外变成训练或新回合。"""
    raise RuntimeError("只读诊断禁止参数更新或新建仿真环境。")


def audit_actions(rows):
    """逐个核对已有回合实际动作等于该计划已执行前缀，统计合爪到松爪的实际切换。"""
    result = []
    for row in rows:
        decisions = json.loads((EVALUATION / row["decisions"]).read_text())
        with np.load(EVALUATION / row["trace"], allow_pickle=False) as z:
            offset = 0
            for index, plan in enumerate(decisions["plans"]):
                size = int(z["plan_lengths"][index])
                start, executed = plan["start_step"], plan["executed_steps"]
                np.testing.assert_array_equal(z["actions"][start:start + executed],
                                              z["planned_actions"][offset:offset + executed])
                offset += size
            grip = z["actions"][:, 6]
            close_to_open = np.flatnonzero((grip[:-1] > 0) & (grip[1:] < 0)) + 2
            result.append({"candidate": row["candidate"], "task": row["task"], "init": row["init"],
                           "actual_plan_prefix_exact_match": True, "close_to_open_steps": close_to_open.tolist()})
    return result


def inspect_saved_training():
    """比较既有新旧快照与曲线，核验数据身份、原生优化器实际状态及动作生成的拟合差距。"""
    cleanup = json.loads((LEARNING / "reports/fresh-restart-20261211/cleanup.json").read_text())
    entry = next(value for value in cleanup["weights"] if "release-withdraw-seed7-20261125/best.pt" in value["original_path"])
    old_path = Path(entry["archive_path"])
    assert digest(old_path) == entry["sha256"]
    old = torch.load(old_path, map_location="cpu", weights_only=False)
    new = torch.load(RUN / "latest.pt", map_location="cpu", weights_only=False)
    identity = {"normalizer_identical": old["normalizer"] == new["normalizer"],
                "labels_identical": old["snapshot"]["labels_sha256"] == new["snapshot"]["labels_sha256"],
                "normal_manifest_identical": old["snapshot"]["replay_manifest_sha256"] == new["snapshot"]["replay_manifest_sha256"]}
    assert all(identity.values())
    assert new["normalizer"]["a_mean"][6] == 0 and new["normalizer"]["a_std"][6] == 1
    optimizer = new["optimizer"]
    counts = {key: len(value) for key, value in optimizer["parameter_names"].items()}
    assert counts == {"muon": 24, "adamw": 74}
    adam_steps = {}
    for identifier, name in zip(optimizer["adamw"]["param_groups"][0]["params"], optimizer["parameter_names"]["adamw"]):
        adam_steps[name] = int(optimizer["adamw"]["state"][identifier]["step"])
        expected = 28000 if name.startswith(("future_position.", "chunk_length.", "flow_time.", "visual_velocity.", "action_velocity.")) else 30000
        assert adam_steps[name] == expected, (name, adam_steps[name], expected)
    assert new["schedule"]["last_epoch"] == 30000
    rates = [optimizer[key]["param_groups"][0]["lr"] for key in ("muon", "adamw")]
    np.testing.assert_allclose(rates, [0.002, 0.00003], rtol=1e-12, atol=0)
    magnitudes = []
    for name in optimizer["parameter_names"]["muon"]:
        old_rms = float(old["model"][name].float().square().mean().sqrt())
        new_rms = float(new["model"][name].float().square().mean().sqrt())
        magnitudes.append({"parameter": name, "old_rms": old_rms, "new_rms": new_rms, "ratio": new_rms / old_rms})
    archive = old_path.parents[5]
    old_log = archive / "monitor/route-one/release-withdraw-seed7-20261125/metrics.jsonl"
    new_log = LAB / "outputs/monitor/route-one" / RUN.name / "metrics.jsonl"
    old_rows = [json.loads(line) for line in old_log.read_text().splitlines()]
    new_rows = [json.loads(line) for line in new_log.read_text().splitlines()]
    old_best = next(row for row in old_rows if row["step"] == 9000)
    new_last = next(row for row in new_rows if row["step"] == 30000)
    comparisons = {}
    for step in (500, 2000, 2500, 4500, 5000, 9000):
        comparisons[str(step)] = {"old": next(row["metrics"] for row in old_rows if row["step"] == step),
                                  "new": next(row["metrics"] for row in new_rows if row["step"] == step)}
    return {"identity": identity, "old_checkpoint": str(old_path), "old_step": old["step"],
            "gripper_threshold_zero_matches_unnormalized_action": True,
            "optimizer_tensors": counts, "adam_effective_update_counts": adam_steps,
            "final_learning_rates": rates, "schedule_update": new["schedule"]["last_epoch"],
            "weight_magnitudes": magnitudes, "old_best_metrics": old_best["metrics"],
            "new_last_metrics": new_last["metrics"], "same_update_comparisons": comparisons,
            "note": "权重幅度差异是线索，不是Muon学习率导致退步的因果证明。"}


def grasp_contact_evidence(rows):
    """读取已保存的同起点接触证据，指出具体没抓到与已抓到的过程，不定义新控制阈值。"""
    evidence = []
    for step in (29000, 30000):
        row = next(value for value in rows if value["task"] == 34 and value["init"] == 11 and value["additional_step"] == step)
        path = EVALUATION / (Path(row["trace"]).stem + "-contact-audit.npz")
        with np.load(path, allow_pickle=False) as saved:
            item = {"step": step, "first_close_command": row["first_close_step"], "full_task_success": row["full_task_success"]}
            for key in ("any_gripper_contact", "both_pads_contact"):
                indices = np.flatnonzero(saved[key])
                item["first_" + key + "_frame"] = int(indices[0]) if len(indices) else None
            held = np.flatnonzero(saved["holding_labels"] == 1)
            item["first_confirmed_hold_frame"] = int(held[0]) if len(held) else None
            evidence.append(item)
    return evidence


def compare_zero_position_layer(layer, captured, device):
    """用抓取前真实层输入，把旋转置零，与同权重原生解码层比较完整残差和归一化路径。"""
    sequence, text, settings = captured
    reference = torch.nn.TransformerDecoderLayer(d_model=layer.self_attn.embed_dim,
        nhead=layer.self_attn.num_heads, dim_feedforward=layer.linear1.out_features,
        dropout=layer.dropout.p, activation="gelu", batch_first=True, norm_first=True,
        layer_norm_eps=layer.norm1.eps).to(device).eval()
    reference.load_state_dict(layer.state_dict())
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        actual = layer(sequence, text, spatial_positions=torch.zeros_like(settings["spatial_positions"]),
                       tgt_mask=settings.get("tgt_mask"), tgt_key_padding_mask=settings.get("tgt_key_padding_mask"),
                       memory_key_padding_mask=settings.get("memory_key_padding_mask"))
        expected = reference(sequence, text, tgt_mask=settings.get("tgt_mask"),
                             tgt_key_padding_mask=settings.get("tgt_key_padding_mask"),
                             memory_key_padding_mask=settings.get("memory_key_padding_mask"))
    torch.testing.assert_close(actual, expected, rtol=5e-3, atol=5e-3)
    return {"passed": True, "maximum_absolute_difference": float((actual - expected).abs().max()),
            "rms_difference": float((actual - expected).float().square().mean().sqrt())}


def verify_recorded_wrist_prefix(row, runner, through_step):
    """只从保存的真实腕部图像和机械臂历史重算小判断器，核对当时传给主模型的分数。"""
    log = json.loads((EVALUATION / (Path(row["trace"]).stem + "-holding-log.json")).read_text())
    runner.reset_holding()
    maximum = 0.0
    with np.load(EVALUATION / row["trace"], allow_pickle=False) as saved:
        for step in range(through_step + 1):
            runner.holding.append(control_step=step, wrist_image=saved["wrist_images"][step],
                                  robot_state=saved["states"][step],
                                  previous_action=saved["actions"][step - 1] if step else None)
            estimate = runner.holding.estimate()
            maximum = max(maximum, abs(estimate.probability - log[step]["probability"]))
            np.testing.assert_allclose(estimate.probability, log[step]["probability"], rtol=1e-5, atol=1e-7)
    return {"frames": through_step + 1, "probability_max_abs_error": maximum, "passed": True}


def replay_through_grasp_evidence(row, runner, instruction, device, through_step):
    """重放至同起点成功轨迹首次持物的既有时刻，两份候选使用原输入和原seed7随机流。"""
    decisions = json.loads((EVALUATION / row["decisions"]).read_text())
    holding = json.loads((EVALUATION / (Path(row["trace"]).stem + "-holding-log.json")).read_text())
    generator = torch.Generator(device=device).manual_seed(7)
    captured = []

    def capture_input(module, args, kwargs):
        """仅保留首个真实历史输入，供完整层公式对照，不向模型加入任何额外信息。"""
        if not captured:
            captured.append((args[0].detach(), args[1].detach(), kwargs))

    handle = runner.model.transformer.blocks.layers[0].register_forward_pre_hook(capture_input, with_kwargs=True)
    records = []
    with np.load(EVALUATION / row["trace"], allow_pickle=False) as z:
        features, states, _ = runner.observe(z["images"][:1], z["states"][:1])
        groups = iter(decisions["checks"])
        observed = 0
        planned_offset = 0
        for index, plan in enumerate(decisions["plans"]):
            start = int(plan["start_step"])
            if start > through_step:
                break
            while observed < start:
                check = next(groups)
                assert check["start_step"] == observed and check["end_step"] <= start
                end = check["end_step"]
                new_features, new_states, _ = runner.observe(z["images"][observed + 1:end + 1],
                                                              z["states"][observed + 1:end + 1])
                features = torch.cat((features, new_features), dim=1)[:, -HISTORY_FRAMES:]
                states = torch.cat((states, new_states), dim=1)[:, -HISTORY_FRAMES:]
                observed = end
            runner.holding_history = deque([(item["probability"], float(item["threshold_confident"]))
                for item in holding[max(0, start - HISTORY_FRAMES + 1):start + 1]], maxlen=HISTORY_FRAMES)
            for item in holding[max(0, start - HISTORY_FRAMES + 1):start + 1]:
                assert item["observed_frames"] <= HISTORY_FRAMES
            replay = runner.plan(features, states, list(z["actions"][:start]), instruction, generator)
            length = int(z["plan_lengths"][index])
            expected_actions = z["planned_actions"][planned_offset:planned_offset + length]
            expected_visual = z["planned_visual_features"][planned_offset:planned_offset + length]
            goal_error = float(np.max(np.abs(replay.goal - z["planned_goal_features"][index])))
            probability_error = float(np.max(np.abs(replay.probabilities - z["duration_probabilities"][index])))
            action_error = float(np.max(np.abs(replay.actions - expected_actions)))
            visual_error = float(np.max(np.abs(replay.visual - expected_visual)))
            np.testing.assert_allclose(replay.actions, expected_actions, rtol=5e-3, atol=5e-3)
            records.append({"start_step": start, "planned_steps": length, "estimated_steps": replay.estimated_steps,
                            "goal_max_abs_error": goal_error, "probability_max_abs_error": probability_error,
                            "actions_max_abs_error": action_error, "visual_max_abs_error": visual_error,
                            "holding_probability_at_start": holding[start]["probability"],
                            "holding_certain_at_start": holding[start]["threshold_confident"]})
            planned_offset += length
    handle.remove()
    return records, captured[0]


def main():
    """只运行固定既有证据的确定性核验；任一计划不一致则报错，保留不通过结果供排查。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = json.loads((EVALUATION / "episodes.json").read_text())
    protected = [RUN / "best.pt", RUN / "latest.pt", LEARNING / "configs/stage-one-fresh-20261211.yaml"]
    before = {str(path): digest(path) for path in protected}
    results = {"action_audit": audit_actions(rows), "training_evidence": inspect_saved_training(),
               "grasp_contacts": grasp_contact_evidence(rows), "replayed": [], "new_parameter_updates": 0,
               "new_simulation_episodes": 0, "protected_before": before}
    through_step = next(row["first_new_actual_hold_step"] for row in rows if row["task"] == 34 and row["init"] == 11 and row["additional_step"] == 29000)
    results["replay_through_existing_hold_frame"] = through_step
    config = yaml.safe_load((LEARNING / "configs/tasks.yaml").read_text())["tasks"]
    text = encode_instructions([config[task]["language_dataset"] for task in (34, 38)])
    instruction = InstructionFeatures(text.tokens[:1].cuda(), text.mask[:1].cuda())
    patches = [patch.object(torch.optim.Muon, "step", forbidden_action),
               patch.object(torch.optim.AdamW, "step", forbidden_action),
               patch.object(torch.optim.SGD, "step", forbidden_action),
               patch.object(runtime, "make_holding_env", forbidden_action),
               patch.object(control, "make_env", forbidden_action)]
    try:
        for protection in patches:
            protection.start()
        for role, step in [("best", 29000), ("latest", 30000)]:
            checkpoint = torch.load(RUN / f"{role}.pt", map_location="cpu", weights_only=False)
            runner = runtime.RouteOneHoldingRunner(checkpoint, text.tokens.shape[-1], "cuda", over_32="cap")
            row = next(row for row in rows if row["task"] == 34 and row["init"] == 11 and row["additional_step"] == step)
            wrist_check = verify_recorded_wrist_prefix(row, runner, through_step)
            replay, captured = replay_through_grasp_evidence(row, runner, instruction, "cuda", through_step)
            layer_check = compare_zero_position_layer(runner.model.transformer.blocks.layers[0], captured, "cuda")
            results["replayed"].append({"role": role, "step": step, "task": 34, "init": 11,
                                        "plans": replay, "wrist_prefix_replay": wrist_check, "complete_layer_zero_rotation_check": layer_check})
            del runner, checkpoint
            torch.cuda.empty_cache()
        results["passed"] = True
    except BaseException as error:
        results["passed"] = False
        results["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        for protection in reversed(patches):
            protection.stop()
        results["protected_after"] = {str(path): digest(path) for path in protected}
        assert results["protected_after"] == before
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in results.items() if key not in {"action_audit", "training_evidence"}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
