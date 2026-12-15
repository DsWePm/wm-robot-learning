"""运行路线一闭环并保存完整计划与实际轨迹；可显式选择原放盘验收或用户确认的松爪撤离验收。"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import yaml

LEARNING = Path(__file__).resolve().parents[1]
LAB = LEARNING.parent / "wm-robot-lab"
sys.path.insert(0, str(LEARNING / "src"))

import closed_loop as cl
from collect_branches import Recorder, step
from eval_route_one_paired_grasp import LIFT_HEIGHT_M, lift_progress
from eval_wm import probe_z
from instruction import InstructionFeatures, encode_instructions
from joint_data import MANIFEST
from artifact_paths import historical_weight
from joint_transformer import GoalConditionedJointTransformer
from route_one_flow import sample_joint_flow
from route_one_subgoals import HISTORY_FRAMES, MAX_CHUNK_STEPS, select_release_subgoals
from run_grasp_policy_pilot import Observer
from run_monitor import RunLogger
from train_route_one import file_digest
from wm_data import Normalizer
from world_model import A_DIM, F_DIM, N_CELLS

# 当前基线由用户确认为9000次；历史对照脚本需显式提供历史权重。
MODEL_CHECKPOINT = LAB / "outputs/route-one/release-withdraw-seed7-20261125/best.pt"
CAMERA_PROBE = LAB / "outputs/grasp-keypoints/bowl_probe.npz"
PROBE_REFERENCE = LAB / "outputs/wm-v1/ckpt/mse_seed0.pt"
VALIDATION_STARTS = range(10, 15)


def read_rows(path):
    """以字典列表读取评估清单，保留 CSV 字段名。"""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def training_start_ids():
    """收集训练示教已出现的任务与初始状态，用于标明布局覆盖情况。"""
    origins = {
        (row["task"], row["episode"]): int(row["init"])
        for row in read_rows(LEARNING / "reports/d4-branches/manifest.csv")
    }
    return {
        (int(row["task"]), origins[row["task"], row["episode"]])
        for row in read_rows(MANIFEST)
        if row["split"] == "train"
    }


def padded_history(features, states, actions, normalizer):
    """取最近的历史记录并在不足时补齐，同时生成实际有效帧掩码。"""
    count = min(features.size(1), HISTORY_FRAMES)
    images = features.new_zeros((1, HISTORY_FRAMES, N_CELLS, F_DIM))
    robot = states.new_zeros((1, HISTORY_FRAMES, states.size(-1)))
    previous_actions = states.new_zeros((1, HISTORY_FRAMES - 1, A_DIM))
    valid = torch.zeros((1, HISTORY_FRAMES), device=features.device, dtype=torch.bool)
    images[:, -count:] = features[:, -count:]
    robot[:, -count:] = states[:, -count:]
    valid[:, -count:] = True
    if count > 1:
        actual = torch.as_tensor(np.stack(actions[-(count - 1):]), device=features.device, dtype=torch.float32)
        previous_actions[:, -(count - 1):] = (actual - normalizer["a_mean"]) / normalizer["a_std"]
    return images, robot, previous_actions, valid


class Plan(NamedTuple):
    """一次联合规划的目标、步数分布、动作和未来视觉特征；动作为空表示显式拒绝执行。"""
    goal: np.ndarray
    probabilities: np.ndarray
    estimated_steps: int
    actions: np.ndarray | None
    visual: np.ndarray | None


class EpisodeStart(NamedTuple):
    """已恢复现场的真实历史与首计划；腕部历史必须由调用方明确初始化，不能喂真实未来。"""
    observation: dict
    images: list[np.ndarray]
    states: list[np.ndarray]
    actions: np.ndarray
    first_plan: Plan
    # 仅在调用方已用完整真实腕部历史初始化回调后显式置真；旧调用默认拒绝。
    observation_history_initialized: bool = False


class RouteOneRunner:
    """以冻结的目标、步数和联合流网络规划动作，共用既有相机失跟检查与标准化。"""
    def __init__(self, checkpoint, instruction_width, device, over_32):
        """加载冻结模型、标准化器、空间编码器及相机位置读出，初始化评估随机流。"""
        self.device = device
        self.over_32 = over_32
        self.config = checkpoint["snapshot"]["config"]
        self.norm = Normalizer.from_state_dict(checkpoint["normalizer"])
        self.observer = Observer(self.norm, device)
        self.model = GoalConditionedJointTransformer(
            **self.config["model"], text_width=instruction_width,
        ).to(device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

        # 相机读出使用同一份 PCA 特征，但沿用历史 WM 的视觉缩放系数。
        scale_file = LEARNING.parent / "wm-robot-lab/data/runtime/visual-probe-reference.json"
        if scale_file.exists():
            scale_record = json.loads(scale_file.read_text())
            if scale_record["source_checkpoint"] != str(PROBE_REFERENCE):
                raise ValueError("相机探针缩放统计对应的历史版本不一致。")
            reference_scale = float(scale_record["img_scale"])
        else:
            # 旧机器首次复现可只读归档统计；清理后的当前机器使用上面的小型JSON，不载旧模型。
            old_checkpoint = torch.load(historical_weight(PROBE_REFERENCE), map_location="cpu", weights_only=False)
            reference_scale = float(old_checkpoint["norm"]["img_scale"])
        if not np.isfinite(reference_scale) or reference_scale <= 0:
            raise ValueError("相机探针历史缩放系数必须为正有限数。")
        self.probe_scale_ratio = self.norm.img_scale / reference_scale
        with np.load(CAMERA_PROBE, allow_pickle=False) as data:
            self.camera_probe = {
                name: torch.as_tensor(data[name], device=device, dtype=torch.float32) for name in ("W", "xm", "ym")
            }

    def observe(self, images, states):
        """把当前相机和机械臂状态转换成模型所需的规范化观测。"""
        features, robot = self.observer.features(images, states)
        bowl_height_m = (probe_z(self.camera_probe, features[0] * self.probe_scale_ratio) / 100).cpu().numpy()
        if not np.isfinite(bowl_height_m).all():
            raise FloatingPointError("The live camera readout contains non-finite heights.")
        return features, robot, bowl_height_m

    @torch.inference_mode()
    def plan(self, features, states, actions, instruction, generator):
        """由真实历史预测目标、步数和联合动作块，按当前超过上限规则截取并还原动作。"""
        images, robot, previous_actions, valid = padded_history(features, states, actions, self.observer.nt)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            history = self.model.encode_history(
                visual=images, robot_state=robot, executed_actions=previous_actions,
                valid=valid, instruction=instruction,
            )
            goal = self.model.predict_goal(history)
            logits = self.model.predict_steps(history, goal).float()[0]
            probabilities = logits.softmax(dim=0).cpu().numpy()
            goal_array = goal[0].float().cpu().numpy()
            if not (np.isfinite(probabilities).all() and np.isfinite(goal_array).all()):
                raise FloatingPointError("The goal or duration prediction is non-finite.")
            estimate = int(probabilities.argmax()) + 1
            if estimate > MAX_CHUNK_STEPS and self.over_32 == "stop":
                return Plan(goal_array, probabilities, estimate, None, None)
            chunk_steps = min(estimate, MAX_CHUNK_STEPS)

            generated = sample_joint_flow(
                self.model, history, goal_features=goal,
                chunk_steps=torch.tensor([chunk_steps], device=self.device),
                iterations=self.config["eval"]["flow_iterations"], generator=generator,
            )
        raw = generated.actions[0].float().cpu().numpy()
        actions = np.clip(raw * self.norm.a_std + self.norm.a_mean, -1.0, 1.0)
        actions[:, 6] = np.where(raw[:, 6] > 0, 1.0, -1.0)
        visual = generated.visual[0].float().cpu().numpy()
        if not (np.isfinite(actions).all() and np.isfinite(visual).all()):
            raise FloatingPointError("The jointly generated controls or visuals are non-finite.")
        return Plan(goal_array, probabilities, estimate, actions, visual)


def check_bowl_following(states, actions, bowl_heights, start, end, confirm_frames, allowed_lag_m):
    """先检查合爪后手是否上抬，再用相机读出判断碗是否跟随；物体真值不参与此控制判断。"""
    recent = slice(max(start + 1, end - confirm_frames + 1), end + 1)
    hand_rise = np.asarray(states)[recent, 2] - states[start][2]
    bowl_rise = np.asarray(bowl_heights)[recent] - bowl_heights[start]
    enough_frames = end - start >= confirm_frames
    grip_closed = enough_frames and np.all(np.asarray(actions[end - confirm_frames:end])[:, 6] > 0)
    hand_lifted = grip_closed and np.all(hand_rise >= LIFT_HEIGHT_M)
    lagging = hand_lifted and np.all(hand_rise - bowl_rise > allowed_lag_m)
    return {
        "hand_lift_confirmed": bool(hand_lifted),
        "bowl_lagging": bool(lagging),
        "hand_rise_cm": float(hand_rise[-1] * 100),
        "bowl_rise_cm": float(bowl_rise[-1] * 100),
    }



def check_continuous_bowl_following(
    states, actions, bowl_heights, end, comparison_steps, confirm_frames, allowed_lag_m,
):
    """跨动作块取最近的真实控制步，沿用原抬手与碗落后判据。

    只接收机械臂、已执行命令与相机估计高度；不接收仿真物体真值。
    输出属于未跟随的证据，不等于确认先前抓稳后滑落，也不覆盖所有横向失效。
    """
    if comparison_steps < confirm_frames or confirm_frames < 1:
        raise ValueError("比较窗必须容纳原确认帧数。")
    start = max(0, end - comparison_steps)
    evidence = check_bowl_following(
        states, actions, bowl_heights, start, end, confirm_frames, allowed_lag_m,
    )
    return {**evidence, "evidence_start_step": start, "evidence_end_step": end}


def release_evidence(recorder, criteria):
    """按已经观测到的真实轨迹核对松爪和撤离；物体真值只供验收，不传给规划器。"""
    states, objects, success = recorder.arrays()
    commands = np.asarray(recorder.act, dtype=np.float64).reshape(-1, A_DIM)
    return select_release_subgoals(
        hand_xyz=states[:, :3], bowl_xyz=objects[:, 0], plate_xyz=objects[:, 2],
        success=success, gripper_widths=np.abs(states[:, 6] - states[:, 7]),
        gripper_commands=commands[:, 6], criteria=criteria,
    )


def episode_completed(recorder, criteria=None):
    """旧调用沿用首次环境成功；显式新验收要求实际松爪与稳定撤离均有证据。

    只决定是否结束整回合，不用物体真值挑目标、估长度、生成动作或触发中途重算。
    不向后补动作，也不把尚未观察到的未来当作稳定证据。
    """
    if criteria is None:
        return bool(recorder.succ[-1])
    if not recorder.act:
        return False
    return any("stable_withdrawal" in point.reasons
               for point in release_evidence(recorder, criteria).candidates)


def run_episode(
    env, initial, layout_seed, runner, instruction, generator, on_check, *,
    start_context=None, completion_criteria=None, carry_check="segment", observation_hook=None,
):
    """执行原反馈控制并记录每步轨迹；可显式使用完整松爪撤离作为整回合终点。

    默认保留已测基线分段检测；用户确认的连续诊断须显式选择。新验收只结束整回合。
    可选回调逐真实控制步接收观测与此前实际动作，默认不启用，不改变旧控制分支。
    """
    if carry_check not in {"segment", "continuous"}:
        raise ValueError("未知的碗跟随检测模式。")
    if (observation_hook is not None and start_context is not None
            and not getattr(start_context, "observation_history_initialized", False)):
        raise ValueError("恢复起点没有初始化真实腕部历史，不能静默接入不完整的持物观测。")
    recorder = Recorder()
    if start_context is None:
        observation = cl.reset_to(env, initial, layout_seed)
        history_images = [cl.obs_image(observation)]
        history_states = [cl.state_from_obs(observation)]
        action_history = []
    else:
        observation = start_context.observation
        history_images = start_context.images
        history_states = start_context.states
        action_history = list(start_context.actions)
    recorder.add(env, observation)
    if observation_hook is not None:
        observation_hook(0, observation, None)
    features, states, first_height = runner.observe(history_images, history_states)
    heights = first_height[-1:].tolist()
    plans, plan_log, checks = [], [], []
    pending = None
    reason_for_plan = "initial_observation"
    check_steps = runner.config["eval"]["control_steps_per_check"]
    step_limit = runner.config["eval"]["max_steps_per_episode"]
    confirm_frames = runner.config["labels"]["confirmation_steps"]
    allowed_lag = runner.config["labels"]["carried_bowl_drift_m"]
    outcome = "step_limit"
    success_outcome = "stable_withdrawal" if completion_criteria is not None else "task_success"

    while len(recorder.act) < step_limit:
        if episode_completed(recorder, completion_criteria):
            outcome = success_outcome
            break
        if pending is None:
            if not plans and start_context is not None:
                pending = start_context.first_plan
                source = "saved_first_plan"
            else:
                pending = runner.plan(features, states, action_history, instruction, generator)
                source = "live_observation"
            plans.append(pending)
            plan_log.append({
                "start_step": len(recorder.act), "reason": reason_for_plan, "source": source,
                "estimated_steps": pending.estimated_steps,
                "planned_steps": 0 if pending.actions is None else len(pending.actions),
                "mode_probability": float(pending.probabilities[pending.estimated_steps - 1]),
                "executed_steps": 0,
            })
            if pending.actions is None:
                outcome = "duration_over_32"
                break
            cursor = 0

        start = len(recorder.act)
        budget = min(check_steps, step_limit - start)
        for action in pending.actions[cursor:cursor + budget]:
            observation = step(env, action)
            recorder.add(env, observation, action)
            action_history.append(action)
            if observation_hook is not None:
                observation_hook(len(recorder.act), observation, action)
            if episode_completed(recorder, completion_criteria):
                break
        end = len(recorder.act)
        cursor += end - start
        plan_log[-1]["executed_steps"] = cursor

        new_features, new_states, new_heights = runner.observe(recorder.img[start + 1:], recorder.state[start + 1:])
        features = torch.cat((features, new_features), dim=1)[:, -HISTORY_FRAMES:]
        states = torch.cat((states, new_states), dim=1)[:, -HISTORY_FRAMES:]
        heights.extend(new_heights.tolist())
        if carry_check == "continuous":
            check = check_continuous_bowl_following(
                recorder.state, recorder.act, heights, end,
                runner.config["labels"]["comparison_steps"], confirm_frames, allowed_lag,
            )
        else:
            check = check_bowl_following(
                recorder.state, recorder.act, heights, start, end, confirm_frames, allowed_lag,
            )
            check.update(evidence_start_step=start, evidence_end_step=end)
        if episode_completed(recorder, completion_criteria):
            outcome = success_outcome
            decision = outcome
        elif end == step_limit:
            decision = outcome
        elif carry_check == "continuous" and check["bowl_lagging"]:
            # 即使短块恰好结束，也记录失跟原因；剩余动作丢弃后用真实观测重新选目标。
            reason_for_plan = decision = "camera_bowl_not_following"
            pending = None
        elif cursor == len(pending.actions):
            reason_for_plan = decision = "block_complete"
            pending = None
        elif check["bowl_lagging"]:
            reason_for_plan = decision = "camera_bowl_not_following"
            pending = None
        else:
            decision = "continue_block"
        checks.append({
            "start_step": start, "end_step": end, "plan": len(plans) - 1, "decision": decision,
            "carry_check_mode": carry_check, **check,
        })
        on_check(end, len(plans), decision)

    # 整回合执行结束后，再用物体真值核对相机判断。
    # 物体真值还用于离线评估抬起与放盘，不进入模型控制输入。
    truth_heights = [objects[0, 2] for objects in recorder.obj]
    for check in checks:
        truth = check_bowl_following(
            recorder.state, recorder.act, truth_heights, check["evidence_start_step"], check["end_step"],
            confirm_frames, allowed_lag,
        )
        check["sim_bowl_rise_cm"] = truth["bowl_rise_cm"]
        check["sim_bowl_lagging"] = truth["bowl_lagging"]
    return recorder, plans, plan_log, checks, heights, outcome


def save_episode(directory, task, init, layout_seed, seen, simulation, *, stem=None, **extra):
    """把实际状态、动作、相机帧和每次计划写入可复查产物，支持从示教恢复的起点信息。"""
    recorder, plans, plan_log, checks, heights, outcome = simulation
    stem = stem or f"task{task}-init{init}"
    action_arrays = [plan.actions for plan in plans if plan.actions is not None]
    visual_arrays = [plan.visual for plan in plans if plan.visual is not None]
    cells = plans[0].goal.shape[-2] if plans else N_CELLS
    if cells == N_CELLS * 2:
        extra["planned_visual_camera_order"] = np.asarray(["agentview", "robot0_eye_in_hand"])
    recorder.save(
        directory / f"{stem}.npz", camera_bowl_height_m=np.asarray(heights, dtype=np.float32),
        planned_goal_features=np.asarray([plan.goal for plan in plans], dtype=np.float32).reshape(-1, cells, F_DIM),
        duration_probabilities=np.asarray([plan.probabilities for plan in plans], dtype=np.float32).reshape(-1, MAX_CHUNK_STEPS + 1),
        plan_lengths=np.asarray([0 if plan.actions is None else len(plan.actions) for plan in plans], dtype=np.int64),
        planned_actions=np.concatenate(action_arrays) if action_arrays else np.empty((0, A_DIM), dtype=np.float32),
        planned_visual_features=np.concatenate(visual_arrays) if visual_arrays else np.empty(
            (0, cells, F_DIM), dtype=np.float32,
        ),
        **extra,
    )
    (directory / f"{stem}.json").write_text(
        json.dumps({"task": task, "init": init, "layout_seed": layout_seed, "plans": plan_log,
                    "checks": checks, "stop_reason": outcome}, indent=2) + "\n", encoding="utf-8",
    )
    first_lift, _ = lift_progress(recorder, recorder.obj[0][0, 2])
    replans = [check for check in checks if check["decision"] == "camera_bowl_not_following"]
    first_close = next((index for index, action in enumerate(recorder.act, start=1) if action[6] > 0), None)
    return {
        "task": task, "init": init, "layout_seed": layout_seed, "init_seen_in_training": int(seen),
        "task_success": int(outcome == "task_success"), "steps": len(recorder.act), "stop_reason": outcome,
        "plans": len(plans), "over_32_plans": sum(plan.estimated_steps > MAX_CHUNK_STEPS for plan in plans),
        "first_close_step": first_close, "first_confirmed_lift_step": first_lift,
        "peak_bowl_rise_cm": float(100 * (max(objects[0, 2] for objects in recorder.obj) - recorder.obj[0][0, 2])),
        "camera_replans": len(replans), "sim_verified_camera_replans": sum(check["sim_bowl_lagging"] for check in replans),
        "first_estimated_steps": plans[0].estimated_steps if plans else None,
        "trace": f"{stem}.npz", "decisions": f"{stem}.json",
    }


def main():
    """加载任务起点和权重，逐回合执行现有控制协议并保存汇总。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=MODEL_CHECKPOINT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--carry-check", choices=("segment", "continuous"), default="segment",
                        help="连续模式为已确认的候选诊断，沿用原阈值；检测误报尚待解决，原基线默认分段模式。")
    parser.add_argument("--over-32", choices=("stop", "cap"), default="stop",
                        help="End the episode, or plan the first 32 steps when the duration exceeds 32.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint["snapshot"]["replay_manifest_sha256"] != file_digest(MANIFEST):
        raise ValueError("The current training replay list does not match the model checkpoint.")
    seen_starts = training_start_ids()
    task_config = yaml.safe_load((LEARNING / "configs/tasks.yaml").read_text(encoding="utf-8"))
    tasks = tuple(cl.SUITE_ID)
    sentences = [task_config["tasks"][task]["language_dataset"] for task in tasks]
    text = encode_instructions(sentences)
    runner = RouteOneRunner(checkpoint, text.tokens.size(-1), args.device, args.over_32)
    total = len(tasks) * len(VALIDATION_STARTS)
    protocol = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": file_digest(args.checkpoint),
        "optimizer_updates": checkpoint["step"], "tasks_and_instructions": dict(zip(tasks, sentences)),
        "initial_state_ids": list(VALIDATION_STARTS), "eval": runner.config["eval"],
        "seed": runner.config["train"]["seed"], "start": "simulator_reset_without_demo_prefix",
        "lift_height_m": LIFT_HEIGHT_M, "confirmation_frames": runner.config["labels"]["confirmation_steps"],
        "camera_lag_m": runner.config["labels"]["carried_bowl_drift_m"],
        "carry_check": args.carry_check,
        "carry_comparison_steps": runner.config["labels"]["comparison_steps"],
        "camera_probe": str(CAMERA_PROBE), "probe_scale_reference": str(PROBE_REFERENCE),
        "duration": {"selection": "highest_probability_class", "over_32": args.over_32,
                     "minimum_probability": None},
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    monitor = RunLogger(
        f"route-one/{args.out.name}", total=total, unit="回合",
        group="路线一评估", meta={"output": str(args.out), "checkpoint": checkpoint["step"]},
    )
    results = []
    try:
        with (args.out / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = None
            for task_index, task in enumerate(tasks):
                instruction = InstructionFeatures(
                    text.tokens[task_index:task_index + 1].to(args.device),
                    text.mask[task_index:task_index + 1].to(args.device),
                )
                env, initials = cl.make_env(task)
                try:
                    for init in VALIDATION_STARTS:
                        print(f"Starting task {task}, initial state {init}", flush=True)
                        layout_seed = cl.layout_seed(task, init)
                        generator = torch.Generator(device=args.device).manual_seed(protocol["seed"])

                        def live_progress(control_steps, plan_count, decision):
                            """在每次检查时更新监视状态，显示控制步数、计划数量和判断原因。"""
                            monitor.update_meta(task=task, initial_state=init, control_steps=control_steps,
                                                plans=plan_count, decision=decision)

                        simulation = run_episode(env, initials[init], layout_seed, runner, instruction,
                                                 generator, live_progress, carry_check=args.carry_check)
                        row = save_episode(args.out, task, init, layout_seed, (task, init) in seen_starts, simulation)
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        stream.flush()
                        results.append(row)
                        monitor.log(len(results), {
                            "placement_success_rate": np.mean([item["task_success"] for item in results]),
                            "steps": row["steps"], "camera_replans": row["camera_replans"],
                        }, note=f"task {task}, init {init}: {row['stop_reason']}")
                        print(json.dumps(row), flush=True)
                finally:
                    env.close()
        summary = {
            "episodes": len(results), "placed": sum(row["task_success"] for row in results),
            "lifted": sum(row["first_confirmed_lift_step"] is not None for row in results),
            "stopped_on_duration": sum(row["stop_reason"] == "duration_over_32" for row in results),
            "over_32_plans": sum(row["over_32_plans"] for row in results),
            "camera_replans": sum(row["camera_replans"] for row in results),
            "sim_verified_camera_replans": sum(row["sim_verified_camera_replans"] for row in results),
        }
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        monitor.finish("done", summary=summary)
        print(json.dumps(summary), flush=True)
    except BaseException as error:
        monitor.finish("failed", summary={"episodes": len(results), "error": str(error)})
        raise


if __name__ == "__main__":
    main()
