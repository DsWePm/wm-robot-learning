"""从相同抓取起点配对比较两份权重和不同步数来源，保存动作与真实抬起证据。"""

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

LEARNING = Path(__file__).resolve().parents[1]
LAB = LEARNING.parent / "wm-robot-lab"
sys.path.insert(0, str(LEARNING / "src"))

import closed_loop as cl
from collect_branches import OBJ_KEYS, Recorder, step
from route_one_flow import sample_joint_flow
from route_one_subgoals import MAX_CHUNK_STEPS
from run_monitor import RunLogger
from train_route_one import build_model, file_digest, load_samplers
from world_model import A_DIM, F_DIM, N_CELLS

MODEL_RUN = LAB / "outputs/route-one/supervised-seed7"
REPLAY_ROOT = LAB / "outputs/d4-branches"
LIFT_HEIGHT_M = 0.03
LIFT_CONFIRM_STEPS = 3


@dataclass(frozen=True)
class ReplayCase:
    task: int
    episode: int
    init: int
    layout_seed: int
    start: int
    target: int
    height_reference: int
    replay: str
    window: int
    goal_row: int
    layout_in_training: bool

    @property
    def true_steps(self):
        """返回示教起点到所选目标帧的真实控制步数。"""
        return self.target - self.start


def csv_rows(path):
    """读取配对抓取试验的 CSV 清单。"""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def select_cases(train, val):
    """按已批准的抓取起点条件筛选案例，并保留对应示教和目标。"""
    locations = {
        (int(row["task"]), int(row["episode"])): row
        for row in csv_rows(LEARNING / "reports/grasp-keypoints/replay-frame-locators.csv")
        if row["recording"] == "replay" and row["split"] == "val"
    }
    origins = {}
    for row in csv_rows(LEARNING / "reports/d4-branches/manifest.csv"):
        key = (int(row["task"]), int(row["episode"]))
        origin = int(row["init"]), int(row["layout_seed"])
        if origins.setdefault(key, origin) != origin:
            raise ValueError(f"Inconsistent replay origin: {key}.")
    seen_layouts = {
        (seq["meta"]["task"], origins[seq["meta"]["task"], seq["meta"]["episode"]][0])
        for seq in train.seqs
    }
    windows = {(int(seq), int(left) + val.H - 1): index for index, (seq, left) in enumerate(val.windows)}

    cases = []
    for index, seq in enumerate(val.seqs):
        task, episode = seq["meta"]["task"], seq["meta"]["episode"]
        key = task, episode
        row = locations[key]
        start = int(row["first_close_action_index"])
        target = int(row["first_confirmed_3_steps_frame"])
        init, layout_seed = origins[key]
        if not (0 <= start < target < len(seq["rows"]) and target - start <= MAX_CHUNK_STEPS):
            raise ValueError(f"The recorded lift is outside one action block: {key}.")
        cases.append(ReplayCase(
            task, episode, init, layout_seed, start, target, int(row["height_reference_frame"]),
            row["npz_relative_to_d4"], windows[index, start], int(seq["rows"][target]),
            (task, init) in seen_layouts,
        ))
    return sorted(cases, key=lambda case: (case.task, case.episode))


def restore_start(env, inits, case, records, *, on_observation=None):
    """复原示教前缀到指定起点，必要时把中间真实观测交给回调。"""
    observation = cl.reset_to(env, inits[case.init], case.layout_seed)
    if on_observation is not None:
        on_observation(observation)
    for action in records["actions"][:case.start]:
        observation = step(env, action)
        if on_observation is not None:
            on_observation(observation)
    state = cl.state_from_obs(observation)
    objects = np.stack([observation[key] for key in OBJ_KEYS])
    if not (np.array_equal(state, records["states"][case.start])
            and np.array_equal(objects, records["objects"][case.start])):
        raise ValueError(f"Replayed start did not match its saved observation: episode {case.episode}.")
    return observation


def execute_block(env, inits, case, records, actions):
    """在同一起点执行给定动作块，逐步记录观测、动作和环境判定。"""
    recorder = Recorder()
    observation = restore_start(env, inits, case, records)
    recorder.add(env, observation)
    for action in actions:
        observation = step(env, action)
        recorder.add(env, observation, action)
    return recorder


def hold_terminal_pose(env, recorder, steps, *, rest_height=None):
    """在追加确认步内保持末端绝对位姿和夹爪命令；需要时在碗低于抬起阈值后结束保持。"""
    from robosuite.utils.transform_utils import mat2quat, quat2axisangle

    robot = env.env.robots[0]
    controller = robot.controller
    if not (controller.use_delta and controller.use_ori and controller.impedance_mode == "fixed"):
        raise ValueError("Expected fixed-gain OSC pose control with delta actions during replay.")

    bowl = env.env.objects_dict[OBJ_KEYS[0].removesuffix("_pos")]
    controller.update(force=True)
    target_pos = controller.ee_pos.copy()
    target_ori = controller.ee_ori_mat.copy()
    last_gripper = recorder.act[-1][6]
    hold_action = np.r_[target_pos, quat2axisangle(mat2quat(target_ori)), last_gripper]
    contacts = [int(env.env._check_grasp(robot.gripper, bowl))]

    # 只在追加的确认步中，把现有控制器切换到绝对目标模式。
    # 零增量会跟着仍在移动的手重新设定目标，无法真正保持块末端的位置。
    controller.use_delta = False
    try:
        for _ in range(steps):
            observation = step(env, hold_action)
            if not (np.allclose(controller.goal_pos, target_pos)
                    and np.allclose(controller.goal_ori, target_ori, atol=1e-6)):
                raise RuntimeError("The arm controller did not keep the requested pose target.")
            recorder.add(env, observation, hold_action)
            contacts.append(int(env.env._check_grasp(robot.gripper, bowl)))
            if rest_height is not None and observation[OBJ_KEYS[0]][2] - rest_height < LIFT_HEIGHT_M:
                break
    finally:
        controller.use_delta = True
    return contacts


def lift_progress(recorder, rest_height):
    """从真实位置和接触轨迹计算抬升幅度及连续确认帧数。"""
    first_confirmed_step = None
    consecutive = 0
    for index, objects in enumerate(recorder.obj[1:], start=1):
        if objects[0, 2] - rest_height >= LIFT_HEIGHT_M:
            consecutive += 1
            if consecutive == LIFT_CONFIRM_STEPS and first_confirmed_step is None:
                first_confirmed_step = index
        else:
            consecutive = 0
    return first_confirmed_step, consecutive


def execute_lift_block(env, inits, case, records, actions, rest_height):
    """执行动作块并按既有规则补足末尾抬起确认帧，记录保持和提前退出原因。"""
    recorder = execute_block(env, inits, case, records, actions)
    first_confirmed_step, consecutive = lift_progress(recorder, rest_height)
    hold_contacts = []
    if first_confirmed_step is None and consecutive > 0:
        hold_contacts = hold_terminal_pose(
            env, recorder, LIFT_CONFIRM_STEPS - consecutive, rest_height=rest_height,
        )
    return recorder, hold_contacts


def measured_outcome(recorder, rest_height, check_every, *, planned_steps):
    """汇总真实轨迹的抬升、夹持和放盘指标，不把物体真值反馈给模型。"""
    states, objects, success = recorder.arrays()
    heights = objects[1:, 0, 2] - rest_height
    confirmed, _ = lift_progress(recorder, rest_height)
    steps = len(heights)
    checks = list(range(check_every, planned_steps, check_every)) + [planned_steps]
    if steps > planned_steps:
        checks.append(steps)
    closings = np.flatnonzero(np.asarray(recorder.act)[:, 6] > 0)
    opening = np.abs(states[:, 6] - states[:, 7])
    hand_shift = states[:, 2] - states[0, 2]
    bowl_shift = objects[:, 0, 2] - objects[0, 0, 2]
    return {
        "planned_steps": planned_steps,
        "executed_steps": steps,
        "hold_steps": steps - planned_steps,
        "lift_confirmed_during_hold": int(confirmed is not None and confirmed > planned_steps),
        "replay_lift_confirmed": int(confirmed is not None),
        "first_confirmed_lift_step": confirmed if confirmed is not None else "",
        "planned_final_bowl_lift_cm": float(heights[planned_steps - 1] * 100),
        "max_bowl_lift_cm": float(heights.max() * 100),
        "final_bowl_lift_cm": float(heights[-1] * 100),
        "max_hand_rise_cm": float(hand_shift[1:].max() * 100),
        "min_gripper_opening_cm": float(opening[1:].min() * 100),
        "first_close_step": int(closings[0] + 1) if closings.size else "",
        "task_success": int(success[:planned_steps + 1].any()),
        "checkpoints": json.dumps([{
            "step": index, "hand_rise_cm": round(float(hand_shift[index] * 100), 4),
            "bowl_rise_cm": round(float(bowl_shift[index] * 100), 4),
        } for index in checks]),
    }


@torch.inference_mode()
def predict_plans(model, val, case, normalization, iterations, seed_noise, use_amp):
    """在相同观测和噪声条件下生成真实步数与自估步数的配对计划。"""
    indices = np.array([case.window])
    batch = val.batch(indices, packed=True)
    goal = val.feats[[case.goal_row]].float() / val.img_scale
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        history = model.encode_observation_batch(batch)
        probabilities = model.predict_steps(history, goal).float().softmax(dim=-1)[0]
        estimate = int(probabilities.argmax()) + 1
        plans = {}
        for condition, length in (("demonstrated_steps", case.true_steps),
                                  ("estimated_steps", min(estimate, MAX_CHUNK_STEPS))):
            prediction = sample_joint_flow(
                model, history, goal_features=goal, chunk_steps=torch.tensor([length], device=val.dev),
                iterations=iterations, noise=(seed_noise[0][:, :length], seed_noise[1][:, :length]),
            )
            raw = prediction.actions[0].float().cpu().numpy()
            features = prediction.visual[0].float().cpu().numpy()
            if not np.isfinite(raw).all() or not np.isfinite(features).all():
                raise FloatingPointError(f"Non-finite prediction for episode {case.episode}.")
            actions = np.clip(raw * normalization["a_std"] + normalization["a_mean"], -1.0, 1.0)
            actions[:, 6] = np.where(raw[:, 6] > 0, 1.0, -1.0)
            plans[condition] = (actions, features, raw)
    return plans, estimate, probabilities.cpu().numpy()


def summarize(rows):
    """按权重和步数来源汇总抬起、接触及动作块结果。"""
    summary = {}
    for key in sorted({(row["checkpoint"], row["condition"]) for row in rows}):
        group = [row for row in rows if (row["checkpoint"], row["condition"]) == key]
        summary[f"{key[0]}/{key[1]}"] = {
            "cases": len(group),
            "confirmed_lifts": sum(row["replay_lift_confirmed"] for row in group),
            "blocks_requiring_hold": sum(row["hold_steps"] > 0 for row in group),
            "lifts_confirmed_during_hold": sum(row["lift_confirmed_during_hold"] for row in group),
            "complete_task_successes": sum(row["task_success"] for row in group),
            "median_peak_bowl_lift_cm": float(np.median([row["max_bowl_lift_cm"] for row in group])),
        }
    return summary


def main():
    """执行配对抓取评估并保存计划、真实轨迹和统计。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-run", type=Path, default=MODEL_RUN)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    labels = args.model_run / "subgoals.csv"
    paths = [args.model_run / name for name in ("best.pt", "latest.pt")]
    checkpoints = [torch.load(path, map_location="cpu", weights_only=False) for path in paths]
    config = checkpoints[0]["snapshot"]["config"]
    if any(chk["snapshot"]["config"] != config or chk["snapshot"]["labels_sha256"] != file_digest(labels)
           for chk in checkpoints):
        raise ValueError("Checkpoint provenance does not match the replay data.")
    train, val, norm, _ = load_samplers(labels, args.device)
    normalized = norm.state_dict()
    for checkpoint in checkpoints:
        if any(not np.array_equal(value, checkpoint["normalizer"][key]) for key, value in normalized.items()):
            raise ValueError("The evaluated replay normalization differs from the checkpoint.")
    cases = select_cases(train, val)
    models = []
    for checkpoint in checkpoints:
        model = build_model(config, val, args.device)
        model.load_state_dict(checkpoint["model"], strict=True)
        models.append((checkpoint["step"], model.eval()))

    iterations = config["eval"]["flow_iterations"]
    check_every = config["eval"]["control_steps_per_check"]
    seed = config["train"]["seed"]
    rng = torch.Generator(device=args.device).manual_seed(seed)
    (args.out / "cases.json").write_text(
        json.dumps({"cases": [asdict(case) for case in cases], "flow_iterations": iterations,
                    "seed": seed, "first_observation": "first_close_action_index",
                    "target": "first_confirmed_3_steps_frame", "check_every": check_every,
                    "lift_confirmation": {"height_m": LIFT_HEIGHT_M, "consecutive_frames": LIFT_CONFIRM_STEPS,
                                          "terminal_hold": "only_missing_frames"},
                    "checkpoint_hashes": {path.name: file_digest(path) for path in paths}}, indent=2) + "\n",
        encoding="utf-8",
    )
    monitor = RunLogger(
        f"route-one/{args.out.name}", total=len(cases) * (2 * len(models) + 1),
        unit="段", group="路线一评估", meta={"scope": "development grasp blocks", "output": str(args.out)},
    )

    env, inits, current_task = None, None, None
    rows = []
    try:
        with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as results_file:
            writer = None

            def persist(case, name, condition, estimated, recorder, rest, planned_steps, hold_contacts=(), **extra):
                """及时保存已完成案例的明细与汇总，便于中断后复查。"""
                nonlocal writer
                filename = f"task{case.task}-ep{case.episode}-{name}-{condition}.npz"
                row_outcome = measured_outcome(recorder, rest, check_every, planned_steps=planned_steps)
                recorder.save(
                    args.out / filename, planned_steps=planned_steps, bowl_rest_height_m=rest,
                    action_modes=["delta"] * planned_steps + ["absolute_pose"] * row_outcome["hold_steps"],
                    two_finger_contact_from_original_end=np.asarray(hold_contacts, dtype=bool),
                    **extra,
                )
                row = {
                    "task": case.task, "episode": case.episode, "init": case.init,
                    "layout_in_training": int(case.layout_in_training),
                    "checkpoint": name, "condition": condition, "start_frame": case.start,
                    "target_frame": case.target, "true_steps": case.true_steps,
                    "estimated_class": ">32" if estimated == MAX_CHUNK_STEPS + 1 else estimated,
                    **row_outcome,
                    "two_finger_contact_from_original_end": json.dumps(list(hold_contacts)),
                    "trace": filename,
                }
                if writer is None:
                    writer = csv.DictWriter(results_file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                results_file.flush()
                rows.append(row)
                monitor.progress(len(rows), force=True)
                print(f"task {case.task} ep {case.episode} {name}/{condition}: "
                      f"{row['planned_steps']} planned + {row['hold_steps']} hold steps, "
                      f"lift={row['replay_lift_confirmed']}, "
                      f"peak={row['max_bowl_lift_cm']:.2f} cm", flush=True)
                return row

            for case in cases:
                if current_task != case.task:
                    if env is not None:
                        env.close()
                    env, inits = cl.make_env(case.task)
                    current_task = case.task
                with np.load(REPLAY_ROOT / case.replay, allow_pickle=False) as data:
                    records = {key: data[key] for key in ("actions", "states", "objects")}
                rest = float(records["objects"][case.height_reference, 0, 2])
                demonstrated = records["actions"][case.start:case.target]
                control = execute_block(env, inits, case, records, demonstrated)
                result = persist(case, "demonstration", "reference", "", control, rest, len(demonstrated))
                if not result["replay_lift_confirmed"]:
                    raise RuntimeError(f"The replay lift control failed for episode {case.episode}.")

                noise = (
                    torch.randn(1, MAX_CHUNK_STEPS, N_CELLS, F_DIM, device=args.device, generator=rng),
                    torch.randn(1, MAX_CHUNK_STEPS, A_DIM, device=args.device, generator=rng),
                )
                for steps, model in models:
                    options, estimate, probabilities = predict_plans(
                        model, val, case, normalized, iterations, noise, args.device == "cuda",
                    )
                    for condition, (actions, visuals, raw) in options.items():
                        rollout, contacts = execute_lift_block(env, inits, case, records, actions, rest)
                        persist(case, str(steps), condition, estimate, rollout, rest, len(actions), contacts,
                                generated_visual_features=visuals, generated_actions_raw=raw,
                                step_probabilities=probabilities)
        summary = summarize(rows)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        monitor.finish("done", summary=summary)
        print(json.dumps(summary), flush=True)
    except BaseException as error:
        monitor.finish("failed", summary={"completed_blocks": len(rows), "error": str(error)})
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
