"""固定示教步数，对比真实目标帧和模型自产目标帧对放盘动作生成的影响。"""

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from eval_route_one_paired_grasp import (
    LAB,
    MODEL_RUN,
    REPLAY_ROOT,
    RunLogger,
    build_model,
    cl,
    csv_rows,
    execute_block,
    file_digest,
    load_samplers,
    sample_joint_flow,
    select_cases,
)
from route_one_subgoals import MAX_CHUNK_STEPS
from world_model import A_DIM, F_DIM, N_CELLS


def placement_cases(train, val, labels_path):
    """从已批准示教中筛出未完成放盘的起点，保留示教目标帧与真实剩余步数。"""
    labelled = {}
    for row in csv_rows(labels_path):
        if row["split"] == "val" and "task_success" in row["goal_reasons"].split(","):
            labelled.setdefault((int(row["task"]), int(row["episode"])), []).append(row)
    sequences = {
        (seq["meta"]["task"], seq["meta"]["episode"]): (index, seq)
        for index, seq in enumerate(val.seqs)
    }
    windows = {
        (int(sequence), int(left) + val.H - 1): index
        for index, (sequence, left) in enumerate(val.windows)
    }
    result, excluded = [], []
    for lifted in select_cases(train, val):
        key = lifted.task, lifted.episode
        eligible = [
            row for row in labelled.get(key, ())
            if int(row["start_frame"]) >= lifted.target
            and 1 <= int(row["remaining_steps"]) <= MAX_CHUNK_STEPS
        ]
        if not eligible:
            raise ValueError(f"No approved final-goal label fits one block for {key}.")
        selected = min(eligible, key=lambda row: int(row["start_frame"]))
        start, target = int(selected["start_frame"]), int(selected["goal_frame"])
        with np.load(REPLAY_ROOT / lifted.replay, allow_pickle=False) as replay:
            if replay["success"][start]:
                excluded.append({
                    "task": lifted.task, "episode": lifted.episode, "start": start, "target": target,
                    "reason": "the selected start already satisfies the placement success condition",
                })
                continue
        sequence_index, sequence = sequences[key]
        window = windows[sequence_index, start]
        goal_row = int(sequence["rows"][target])
        if int(val.goal_rows[window]) != goal_row or int(val.remaining_steps[window]) != target - start:
            raise ValueError(f"The placement case and the existing training labels differ for {key}.")
        result.append(replace(
            lifted, start=start, target=target, window=window, goal_row=goal_row,
        ))
    return result, excluded


@torch.inference_mode()
def generate_plans(model, val, case, norm, noise, iterations):
    """在相同历史、真实长度和初始噪声下，对比示教目标与模型自产目标生成的动作块。"""
    batch = val.batch(np.asarray([case.window]), packed=True)
    demonstrated_goal = batch["goal_features"]
    with torch.autocast("cuda", dtype=torch.float16, enabled=val.dev == "cuda"):
        history = model.encode_observation_batch(batch)
        predicted_goal = model.predict_goal(history).float()
        if not torch.isfinite(predicted_goal).all():
            raise FloatingPointError(f"Non-finite goal for episode {case.episode}.")
        options = []
        for condition, goal in (
            ("demonstrated_goal", demonstrated_goal),
            ("predicted_goal", predicted_goal),
        ):
            generated = sample_joint_flow(
                model, history, goal_features=goal,
                chunk_steps=torch.tensor([case.true_steps], dtype=torch.long, device=val.dev),
                iterations=iterations, noise=noise,
            )
            raw = generated.actions[0].float().cpu().numpy()
            visual = generated.visual[0].float().cpu().numpy()
            if not (np.isfinite(raw).all() and np.isfinite(visual).all()):
                raise FloatingPointError(f"Non-finite plan for episode {case.episode}.")
            actions = np.clip(raw * norm.a_std + norm.a_mean, -1.0, 1.0)
            actions[:, 6] = np.where(raw[:, 6] > 0, 1.0, -1.0)
            goal_error = float((goal.float() - demonstrated_goal).square().mean())
            options.append((
                condition, actions, {
                    "goal_features_used": goal[0].float().cpu().numpy(),
                    "demonstrated_goal_features": demonstrated_goal[0].float().cpu().numpy(),
                    "predicted_goal_features": predicted_goal[0].cpu().numpy(),
                    "generated_visual_features": visual, "generated_actions_raw": raw,
                }, goal_error,
            ))
    return options


def measured_placement(recorder, records, case):
    """统计整块首次达标、末帧达标及相对盘子的位置变化。"""
    states, objects, success = recorder.arrays()
    attained = np.flatnonzero(success[1:])
    if success[0]:
        raise ValueError(f"The starting state was already successful for episode {case.episode}.")
    target_objects = records["objects"][case.target]
    target_state = records["states"][case.target]
    return {
        "executed_steps": len(recorder.act),
        "task_success": int(attained.size > 0),
        "final_task_success": int(success[-1]),
        "first_success_step": int(attained[0] + 1) if attained.size else "",
        "initial_bowl_lift_cm": float(
            (objects[0, 0, 2] - records["objects"][case.height_reference, 0, 2]) * 100,
        ),
        "final_bowl_plate_xy_cm": float(np.linalg.norm(objects[-1, 0, :2] - objects[-1, 2, :2]) * 100),
        "final_bowl_endpoint_error_cm": float(np.linalg.norm(objects[-1, 0] - target_objects[0]) * 100),
        "final_hand_endpoint_error_cm": float(np.linalg.norm(states[-1, :3] - target_state[:3]) * 100),
        "last_gripper_command": float(recorder.act[-1][6]),
    }


def summarize(rows):
    """按权重和目标来源汇总单块放盘判定，区分曾经达标与末帧达标。"""
    summary = {}
    for checkpoint, condition in sorted({(row["checkpoint"], row["condition"]) for row in rows}):
        group = [row for row in rows if (row["checkpoint"], row["condition"]) == (checkpoint, condition)]
        summary[f"{checkpoint}/{condition}"] = {
            "cases": len(group),
            "task_successes": sum(row["task_success"] for row in group),
            "final_task_successes": sum(row["final_task_success"] for row in group),
            "median_final_bowl_endpoint_error_cm": float(np.median([
                row["final_bowl_endpoint_error_cm"] for row in group
            ])),
        }
    paired = {}
    for checkpoint in sorted({row["checkpoint"] for row in rows if row["checkpoint"] != "demonstration"}):
        reference = {
            (row["task"], row["episode"]): row for row in rows
            if row["checkpoint"] == checkpoint and row["condition"] == "demonstrated_goal"
        }
        predicted = {
            (row["task"], row["episode"]): row for row in rows
            if row["checkpoint"] == checkpoint and row["condition"] == "predicted_goal"
        }
        if reference.keys() != predicted.keys():
            raise ValueError(f"Unpaired placement conditions for checkpoint {checkpoint}.")
        pairs = [(reference[key]["task_success"], predicted[key]["task_success"]) for key in reference]
        paired[checkpoint] = {
            "both_successful": sum(bool(left and right) for left, right in pairs),
            "demonstrated_goal_only": sum(bool(left and not right) for left, right in pairs),
            "predicted_goal_only": sum(bool(right and not left) for left, right in pairs),
            "neither_successful": sum(bool(not left and not right) for left, right in pairs),
        }
    return {"groups": summary, "paired": paired}


def main():
    """恢复相同放盘状态，执行两种目标来源对照并保存实际轨迹。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-run", type=Path, default=MODEL_RUN)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    label_path = args.model_run / "subgoals.csv"
    paths = [args.model_run / name for name in ("best.pt", "latest.pt")]
    checkpoints = [torch.load(path, map_location="cpu", weights_only=False) for path in paths]
    config = checkpoints[0]["snapshot"]["config"]
    if any(checkpoint["snapshot"]["config"] != config
           or checkpoint["snapshot"]["labels_sha256"] != file_digest(label_path) for checkpoint in checkpoints):
        raise ValueError("The evaluated checkpoints and labels have different provenance.")
    train, val, norm, _ = load_samplers(label_path, args.device)
    for checkpoint in checkpoints:
        if any(not np.array_equal(value, checkpoint["normalizer"][name])
               for name, value in norm.state_dict().items()):
            raise ValueError("Checkpoint normalization differs from the placement replay data.")
    cases, excluded = placement_cases(train, val, label_path)
    models = []
    for checkpoint in checkpoints:
        model = build_model(config, val, args.device)
        model.load_state_dict(checkpoint["model"], strict=True)
        models.append((str(checkpoint["step"]), model.eval()))

    iterations = config["eval"]["flow_iterations"]
    seed = config["train"]["seed"]
    generator = torch.Generator(device=args.device).manual_seed(seed)
    protocol = {
        "cases": [asdict(case) for case in cases], "already_successful_starts": excluded,
        "selection": "earliest labelled final-placement goal within 32 steps, after confirmed demonstration lift",
        "conditions": ["demonstrated_goal", "predicted_goal"], "seed": seed, "flow_iterations": iterations,
        "execution": "one full generated block with the demonstrated duration",
        "task_scores": ["environment success reached during the block", "environment success at the last frame"],
        "checkpoint_sha256": {path.name: file_digest(path) for path in paths},
        "labels_sha256": file_digest(label_path),
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    monitor = RunLogger(
        f"route-one/{args.out.name}", total=len(cases) * (1 + len(models) * 2),
        unit="段", group="路线一评估", meta={"output": str(args.out), "scope": "placement goal-source comparison"},
    )
    results = []
    env, inits, current_task = None, None, None
    try:
        with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = None

            def persist(case, checkpoint, condition, recorder, records, goal_error="", **extra):
                """保存当前已完成的放盘对照明细、计划和汇总。"""
                nonlocal writer
                filename = f"task{case.task}-ep{case.episode}-{checkpoint}-{condition}.npz"
                recorder.save(args.out / filename, **extra)
                row = {
                    "task": case.task, "episode": case.episode, "init": case.init,
                    "layout_in_training": int(case.layout_in_training),
                    "checkpoint": checkpoint, "condition": condition,
                    "start_frame": case.start, "target_frame": case.target,
                    "demonstrated_steps": case.true_steps, "goal_feature_mse": goal_error,
                    **measured_placement(recorder, records, case), "trace": filename,
                }
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                results.append(row)
                monitor.log(len(results), {
                    "placement_success": row["task_success"],
                    "final_placement_success": row["final_task_success"],
                }, note=f"ep {case.episode} {checkpoint}/{condition}")
                print(
                    f"ep {case.episode} {checkpoint}/{condition}: "
                    f"{row['executed_steps']} steps, success={row['task_success']}, "
                    f"last_frame_success={row['final_task_success']}, "
                    f"bowl_endpoint_error={row['final_bowl_endpoint_error_cm']:.2f} cm",
                    flush=True,
                )

            for case in cases:
                if case.task != current_task:
                    if env is not None:
                        env.close()
                    env, inits = cl.make_env(case.task)
                    current_task = case.task
                with np.load(REPLAY_ROOT / case.replay, allow_pickle=False) as replay:
                    records = {name: replay[name] for name in ("actions", "states", "objects", "success")}
                demonstrated = records["actions"][case.start:case.target]
                reference = execute_block(env, inits, case, records, demonstrated)
                for actual, name in zip(reference.arrays(), ("states", "objects", "success")):
                    expected = records[name][case.start:case.target + 1]
                    if not np.array_equal(actual, expected):
                        raise ValueError(f"Demonstration {case.episode} changed during replay for {name}.")
                if not cl.success(env):
                    raise ValueError(f"The demonstrated placement control failed for episode {case.episode}.")
                persist(case, "demonstration", "reference", reference, records)

                noise = (
                    torch.randn(1, case.true_steps, N_CELLS, F_DIM, device=args.device, generator=generator),
                    torch.randn(1, case.true_steps, A_DIM, device=args.device, generator=generator),
                )
                saved_noise = {
                    "initial_visual_noise": noise[0][0].cpu().numpy(),
                    "initial_action_noise": noise[1][0].cpu().numpy(),
                }
                for checkpoint_step, model in models:
                    plans = generate_plans(model, val, case, norm, noise, iterations)
                    for condition, actions, extra, error in plans:
                        recorder = execute_block(env, inits, case, records, actions)
                        persist(case, checkpoint_step, condition, recorder, records, error, **extra, **saved_noise)
        summary = summarize(results)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        monitor.finish("done", summary=summary)
        print(json.dumps(summary, indent=2), flush=True)
    except BaseException as error:
        monitor.finish("failed", summary={"completed_blocks": len(results), "error": str(error)})
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
