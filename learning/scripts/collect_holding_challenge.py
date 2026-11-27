"""仅重放既有9000次10个执行回合补接触；不重跑策略、不读取13000权重、不训练或更改动作。"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))

import closed_loop as cl
from holding_data import file_digest, write_json
from run_monitor import RunLogger
from collect_holding_contacts import build_contact_groups, compare_frame, frame_contacts


def replay_saved_trace(env, initial, source, metadata, output, monitor):
    """按保存的每条实际动作重放，精确核对状态与位置，保留原回合全部长度和原图像。"""
    with np.load(source, allow_pickle=False) as z:
        reference = {key: z[key] for key in ("states", "objects", "success", "actions", "obj_keys", "checkpoint")}
    if int(reference["checkpoint"]) != 9000:
        raise ValueError("开发挑战集只能使用既有9000次回合。")
    task, init = metadata["task"], metadata["init"]
    frames = len(reference["states"])
    if reference["actions"].shape != (frames - 1, 7):
        raise ValueError("原执行轨迹动作与帧不对齐。")
    observation = cl.reset_to(env, initial, metadata["layout_seed"])
    target = "akita_black_bowl_1"
    gripper, names, groups = build_contact_groups(env.env, target)
    geometry = np.asarray([str(env.env.sim.model.geom_id2name(i)) for i in range(env.env.sim.model.ngeom)])
    flags, official, pairs, distances, positions, offsets = [], [], [], [], [], [0]
    for frame in range(frames):
        if frame:
            observation, _, _, _ = env.step(reference["actions"][frame - 1].astype(np.float64))
            env.env.done = False
        compare_frame(env.env, observation, reference, frame, reference["obj_keys"].tolist())
        f, o, p, d, xyz = frame_contacts(env.env, gripper, names, groups)
        flags.append(f); official.append(o); pairs.extend(p); distances.extend(d); positions.extend(xyz)
        offsets.append(len(pairs))
        if frame % 8 == 0 or frame == frames - 1:
            monitor.update_meta(task=task, initial_state=init, observation_frame=frame,
                                observation_count=frames, alignment="exact_so_far")
    arrays = {key: reference[key] for key in ("states", "objects", "success", "actions", "obj_keys")}
    arrays.update(
        observation_frame=np.arange(frames), previous_action_index=np.arange(frames) - 1,
        contact_offsets=np.asarray(offsets, dtype=np.int64),
        target_contact_geom_pairs=np.asarray(pairs, dtype=np.int64).reshape(-1, 2),
        target_contact_distance_m=np.asarray(distances, dtype=np.float64),
        target_contact_position_m=np.asarray(positions, dtype=np.float64).reshape(-1, 3),
        geom_names=geometry, suite_both_pad_contact=np.asarray(official, dtype=bool),
    )
    for key in flags[0]:
        arrays[key] = np.asarray([f[key] for f in flags], dtype=bool)
    target_index = reference["obj_keys"].tolist().index(target + "_pos")
    arrays["target_minus_hand_m"] = arrays["objects"][:, target_index] - arrays["states"][:, :3]
    arrays["actual_gripper_width_m"] = np.abs(arrays["states"][:, 6] - arrays["states"][:, 7])
    path = output / source.name
    np.savez_compressed(path, **arrays)
    record = {
        "split": "development_challenge", "task": task, "initial_state": init,
        "layout_seed": metadata["layout_seed"], "source": str(source),
        "source_sha256": file_digest(source), "source_metadata_sha256": file_digest(source.with_suffix(".json")),
        "geometry_groups": names, "geometry_ids": {k: sorted(v) for k, v in vars(groups).items()},
        "target_name": target, "frames": frames, "actions": frames - 1,
        "alignment": "robot_objects_success_exact_every_observation",
        "use": "no_training_no_model_selection_no_calibration",
        "stop_reason": metadata["stop_reason"], "original_images_reused": True,
        "file": path.name, "evidence_sha256": file_digest(path),
    }
    write_json(path.with_suffix(".json"), record)
    return record


def main():
    """严格处理已保存的两个任务各五回合，记录原始接触，不用本回合挑判断器权重。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    spec = config["challenge"]
    cases = [(int(task), int(init)) for task, starts in spec["starts"].items() for init in starts]
    if len(set(cases)) != 10 or len(cases) != 10 or spec["checkpoint_update"] != 9000:
        raise ValueError("本轮只补采已批准的10个9000次回合。")
    output, source_dir = Path(spec["evidence"]), Path(spec["source"])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", {
        "authorization": "2026-11-26用户批准独立判断器完整首训方案，包括建议的既有10回合开发挑战。",
        "config": config, "config_sha256": file_digest(args.config),
        "cases": cases, "policy_inference": False, "contact_labels_enter_model": False,
        "alignment": "exact robot/objects/success every observation; no extra actions",
        "source_sha256": {str(p): file_digest(p) for p in (
            Path(__file__), LEARNING / "scripts/collect_holding_contacts.py", LEARNING / "src/closed_loop.py")},
    })
    monitor = RunLogger("holding-contact/" + output.name, 10, unit="回合", group="持物判断器数据",
                        meta={"output": str(output), "scope": "saved_9000_development_challenge"})
    rows, env, current_task, started = [], None, None, time.perf_counter()
    try:
        for number, (task, init) in enumerate(cases, 1):
            if task != current_task:
                if env is not None:
                    env.close()
                env, initials = cl.make_env(task)
                current_task = task
            source = source_dir / f"task{task}-init{init}-9000.npz"
            metadata = json.loads(source.with_suffix(".json").read_text())
            if metadata["task"] != task or metadata["init"] != init or metadata["layout_seed"] != cl.layout_seed(task, init):
                raise ValueError("原回合起点或布局记录与批准清单不一致。")
            print(f"Contact replay {number}/10 task={task} init={init}", flush=True)
            rows.append(replay_saved_trace(env, initials[init], source, metadata, output, monitor))
            write_json(output / "progress.json", {"processed": len(rows), "expected": 10, "rows": rows})
            monitor.log(number, {"aligned_episodes": len(rows), "aligned_frames": sum(r["frames"] for r in rows)})
        summary = {"episodes": len(rows), "frames": sum(r["frames"] for r in rows),
                   "actions": sum(r["actions"] for r in rows), "seconds": time.perf_counter() - started,
                   "all_exact": True, "rows": rows}
        write_json(output / "manifest.json", summary)
        monitor.finish("done", summary={"episodes": len(rows), "all_exact": True})
        print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2), flush=True)
    except BaseException as error:
        write_json(output / "error.json", {"processed": len(rows), "error": str(error)})
        monitor.finish("failed", summary={"processed": len(rows), "error": str(error)})
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
