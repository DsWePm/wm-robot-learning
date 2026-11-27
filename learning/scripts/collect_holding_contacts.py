"""按原动作完整重放既有43条训练与10条验证示教，逐帧补采手指接触；不标持物类别、不生成策略动作或训练模型。"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

LEARNING = Path(__file__).resolve().parents[1]
LAB = LEARNING.parent / "wm-robot-lab"
sys.path.insert(0, str(LEARNING / "src"))

import closed_loop as cl
from holding_contact import FingerContactGroups, finger_contact_flags
from run_monitor import RunLogger

MANIFEST = LEARNING / "data/manifests/route-three-replays.csv"
ORIGINS = LEARNING / "reports/d4-branches/manifest.csv"
REPLAY_ROOT = LAB / "outputs/d4-branches"
TARGETS = {34: "akita_black_bowl_1", 38: "akita_black_bowl_1"}


def file_digest(path):
    """流式计算源录制摘要，不把相机数组全部解压或改写。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path):
    """读取既有清单，保留训练与验证分区。"""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    """原子保存协议、进度或证据说明，避免半份文件被监视网站读取。"""
    draft = path.with_suffix(path.suffix + ".tmp")
    draft.write_text(json.dumps(value, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")
    draft.replace(path)


def replay_origins():
    """从历史采集记录恢复原初始状态和布局种子，拒绝同一示教起点不一致。"""
    result = {}
    for row in read_rows(ORIGINS):
        key = int(row["task"]), int(row["episode"])
        origin = int(row["init"]), int(row["layout_seed"])
        if result.setdefault(key, origin) != origin:
            raise ValueError(f"历史初始状态记录不一致：{key}")
    return result


def build_contact_groups(core, target_name):
    """取得实际模型的左右指垫、全手指与目标碗几何组；不猜测接触对象。"""
    gripper = core.robots[0].gripper
    if isinstance(gripper, dict):
        if len(gripper) != 1:
            raise ValueError("本轮仅复现既有单夹爪环境，不能自动选择多夹爪。")
        gripper = next(iter(gripper.values()))
    target = core.objects_dict[target_name]
    names = {
        "target": list(target.contact_geoms),
        "left_pad": list(gripper.important_geoms["left_fingerpad"]),
        "right_pad": list(gripper.important_geoms["right_fingerpad"]),
    }
    names["left_finger"] = sorted(set(gripper.important_geoms.get("left_finger", [])) | set(names["left_pad"]))
    names["right_finger"] = sorted(set(gripper.important_geoms.get("right_finger", [])) | set(names["right_pad"]))
    ids = {name: frozenset(int(core.sim.model.geom_name2id(geom)) for geom in geoms)
           for name, geoms in names.items()}
    groups = FingerContactGroups(**ids)
    return gripper, names, groups


def frame_contacts(core, gripper, names, groups):
    """采一帧所有目标接触及左右布尔证据，交叉核对仿真库默认双侧指垫查询。"""
    pairs, distances, positions = [], [], []
    for index in range(core.sim.data.ncon):
        contact = core.sim.data.contact[index]
        first, second = int(contact.geom1), int(contact.geom2)
        if first in groups.target or second in groups.target:
            pairs.append((first, second))
            distances.append(float(contact.dist))
            positions.append(np.asarray(contact.pos).copy())
    flags = finger_contact_flags(pairs, groups)
    official = bool(core._check_grasp(gripper, names["target"]))
    if flags["both_pads_contact"] != official:
        raise AssertionError("直接几何接触与仿真库双侧指垫查询不一致。")
    return flags, official, pairs, distances, positions


def compare_frame(core, observation, reference, frame, object_keys):
    """逐位核对八维机械臂、全部物体位置及环境标记；任一错位都隔离，不贴接触证据。"""
    state = cl.state_from_obs(observation)
    objects = np.stack([observation[key] for key in object_keys])
    success = bool(core._check_success())
    matched = (np.array_equal(state, reference["states"][frame])
               and np.array_equal(objects, reference["objects"][frame])
               and success == bool(reference["success"][frame]))
    if not matched:
        detail = {
            "frame": frame, "robot_exact": bool(np.array_equal(state, reference["states"][frame])),
            "objects_exact": bool(np.array_equal(objects, reference["objects"][frame])),
            "success_exact": success == bool(reference["success"][frame]),
            "max_robot_abs_error": float(np.max(np.abs(state - reference["states"][frame]))),
            "max_object_abs_error_m": float(np.max(np.abs(objects - reference["objects"][frame]))),
        }
        raise ValueError("原始轨迹逐帧对齐失败：" + json.dumps(detail, ensure_ascii=False))
    return state, objects, success


def collect_replay(env, initial, layout_seed, record, directory, monitor):
    """执行原示教全部动作并保存逐观测证据；成功后也继续到原示教末帧。"""
    task, episode = int(record["task"]), int(record["episode"])
    source = REPLAY_ROOT / str(task) / f"ep{episode:04d}/replay.npz"
    with np.load(source, allow_pickle=False) as archive:
        reference = {name: archive[name] for name in ("states", "objects", "success", "actions", "obj_keys")}
    frames = len(reference["states"])
    if frames != int(record["length"]) or reference["actions"].shape != (frames - 1, 7):
        raise ValueError("原录制动作数与已批准清单不一致。")
    keys = reference["obj_keys"].tolist()
    if TARGETS[task] + "_pos" not in keys:
        raise ValueError("原录制没有本任务的目标碗。")
    observation = cl.reset_to(env, initial, layout_seed)
    gripper, names, groups = build_contact_groups(env.env, TARGETS[task])
    geom_names = [str(env.env.sim.model.geom_id2name(i)) for i in range(env.env.sim.model.ngeom)]
    states, objects, successes, all_flags, official_flags = [], [], [], [], []
    pairs, distances, positions, offsets = [], [], [], [0]
    for frame in range(frames):
        if frame:
            action = reference["actions"][frame - 1]
            observation, _, _, _ = env.step(np.asarray(action, dtype=np.float64))
            env.env.done = False
        state, obj, success = compare_frame(env.env, observation, reference, frame, keys)
        flags, official, current_pairs, current_distances, current_positions = frame_contacts(
            env.env, gripper, names, groups)
        states.append(state)
        objects.append(obj)
        successes.append(success)
        all_flags.append(flags)
        official_flags.append(official)
        pairs.extend(current_pairs)
        distances.extend(current_distances)
        positions.extend(current_positions)
        offsets.append(len(pairs))
        if frame % 8 == 0 or frame == frames - 1:
            # 仅降低监视文件写入频率；接触本身仍逐帧全部记录。
            monitor.update_meta(task=task, episode=episode, split=record["split"],
                                observation_frame=frame, observation_count=frames,
                                alignment="exact_so_far")
    arrays = {
        "observation_frame": np.arange(frames, dtype=np.int64),
        "previous_action_index": np.arange(frames, dtype=np.int64) - 1,
        "states": np.asarray(states), "objects": np.asarray(objects), "success": np.asarray(successes),
        "actions": reference["actions"], "obj_keys": reference["obj_keys"],
        "contact_offsets": np.asarray(offsets, dtype=np.int64),
        "target_contact_geom_pairs": np.asarray(pairs, dtype=np.int64).reshape(-1, 2),
        "target_contact_distance_m": np.asarray(distances, dtype=np.float64),
        "target_contact_position_m": np.asarray(positions, dtype=np.float64).reshape(-1, 3),
        "geom_names": np.asarray(geom_names),
        "suite_both_pad_contact": np.asarray(official_flags, dtype=bool),
    }
    for name in all_flags[0]:
        arrays[name] = np.asarray([flags[name] for flags in all_flags], dtype=bool)
    target_index = keys.index(TARGETS[task] + "_pos")
    arrays["target_minus_hand_m"] = arrays["objects"][:, target_index] - arrays["states"][:, :3]
    arrays["actual_gripper_width_m"] = np.abs(arrays["states"][:, 6] - arrays["states"][:, 7])
    stem = f"task{task}-ep{episode}"
    filename = stem + ".npz"
    draft = directory / (stem + ".partial.npz")
    np.savez_compressed(draft, **arrays)
    draft.replace(directory / filename)
    metadata = {
        "split": record["split"], "task": task, "episode": episode, "layout_seed": layout_seed,
        "source": str(source), "source_sha256": file_digest(source),
        "geometry_groups": names, "geometry_ids": {key: sorted(value) for key, value in vars(groups).items()},
        "target_name": TARGETS[task], "frames": frames, "actions": frames - 1,
        "alignment": "robot_objects_success_exact_every_observation",
        "recording": "raw_contact_evidence_not_holding_labels",
        "time_alignment": "观测t记录当前接触；actions[t]随后执行到观测t+1；第0帧没有前动作。",
        "contact_semantics": "MuJoCo接触几何事实；双指接触不自动等于稳定持物；距离未作阈值筛选。",
        "original_images_reused": True, "new_image_frames_substituted": False,
    }
    write_json(directory / (stem + ".json"), metadata)
    return {
        "split": record["split"], "task": task, "episode": episode, "frames": frames,
        "actions": frames - 1, "alignment_exact": True, "file": filename,
        "source_sha256": metadata["source_sha256"], "evidence_sha256": file_digest(directory / filename),
        "left_pad_frames": int(arrays["left_pad_contact"].sum()),
        "right_pad_frames": int(arrays["right_pad_contact"].sum()),
        "both_pad_frames": int(arrays["both_pads_contact"].sum()),
        "both_fingers_frames": int((arrays["left_finger_contact"] & arrays["right_finger_contact"]).sum()),
        "target_contact_points": len(pairs), "error": "",
    }


def main():
    """只处理已批准53条原示教，记录原始接触、逐帧对齐和分区汇总，不实例化神经网络。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    records = read_rows(MANIFEST)
    counts = {split: sum(r["split"] == split for r in records) for split in ("train", "val")}
    if counts != {"train": 43, "val": 10} or len(records) != 53:
        raise ValueError("本轮授权范围必须为原43条训练、10条验证示教。")
    if any(r["name"] != "replay" or r["kind"] != "replay" for r in records):
        raise ValueError("不得混入D4扰动动作或其他轨迹。")
    origins = replay_origins()
    versions = {}
    for package in ("robosuite", "mujoco", "numpy"):
        versions[package] = importlib.metadata.version(package)
    protocol = {
        "authorization": "2026-11-26用户明确批准重放原53条示教补采接触；主模型和判断器均不训练。",
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "manifest": str(MANIFEST), "manifest_sha256": file_digest(MANIFEST),
        "origins": str(ORIGINS), "origins_sha256": file_digest(ORIGINS),
        "counts": counts, "target_by_task": TARGETS, "versions": versions,
        "alignment": "every observation robot, objects, success must be exactly equal; no relaxed tolerance",
        "scope": "same original actions, same initial state and layout, full recorded tail, no new rollout policy",
        "labels_generated": False, "training_started": False,
        "source_sha256": {str(path.relative_to(LEARNING.parent)): file_digest(path) for path in
                          (Path(__file__), LEARNING / "src/holding_contact.py", LEARNING / "src/closed_loop.py")},
    }
    write_json(args.out / "protocol.json", protocol)
    monitor = RunLogger("holding-contact/" + args.out.name, len(records), unit="条示教", group="持物判断器数据",
                        meta={"output": str(args.out), "scope": "original_replay_contact_evidence",
                              "training_replays": 43, "validation_replays": 10})
    results, errors = [], []
    env, inits, current_task = None, None, None
    started = time.perf_counter()
    try:
        for number, record in enumerate(records, 1):
            task, episode = int(record["task"]), int(record["episode"])
            print(f"Replaying {number}/53: {record['split']} task={task} episode={episode}", flush=True)
            if task != current_task:
                if env is not None:
                    env.close()
                env, inits = cl.make_env(task)
                current_task = task
            init, layout_seed = origins[task, episode]
            if layout_seed != cl.layout_seed(task, init):
                raise ValueError("历史布局种子与既定原始回放协议不符，不能自动换种子。")
            try:
                row = collect_replay(env, inits[init], layout_seed, record, args.out, monitor)
                row["initial_state"] = init
                results.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
            except (ValueError, AssertionError) as error:
                item = {"split": record["split"], "task": task, "episode": episode, "error": str(error)}
                errors.append(item)
                write_json(args.out / f"quarantine-task{task}-ep{episode}.json", item)
                print("QUARANTINED " + json.dumps(item, ensure_ascii=False), flush=True)
            summary = {
                "processed": number, "expected": 53, "aligned_replays": len(results),
                "quarantined_replays": len(errors), "aligned_frames": sum(r["frames"] for r in results),
                "aligned_actions": sum(r["actions"] for r in results),
                "split_replays": {split: sum(r["split"] == split for r in results) for split in counts},
                "labels_generated": False, "training_started": False,
            }
            write_json(args.out / "progress.json", summary)
            monitor.log(number, {"aligned_replays": len(results), "quarantined_replays": len(errors),
                                 "aligned_frames": summary["aligned_frames"]})
        if results:
            with (args.out / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(results[0]))
                writer.writeheader()
                writer.writerows(results)
        summary.update(seconds=time.perf_counter() - started, errors=errors,
                       completed_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                       total_both_pad_observations=sum(r["both_pad_frames"] for r in results))
        write_json(args.out / "summary.json", summary)
        monitor.finish("done" if not errors else "failed", summary=summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        if errors:
            raise SystemExit("部分原示教对齐失败，已隔离，未作为可用接触证据。")
    except BaseException as error:
        if monitor.meta["status"] == "running":
            monitor.finish("failed", summary={"processed": len(results) + len(errors), "error": str(error)})
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
