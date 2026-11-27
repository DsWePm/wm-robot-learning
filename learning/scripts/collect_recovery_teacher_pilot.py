"""为任务34、38各验证一条自动补抓老师样片，完整保存双相机、接触取证和监督掩码。

只重放既有训练区的自然失败前段，再移植完整成功示教；不训练模型、不扩大采集量。
物体真值仅供离线老师和验收，模型候选数据与物理审计分别存放。
"""
import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
from scipy.spatial.transform import Rotation

LEARNING = Path(__file__).resolve().parents[1]
ROOT = LEARNING.parent
LAB = ROOT / "wm-robot-lab"
sys.path.insert(0, str(LEARNING / "src"))

import closed_loop as cl
from collect_holding_contacts import (build_contact_groups, compare_frame, file_digest,
                                     frame_contacts, read_rows, write_json)
from route_one_holding_runner import make_holding_env
from eval_route_one_closed_loop import check_continuous_bowl_following
from holding_labels import causal_holding_labels
from recovery_teacher import (OscScaling, demonstration_speed, interpolate_poses, learner_arrays,
                              pose_action, reference_goals, supervision_mask, transplanted_goals)
from route_one_subgoals import ReleaseCriteria, select_release_subgoals
from run_monitor import RunLogger

D4 = LAB / "outputs/d4-branches"
ORIGINS = LEARNING / "reports/d4-branches/manifest.csv"
MANIFEST = LEARNING / "data/manifests/route-three-replays.csv"
TARGET = "akita_black_bowl_1"
PLATE = "plate_1"
# 使用原闭环300步总上限、8步检查周期及现有3帧确认；不是新增训练配方。
MAX_STEPS = 300
CHECK_STEPS = 8
CRITERIA = ReleaseCriteria(3, .06, .003, .02, True)
REFERENCE_START = 5  # 原示教第5帧物体已经落稳；不对失败前段插入额外落稳动作。
BASELINE = LAB / "outputs/route-one/release-withdraw-seed7-20261125/best.pt"
JUDGE = LAB / "outputs/holding-judge/wrist-seed7-20261126/best.pt"
EXPECTED_WEIGHTS = {
    BASELINE: "5a04a3fabeaf8c9fcae92411cb56de23c2702e92f2459960ed63c4a097b1ffe8",
    JUDGE: "6cd57c0d7f9e00146a6e4ea1f12784f2266283ab1fd20fe35aed71d88d773368",
}
CHALLENGE = {34: {10, 11, 13, 14, 17}, 38: {11, 13, 16, 17, 19}}


@dataclass(frozen=True)
class PilotCase:
    """一个批准样片的既有失败分支、接管帧和成功动作模板。"""
    task: int
    failure_file: str
    branch_frame: int
    template_episode: int


CASES = (PilotCase(34, "34/ep1344/b1_0.npz", 46, 1282),
         PilotCase(38, "38/ep1657/b1_0.npz", 35, 1345))


class EpisodeBudgetExceeded(RuntimeError):
    """已有300步总预算用尽，保留失败样片而不是悄悄延长或重新采样。"""


class EvidenceRecorder:
    """逐真实控制步录双相机和完整物理证据；标签数据与审计数据分别导出。"""

    def __init__(self, env, observation, object_keys):
        """建立真实几何组并录第0观测；不输出或执行动作。"""
        self.env, self.observation, self.keys = env, observation, object_keys
        self.gripper, self.names, self.groups = build_contact_groups(env.env, TARGET)
        self.geom_names = [str(env.env.sim.model.geom_id2name(i)) for i in range(env.env.sim.model.ngeom)]
        self.gripper_ids = {i for i, name in enumerate(self.geom_names) if name.startswith("gripper0_")}
        self.images, self.wrist_images, self.states, self.objects, self.success = [], [], [], [], []
        self.actions, self.actors, self.phases, self.source_indices = [], [], [], []
        self.flags, self.official, self.pairs, self.distances, self.positions, self.offsets = [], [], [], [], [], [0]
        self.append_observation()

    def append_observation(self):
        """记录执行后观测及同帧原始接触；第0帧没有前动作。"""
        obs, core = self.observation, self.env.env
        self.images.append(cl.obs_image(obs))
        self.wrist_images.append(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]))
        self.states.append(cl.state_from_obs(obs))
        self.objects.append(np.stack([obs[key] for key in self.keys]))
        self.success.append(bool(core._check_success()))
        flags, official, pairs, distances, positions = frame_contacts(core, self.gripper, self.names, self.groups)
        self.flags.append(flags)
        self.official.append(official)
        self.pairs.extend(pairs)
        self.distances.extend(distances)
        self.positions.extend(positions)
        self.offsets.append(len(self.pairs))

    def act(self, action, *, actor, phase, source_index=-1):
        """执行一条有限七维动作并记录其来源；每条动作恰好对应一个后观测。"""
        if len(self.actions) >= MAX_STEPS:
            raise EpisodeBudgetExceeded("原300控制步总上限已到，未改变上限。")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (7,) or not np.isfinite(action).all() or np.any(abs(action) > 1):
            raise ValueError("自动老师只能执行原范围内的有限七维动作。")
        self.observation, _, _, _ = self.env.step(action)
        self.env.env.done = False
        self.actions.append(action.copy())
        self.actors.append(actor)
        self.phases.append(phase)
        self.source_indices.append(source_index)
        self.append_observation()

    def audit_arrays(self):
        """组装离线物理真值；此字典不作为模型观测输入。"""
        result = dict(states=np.asarray(self.states), objects=np.asarray(self.objects),
                      success=np.asarray(self.success, bool), actions=np.asarray(self.actions),
                      obj_keys=np.asarray(self.keys), geom_names=np.asarray(self.geom_names),
                      contact_offsets=np.asarray(self.offsets, np.int64),
                      target_contact_geom_pairs=np.asarray(self.pairs, np.int64).reshape(-1, 2),
                      target_contact_distance_m=np.asarray(self.distances),
                      target_contact_position_m=np.asarray(self.positions).reshape(-1, 3),
                      suite_both_pad_contact=np.asarray(self.official, bool),
                      action_actor=np.asarray(self.actors), action_phase=np.asarray(self.phases),
                      action_source_index=np.asarray(self.source_indices, np.int64))
        for name in self.flags[0]:
            result[name] = np.asarray([flag[name] for flag in self.flags], bool)
        index = self.keys.index(TARGET + "_pos")
        result["target_minus_hand_m"] = result["objects"][:, index] - result["states"][:, :3]
        result["actual_gripper_width_m"] = abs(result["states"][:, 6] - result["states"][:, 7])
        return result

    def geometry_metadata(self):
        """保存接触编号分组，确保能按掌部、左右手指和碗重算标签。"""
        return dict(geometry_groups=self.names,
                    geometry_ids={key: sorted(value) for key, value in vars(self.groups).items()})

    def holding_labels(self):
        """复用用户已批准的三帧接触和手局部相对稳定规则。"""
        return causal_holding_labels(self.audit_arrays(), self.geometry_metadata())

    def release_selection(self):
        """复用真实开爪、放盘、稳定碗与撤离规则，核对整段已录制后续。"""
        states, objects = np.asarray(self.states), np.asarray(self.objects)
        bowl = objects[:, self.keys.index(TARGET + "_pos")]
        plate = objects[:, self.keys.index(PLATE + "_pos")]
        return select_release_subgoals(states[:, :3], bowl, plate, self.success,
                                       abs(states[:, 6] - states[:, 7]),
                                       np.asarray(self.actions)[:, 6], CRITERIA)


def origin_row(case, origins):
    """确认失败来自训练区自然控制，且初始状态没有落入旧验证／测试／挑战。"""
    row = next(x for x in origins if x["file"] == case.failure_file)
    task, init = int(row["task"]), int(row["init"])
    protected = {int(x["init"]) for x in origins
                 if int(x["task"]) == task and x["split"] in ("val", "test")}
    if task != case.task or row["split"] != "train" or row["kind"] != "control":
        raise ValueError("样片只能从原训练区无主动扰动的控制分支接管。")
    if init in protected | CHALLENGE[task]:
        raise ValueError("补抓起点与受保护的验证、测试或挑战起点重叠。")
    allowed = {(int(x["task"]), int(x["episode"])) for x in read_rows(MANIFEST) if x["split"] == "train"}
    if (case.task, case.template_episode) not in allowed:
        raise ValueError("成功动作模板不在原43条训练示教中。")
    return row


def restore_context(case, row, env, initials, recorder_factory=EvidenceRecorder):
    """准确重放原示教前缀及旧失败段；可注入增加审计字段的录制器，默认行为保持不变。"""
    prefix = D4 / str(case.task) / f"ep{int(row['episode']):04d}/replay.npz"
    with np.load(prefix, allow_pickle=False) as data:
        original = {name: data[name] for name in ("states", "objects", "actions", "success", "obj_keys")}
    with np.load(D4 / case.failure_file, allow_pickle=False) as data:
        branch = {name: data[name] for name in ("states", "objects", "actions", "success", "obj_keys")}
    keys = original["obj_keys"].tolist()
    if keys != branch["obj_keys"].tolist():
        raise ValueError("原前缀和失败分支的物体顺序不同。")
    obs = cl.reset_to(env, initials[int(row["init"])], int(row["layout_seed"]))
    recorder = recorder_factory(env, obs, keys)
    compare_frame(env.env, obs, original, 0, keys)
    prefix_actions = int(row["t"])
    for t, action in enumerate(original["actions"][:prefix_actions]):
        recorder.act(action, actor="historical_context", phase="原示教历史", source_index=t)
        compare_frame(env.env, recorder.observation, original, t + 1, keys)
    compare_frame(env.env, recorder.observation, branch, 0, keys)
    for t, action in enumerate(branch["actions"][:case.branch_frame]):
        recorder.act(action, actor="historical_context", phase="旧BC失败历史", source_index=t)
        compare_frame(env.env, recorder.observation, branch, t + 1, keys)
    failure = check_continuous_bowl_following(
        recorder.states, recorder.actions,
        np.asarray(recorder.objects)[:, keys.index(TARGET + "_pos"), 2],
        len(recorder.actions), CHECK_STEPS, CRITERIA.confirmation_steps, .015)
    label = int(recorder.holding_labels()["labels"][-1])
    if not failure["bowl_lagging"] or label != 0 or any(recorder.success):
        raise ValueError("接管必须同时确认抬手碗没跟、连续三帧全夹爪无接触、任务尚未完成。")
    return recorder, dict(failure, holding_label_at_handoff=label, alignment="exact_every_physical_frame")


def template_data(case, scaling):
    """读取完整成功动作与既有持物标签，不从失败／扰动动作学习老师动作。"""
    source = D4 / str(case.task) / f"ep{case.template_episode:04d}/replay.npz"
    with np.load(source, allow_pickle=False) as data:
        reference = {name: data[name] for name in ("states", "objects", "success", "actions", "obj_keys")}
    label_path = LAB / f"outputs/holding-judge/20261126-labels/task{case.task}-ep{case.template_episode}.npz"
    with np.load(label_path) as data:
        held = np.flatnonzero(data["labels"] == 1)
    keys = reference["obj_keys"].tolist()
    widths = abs(reference["states"][:, 6] - reference["states"][:, 7])
    selection = select_release_subgoals(
        reference["states"][:, :3], reference["objects"][:, keys.index(TARGET + "_pos")],
        reference["objects"][:, keys.index(PLATE + "_pos")], reference["success"], widths,
        reference["actions"][:, 6], CRITERIA)
    complete = [event for event in selection.events if event["withdraw_frame"] is not None]
    if not complete or not len(held):
        raise ValueError("参考示教必须有真实持物、松爪与后续稳定撤离。")
    final_open = complete[-1]["open_action_index"]
    positions, rotations = reference_goals(reference["states"], reference["actions"], scaling)
    return reference, positions, rotations, int(held[0]), final_open, dict(
        file=str(source), sha256=file_digest(source), label_file=str(label_path),
        label_sha256=file_digest(label_path), first_held_frame=int(held[0]),
        final_open_action=final_open, release_events=list(selection.events))


def follow_pose(recorder, position, rotation, grip, scaling, phase, source_index=-1):
    """依据当前真实末端位姿计算一条老师动作；物体真值不打包进模型输入。"""
    action = pose_action(recorder.states[-1], position, rotation, grip, scaling)
    recorder.act(action, actor="teacher", phase=phase, source_index=source_index)


def connect_pose(recorder, position, rotation, speed, scaling, phase):
    """以成功示教速度插值连接目标，每一步用实际末端位置反馈追踪。"""
    start = recorder.states[-1]
    positions, rotations = interpolate_poses(start[:3], Rotation.from_rotvec(start[3:6]).as_matrix(),
                                             position, rotation, *speed)
    for pos, rot in zip(positions, rotations):
        follow_pose(recorder, pos, rot, -1, scaling, phase)


def run_teacher(recorder, case, metadata_out):
    """从明确空手现场接管，移植完整成功轨迹，保留松爪后尾段并按原三帧继续观察。"""
    handoff = len(recorder.actions)
    scaling = OscScaling.from_controller(recorder.env.env.robots[0].controller)
    reference, positions, rotations, first_held, final_open, metadata = template_data(case, scaling)
    keys = reference["obj_keys"].tolist()
    bowl_index, plate_index = keys.index(TARGET + "_pos"), keys.index(PLATE + "_pos")
    bowl_offset = recorder.objects[-1][bowl_index] - reference["objects"][REFERENCE_START, bowl_index]
    plate_offset = recorder.objects[-1][plate_index] - reference["objects"][REFERENCE_START, plate_index]
    transplanted = transplanted_goals(positions, bowl_offset, plate_offset, first_held, final_open)
    speed = demonstration_speed(reference["states"], scaling)
    metadata.update(scaling=scaling.as_dict(), reference_start=REFERENCE_START,
                    translation_per_step_m=speed[0], rotation_per_step_rad=speed[1],
                    bowl_offset_m=bowl_offset.tolist(), plate_offset_m=plate_offset.tolist())
    metadata_out.update(metadata)
    metadata = metadata_out
    # 先开空手，不在未张开时向碗推进；卡住则由原总步数上限终止并隔离样片。
    position = recorder.states[-1][:3].copy()
    rotation = Rotation.from_rotvec(recorder.states[-1][3:6]).as_matrix()
    while abs(recorder.states[-1][6] - recorder.states[-1][7]) < CRITERIA.open_width_m:
        follow_pose(recorder, position, rotation, -1, scaling, "打开空夹爪")
    # 先上抬、再横移、最后下降；高度取已成功示教的最高实际末端位置。
    high = max(float(np.max(reference["states"][:, 2]) + bowl_offset[2]), float(recorder.states[-1][2]))
    raised = recorder.states[-1][:3].copy()
    raised[2] = high
    connect_pose(recorder, raised, rotation, speed, scaling, "抬手避让")
    across = transplanted[REFERENCE_START].copy()
    across[2] = high
    connect_pose(recorder, across, rotations[REFERENCE_START], speed, scaling, "移到参考接近起点")
    connect_pose(recorder, transplanted[REFERENCE_START], rotations[REFERENCE_START], speed, scaling, "连接成功示教")
    metadata["reference_first_action_step"] = len(recorder.actions)
    for t in range(REFERENCE_START, len(reference["actions"])):
        phase = "重新接近并合爪" if t < first_held else "搬运并放盘" if t < final_open else "实际松爪并撤离"
        follow_pose(recorder, transplanted[t], rotations[t], int(reference["actions"][t, 6]),
                    scaling, phase, t)
    # 参考动作播完不等于末端已到目标；继续追同一绝对目标直到实际通过原验收。
    # 没通过时仍受原300步总预算约束；既不放宽2厘米，也不添加新的撤离动作。
    metadata["post_reference_goal_hold_steps"] = 0
    while True:
        follow_pose(recorder, transplanted[-1], rotations[-1], -1, scaling, "追踪最终撤离目标并核验")
        metadata["post_reference_goal_hold_steps"] += 1
        events = [event for event in recorder.release_selection().events
                  if event["open_action_index"] >= handoff and event["withdraw_frame"] is not None]
        if events and len(recorder.states) - 1 - events[-1]["withdraw_frame"] >= CRITERIA.confirmation_steps:
            break
    return metadata


def finish_case(directory, recorder, case, row, handoff, failure, teacher, error):
    """验收整条样片，分文件保存候选观测与真值审计；失败老师动作也不监督。"""
    physical = recorder.audit_arrays()
    labels = recorder.holding_labels()
    release = recorder.release_selection()
    held_frames = np.flatnonzero((labels["labels"] == 1) & (np.arange(len(labels["labels"])) > handoff))
    events = [x for x in release.events if x["open_action_index"] >= handoff and x["withdraw_frame"] is not None]
    release_events = [x for x in release.events if x["open_action_index"] >= handoff and x["release_frame"] is not None]
    transport_empty = []
    if len(held_frames) and teacher:
        open_source = teacher["final_open_action"]
        for frame in range(int(held_frames[0]) + 1, len(recorder.states)):
            action_index = frame - 1
            source = recorder.source_indices[action_index]
            if (labels["labels"][frame] == 0 and source >= 0 and source < open_source
                    and all(a[6] > 0 for a in recorder.actions[max(handoff, frame - 3):frame])
                    and not recorder.success[frame]):
                transport_empty.append(frame)
    accepted = not error and bool(len(held_frames)) and bool(events) and not transport_empty
    mask = supervision_mask(recorder.actors, accepted)
    directory.mkdir(exist_ok=False)
    np.savez_compressed(directory / "observations.npz",
                        **learner_arrays(recorder.images, recorder.wrist_images, recorder.states,
                                         recorder.actions, mask))
    np.savez_compressed(directory / "audit.npz", **physical, holding_labels=labels["labels"],
                        holding_reason=labels["reason"], any_gripper_contact=labels["any_gripper_contact"],
                        outside_contact=labels["outside_contact"],
                        hand_local_relative_m=labels["hand_local_relative_m"],
                        three_frame_span_m=labels["three_frame_span_m"])
    summary = dict(case=asdict(case), origin={k: row[k] for k in ("split", "init", "layout_seed", "t", "kind")},
                   handoff_control_step=handoff, failure_evidence=failure,
                   teacher=teacher, accepted=accepted, training_started=False, promoted_to_training=False,
                   observations=len(recorder.states), actions=len(recorder.actions),
                   context_actions=handoff, teacher_actions=len(recorder.actions) - handoff,
                   eligible_teacher_action_labels=int(mask.sum()), supervised_context_actions=int(mask[:handoff].sum()),
                   first_teacher_held_frame=int(held_frames[0]) if len(held_frames) else None,
                   transport_empty_frames=transport_empty, release_events=list(release.events),
                   confirmed_release_frame=release_events[-1]["release_frame"] if release_events else None,
                   accepted_release_frame=events[-1]["release_frame"] if events else None,
                   accepted_withdraw_frame=events[-1]["withdraw_frame"] if events else None,
                   final_env_success=bool(recorder.success[-1]), error=error,
                   geometry=recorder.geometry_metadata(),
                   privileged_data_file="audit.npz",
                   model_candidate_file="observations.npz",
                   alignment="观测t在actions[t]之前；动作数=观测数-1；前段只作历史，不作正确动作标签。",
                   task_instruction=cl.TASK_NAME[case.task],
                   files={name: file_digest(directory / name) for name in ("observations.npz", "audit.npz")})
    write_json(directory / "summary.json", summary)
    return summary


def verify_frozen_weights():
    """只读核对原9000基线与腕部判断器摘要，避免采集误改已有权重。"""
    actual = {str(path): file_digest(path) for path in EXPECTED_WEIGHTS}
    if any(actual[str(path)] != expected for path, expected in EXPECTED_WEIGHTS.items()):
        raise ValueError("冻结权重摘要与已批准基线不符。")
    return actual


def main():
    """按固定两例清单各运行一次老师，不重试扩样，保存协议、失败和完整录像原始数据。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-accepted-from", type=Path,
                        help="仅复用这两个既定现场中已通过的样片，避免无意义地再次执行。")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    origins = read_rows(ORIGINS)
    rows = [origin_row(case, origins) for case in CASES]
    weights = verify_frozen_weights()
    protocol = dict(
        authorization="用户选择：先准备自动老师，两个任务各验证1条样片。后续批量和训练须另行确认。",
        started_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        cases=[asdict(case) for case in CASES], max_total_control_steps=MAX_STEPS,
        release_criteria=asdict(CRITERIA), existing_check_steps=CHECK_STEPS,
        no_new_perturbations=True, training_started=False, rl_started=False,
        bulk_collection_started=False, shutdown_requested=False,
        frozen_weights_sha256=weights, teacher="完整成功示教的目标位姿移植，使用原生OSC缩放和物体偏移",
        privileged_data="老师和离线验收读物体真值；模型候选数据按白名单另存，不包含真值",
        reuse_accepted_from=str(args.reuse_accepted_from) if args.reuse_accepted_from else None,
        sources={str(path): file_digest(path) for path in
                 (Path(__file__), LEARNING / "src/recovery_teacher.py", ORIGINS, MANIFEST)})
    write_json(args.out / "protocol.json", protocol)
    for path in (Path(__file__), LEARNING / "src/recovery_teacher.py"):
        shutil.copy2(path, args.out / path.name)
    monitor = RunLogger("recovery-teacher/" + args.out.name, 2, unit="条样片", group="补抓示教准备",
                        meta=dict(output=str(args.out), training=False, pilot_only=True))
    summaries, started = [], time.perf_counter()
    try:
        for i, (case, row) in enumerate(zip(CASES, rows)):
            if args.reuse_accepted_from:
                previous = args.reuse_accepted_from / f"task{case.task}"
                previous_summary = json.loads((previous / "summary.json").read_text())
                if previous_summary["accepted"]:
                    if (previous_summary["case"] != asdict(case)
                            or int(previous_summary["origin"]["init"]) != int(row["init"])):
                        raise ValueError("只能复用相同既定现场的已通过样片。")
                    for filename, digest in previous_summary["files"].items():
                        if file_digest(previous / filename) != digest:
                            raise ValueError("复用样片摘要不一致。")
                    shutil.copytree(previous, args.out / f"task{case.task}")
                    summaries.append(previous_summary)
                    monitor.log(i+1, {"pilot/accepted": 1}, note="复用已通过样片，未再次执行")
                    print(f"任务{case.task}复用已通过样片，未再次执行。", flush=True)
                    continue
            env, initials = make_holding_env(case.task)
            recorder = None
            try:
                monitor.update_meta(task=case.task, initial_state=int(row["init"]), phase="精确恢复失败现场")
                recorder, failure = restore_context(case, row, env, initials)
                handoff = len(recorder.actions)
                monitor.update_meta(phase="自动老师接管", handoff_control_step=handoff)
                teacher, error = {}, ""
                try:
                    teacher = run_teacher(recorder, case, teacher)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                summary = finish_case(args.out / f"task{case.task}", recorder, case, row,
                                      handoff, failure, teacher, error)
                summaries.append(summary)
                print(json.dumps({k: summary[k] for k in
                      ("case", "accepted", "handoff_control_step", "actions", "teacher_actions",
                       "first_teacher_held_frame", "accepted_release_frame", "accepted_withdraw_frame", "error")},
                      ensure_ascii=False), flush=True)
                monitor.log(i+1, {"pilot/accepted": int(summary["accepted"])}, note="样片验收，不是主模型成功率")
            finally:
                env.close()
        verify_frozen_weights()
        result = dict(cases=summaries, samples=len(summaries),
                      accepted=sum(x["accepted"] for x in summaries), seconds=time.perf_counter()-started,
                      training_started=False, bulk_collection_started=False,
                      frozen_weights_unchanged=True, shutdown_requested=False)
        write_json(args.out / "summary.json", result)
        monitor.finish("done", summary={k: result[k] for k in
                       ("samples", "accepted", "seconds", "training_started", "shutdown_requested")})
    except Exception as exc:
        write_json(args.out / "failure.json", dict(error=f"{type(exc).__name__}: {exc}", cases=summaries))
        monitor.finish("failed", summary=dict(error=str(exc), training_started=False, shutdown_requested=False))
        raise


if __name__ == "__main__":
    main()
