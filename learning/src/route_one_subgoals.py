"""从完整示教标记中间目标、实际松爪和安全撤离，并保证监督延伸到末帧。

物体真值仅用于离线标注；部署模型仍读取相机与机械臂观测。
"""

from dataclasses import dataclass

import numpy as np


HISTORY_FRAMES = 8
MAX_CHUNK_STEPS = 32
SUBGOAL_FIELDS = (
    "split", "task", "episode", "replay_row", "start_frame", "goal_frame",
    "remaining_steps", "chunk_steps", "goal_reasons", "goal_evidence",
)


@dataclass(frozen=True)
class SubgoalCriteria:
    """制作目标帧标签时使用的比较窗、确认窗和位移阈值。"""
    comparison_steps: int
    confirmation_steps: int
    approach_gain_m: float
    stationary_bowl_m: float
    lift_gain_m: float
    carried_bowl_drift_m: float
    plate_gain_m: float

    def __post_init__(self):
        """检查选帧比较窗、确认窗和位移阈值，拒绝非有限值或不合法的长度及容差。"""
        if self.comparison_steps < 1 or self.confirmation_steps < 1:
            raise ValueError("Comparison and confirmation must each use at least one frame.")
        gains = (self.approach_gain_m, self.lift_gain_m, self.plate_gain_m)
        tolerances = (self.stationary_bowl_m, self.carried_bowl_drift_m)
        if not np.isfinite(gains + tolerances).all() or min(gains) <= 0 or min(tolerances) < 0:
            raise ValueError("Gains must be finite and positive, and tolerances finite and nonnegative.")


@dataclass(frozen=True)
class SubgoalCandidate:
    """一个离线候选目标的帧号、成立原因和位移证据。"""
    frame: int
    reasons: tuple[str, ...]
    evidence: dict[str, float]


def select_subgoals(hand_xyz, bowl_xyz, plate_xyz, success, criteria: SubgoalCriteria):
    """标记持续变化与环境成功的中间目标，并以完整示教末帧作为最后目标。
    
    物体坐标只在离线制作标签时使用；返回目标帧编号、成立原因和位移证据。"""
    success = np.asarray(success, dtype=bool)
    if success.ndim != 1 or not len(success) or not success[-1]:
        raise ValueError("Subgoal labels require a replay that ends in task success.")
    for position in (hand_xyz, bowl_xyz, plate_xyz):
        if position.shape != (len(success), 3) or not np.isfinite(position).all():
            raise ValueError("Each position track must have finite xyz coordinates for every frame.")

    # 环境连续成功的起点仍可分段，但不能代替完整示教的训练终点。
    unsuccessful = np.flatnonzero(~success)
    completion = int(unsuccessful[-1]) + 1 if unsuccessful.size else 0

    hand_to_bowl = bowl_xyz - hand_xyz
    hand_distance = np.linalg.norm(hand_to_bowl, axis=1)
    plate_distance = np.linalg.norm((bowl_xyz - plate_xyz)[:, :2], axis=1)

    candidates = []
    previous_reasons = set()
    first_confirmation = criteria.comparison_steps + criteria.confirmation_steps - 1
    for frame in range(first_confirmation, completion + 1):
        recent_start = frame - criteria.confirmation_steps + 1
        before = slice(recent_start - criteria.comparison_steps, recent_start)
        recent = slice(recent_start, frame + 1)

        approach_gain = np.median(hand_distance[before]) - hand_distance[recent].max()
        bowl_shift = np.linalg.norm(bowl_xyz[recent] - np.median(bowl_xyz[before], axis=0), axis=1).max()
        bowl_lift = bowl_xyz[recent, 2].min() - np.median(bowl_xyz[before, 2])
        hand_lift = hand_xyz[recent, 2].min() - np.median(hand_xyz[before, 2])
        grip_reference = np.median(hand_to_bowl[before], axis=0)
        grip_drift = np.linalg.norm(hand_to_bowl[recent] - grip_reference, axis=1).max()
        plate_gain = np.median(plate_distance[before]) - plate_distance[recent].max()

        reasons = []
        if approach_gain >= criteria.approach_gain_m and bowl_shift <= criteria.stationary_bowl_m:
            reasons.append("hand_approaches_bowl")
        if min(hand_lift, bowl_lift) >= criteria.lift_gain_m and grip_drift <= criteria.carried_bowl_drift_m:
            reasons.append("bowl_rises_with_hand")
        if plate_gain >= criteria.plate_gain_m:
            reasons.append("bowl_approaches_plate")
        if frame == completion:
            reasons.append("task_success")

        if set(reasons) - previous_reasons:
            evidence = {
                "hand_to_bowl_gain_m": float(approach_gain),
                "bowl_shift_m": float(bowl_shift),
                "hand_lift_m": float(hand_lift),
                "bowl_lift_m": float(bowl_lift),
                "hand_to_bowl_drift_m": float(grip_drift),
                "bowl_to_plate_gain_m": float(plate_gain),
            }
            candidates.append(SubgoalCandidate(frame, tuple(reasons), evidence))
        previous_reasons = set(reasons)

    if completion < first_confirmation:
        candidates.append(SubgoalCandidate(completion, ("task_success",), {}))

    # 完整保留成功之后的松爪、撤手等真实动作，不再在环境成功帧截断监督。
    demonstration_end = len(success) - 1
    if candidates[-1].frame == demonstration_end:
        last = candidates[-1]
        candidates[-1] = SubgoalCandidate(
            last.frame, (*last.reasons, "demonstration_end"), last.evidence,
        )
    else:
        candidates.append(SubgoalCandidate(demonstration_end, ("demonstration_end",), {}))
    return candidates


@dataclass(frozen=True)
class ReleaseCriteria:
    """用户确认的实际开爪、碗静止和手撤离判据，单位为米和观测帧。"""
    confirmation_steps: int
    open_width_m: float
    stationary_bowl_m: float
    withdraw_gain_m: float
    require_stable_tail: bool = False

    def __post_init__(self):
        """拒绝非整数确认窗、非有限数值及不合法的开度或位移。"""
        if (
            isinstance(self.confirmation_steps, (bool, np.bool_))
            or not isinstance(self.confirmation_steps, (int, np.integer))
            or self.confirmation_steps < 1
        ):
            raise ValueError("确认窗必须是至少一帧的整数。")
        if not isinstance(self.require_stable_tail, bool):
            raise ValueError("是否核验后续稳定必须显式使用布尔值。")
        values = (self.open_width_m, self.stationary_bowl_m, self.withdraw_gain_m)
        if (
            not np.isfinite(values).all() or self.open_width_m <= 0
            or self.stationary_bowl_m < 0 or self.withdraw_gain_m <= 0
        ):
            raise ValueError("开爪和撤离阈值须有限且为正，碗位移容差须有限且非负。")


@dataclass(frozen=True)
class ReleaseSelection:
    """已确认的关键目标及每段开爪命令的证据记录，缺证据时不伪造目标。"""
    candidates: tuple[SubgoalCandidate, ...]
    events: tuple[dict, ...]


def _open_command_runs(commands):
    """枚举真实合爪之后的连续开爪段，返回首动作下标和末观测帧号。"""
    negative = commands < 0
    starts = np.flatnonzero(negative & ~np.r_[False, negative[:-1]])
    for start in starts:
        previous = np.flatnonzero(commands[:start] != 0)
        if not previous.size or commands[previous[-1]] <= 0:
            continue
        stopped = np.flatnonzero(~negative[start:])
        end = int(start + stopped[0]) if stopped.size else len(commands)
        # 动作 start 在观测 start 之后执行，因此第一帧实际开爪后观测是 start+1。
        yield int(start), end


def _position_span_m(positions):
    """计算一个确认窗内任意两帧位置的最大距离，避免只看首尾漏掉来回移动。"""
    return float(np.linalg.norm(positions[:, None] - positions[None, :], axis=-1).max())


def select_release_subgoals(
    hand_xyz, bowl_xyz, plate_xyz, success, gripper_widths, gripper_commands,
    criteria: ReleaseCriteria,
):
    """从完整回放确认实际松爪及稳定撤离，返回目标与未确认原因。

    开爪命令仅用于定位动作段，实际开度和碗的连续观测决定能否标记目标。
    撤离同时核对手碗间距和手相对松爪前碗位置的距离，防止碗自行移动冒充手撤离。
    所有物体坐标只用于离线标注，不加入模型输入。
    """
    success = np.asarray(success, dtype=bool)
    frames = len(success) if success.ndim == 1 else 0
    positions = tuple(np.asarray(x, dtype=np.float64) for x in (hand_xyz, bowl_xyz, plate_xyz))
    widths = np.asarray(gripper_widths, dtype=np.float64)
    commands = np.asarray(gripper_commands, dtype=np.float64)
    if (
        success.ndim != 1 or frames < 1 or widths.shape != (frames,)
        or commands.shape != (frames - 1,) or not np.isfinite(widths).all()
        or not np.isfinite(commands).all() or (widths < 0).any()
    ):
        raise ValueError("开爪判定需要逐帧实际开度、逐转移命令及有效的成功标记。")
    if any(x.shape != (frames, 3) or not np.isfinite(x).all() for x in positions):
        raise ValueError("手、碗和盘子必须为与观测对齐的有限三维位置。")
    hand, bowl, plate = positions
    hand_bowl_distance = np.linalg.norm(hand - bowl, axis=1)
    candidates, events = [], []
    count = criteria.confirmation_steps

    for start, end in _open_command_runs(commands):
        event = {
            "open_action_index": start, "first_open_observation": start + 1,
            "last_open_observation": end, "observations_after_open": end - start,
            "max_recorded_open_width_m": float(widths[start + 1:end + 1].max()),
            "release_frame": None, "withdraw_frame": None,
            "opening_confirmed_somewhere": False, "support_confirmed_somewhere": False,
            "stationary_confirmed_somewhere": False,
            "withdraw_distance_confirmed_somewhere": False,
            "bowl_moved_after_release": False, "support_lost_after_release": False,
        }
        release_frame = None
        reference_distance = float(hand_bowl_distance[start])
        fixed_bowl_distances = np.linalg.norm(hand - bowl[start], axis=1)
        fixed_reference = float(fixed_bowl_distances[start])

        for frame in range(start + count, end + 1):
            recent = slice(frame - count + 1, frame + 1)
            opening = bool(np.all(widths[recent] >= criteria.open_width_m))
            supported = bool(np.all(success[recent]))
            span = _position_span_m(bowl[recent])
            stationary = span <= criteria.stationary_bowl_m
            event["opening_confirmed_somewhere"] |= opening
            event["support_confirmed_somewhere"] |= supported
            event["stationary_confirmed_somewhere"] |= stationary
            actual_gain = float(hand_bowl_distance[recent].min() - reference_distance)
            hand_only_gain = float(fixed_bowl_distances[recent].min() - fixed_reference)
            # 两种距离都满足同一撤离门槛；碗自己下落而手未动，不能满足后一项。
            clearance = min(actual_gain, hand_only_gain)
            common = {
                "open_action_index": float(start),
                "minimum_gripper_width_m": float(widths[recent].min()),
                "bowl_confirmation_span_m": span,
                "hand_bowl_distance_m": float(hand_bowl_distance[frame]),
                "bowl_plate_xy_m": float(np.linalg.norm((bowl[frame] - plate[frame])[:2])),
                "hand_bowl_clearance_gain_m": actual_gain,
                "hand_only_clearance_gain_m": hand_only_gain,
            }
            if release_frame is None and opening and supported and stationary:
                release_frame = frame
                event["release_frame"] = frame
                candidates.append(SubgoalCandidate(frame, ("gripper_released",), common.copy()))

            if release_frame is None:
                continue
            stable_period = slice(release_frame, frame + 1)
            drift = float(np.linalg.norm(bowl[stable_period] - bowl[release_frame], axis=1).max())
            remains_supported = bool(np.all(success[stable_period]))
            event["bowl_moved_after_release"] |= drift > criteria.stationary_bowl_m
            event["support_lost_after_release"] |= not remains_supported
            event["withdraw_distance_confirmed_somewhere"] |= clearance >= criteria.withdraw_gain_m
            if (
                event["withdraw_frame"] is None and opening and supported and stationary
                and remains_supported and drift <= criteria.stationary_bowl_m
                and clearance >= criteria.withdraw_gain_m
            ):
                event["withdraw_frame"] = frame
                candidates.append(SubgoalCandidate(
                    frame, ("stable_withdrawal",),
                    {**common, "release_confirmation_frame": float(release_frame),
                     "bowl_drift_since_release_m": drift},
                ))

        reasons = []
        if release_frame is None:
            if end - start < count:
                reasons.append("not_enough_open_observations")
            if not event["opening_confirmed_somewhere"]:
                reasons.append("actual_opening_not_confirmed")
            if not event["support_confirmed_somewhere"]:
                reasons.append("plate_support_not_confirmed")
            if not event["stationary_confirmed_somewhere"]:
                reasons.append("bowl_stationarity_not_confirmed")
            if not reasons:
                reasons.append("release_conditions_not_simultaneous")
        elif event["withdraw_frame"] is None:
            if not event["withdraw_distance_confirmed_somewhere"]:
                reasons.append("hand_withdrawal_not_confirmed")
            if event["bowl_moved_after_release"]:
                reasons.append("bowl_moved_after_release")
            if event["support_lost_after_release"]:
                reasons.append("plate_support_lost_after_release")
            if not reasons:
                reasons.append("withdrawal_conditions_not_simultaneous")
        event["unconfirmed_reasons"] = reasons
        if event["withdraw_frame"] is not None:
            frame = event["withdraw_frame"]
            event["remaining_observations_after_withdrawal"] = frames - frame - 1
            event["later_bowl_drift_m"] = float(np.linalg.norm(bowl[frame:] - bowl[frame], axis=1).max())
            event["later_all_supported"] = bool(np.all(success[frame:]))
            # 后续核验延续同一个松爪参考位置，不能在撤离帧重置后放宽累计漂移。
            event["bowl_drift_from_release_through_end_m"] = float(
                np.linalg.norm(bowl[release_frame:] - bowl[release_frame], axis=1).max()
            )
            event["supported_from_release_through_end"] = bool(np.all(success[release_frame:]))
            if criteria.require_stable_tail and (
                event["bowl_drift_from_release_through_end_m"] > criteria.stationary_bowl_m
                or not event["supported_from_release_through_end"]
            ):
                # 用户确认排除已知后续不稳的撤离目标；有效松爪目标和原始动作仍保留。
                candidates = [
                    point for point in candidates
                    if not (point.frame == frame and point.reasons == ("stable_withdrawal",))
                ]
                event["withdraw_candidate_frame"] = frame
                event["withdraw_frame"] = None
                event["withdraw_rejected_for_later_instability"] = True
                if event["bowl_drift_from_release_through_end_m"] > criteria.stationary_bowl_m:
                    event["unconfirmed_reasons"].append("later_bowl_moved")
                if not event["supported_from_release_through_end"]:
                    event["unconfirmed_reasons"].append("later_plate_support_lost")
        events.append(event)
    return ReleaseSelection(tuple(candidates), tuple(events))


def merge_subgoal_candidates(*groups):
    """按真实帧号合并目标；同时完成多项技能时保留多条原因而不制造假帧。"""
    combined = {}
    for group in groups:
        for candidate in group:
            item = combined.setdefault(candidate.frame, {"reasons": [], "evidence": {}})
            for reason in candidate.reasons:
                if reason not in item["reasons"]:
                    item["reasons"].append(reason)
            item["evidence"].update(candidate.evidence)
    return [
        SubgoalCandidate(frame, tuple(item["reasons"]), item["evidence"])
        for frame, item in sorted(combined.items())
    ]
