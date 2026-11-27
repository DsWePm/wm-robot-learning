"""用已批准的过去三帧接触与局部相对运动制作离线标签，物体真值绝不作为判断器输入。"""

import numpy as np
from scipy.spatial.transform import Rotation


def contact_facts(evidence, metadata):
    """从每帧原始接触对恢复全夹爪接触和夹爪外接触，掌部也属于夹爪。"""
    names = evidence["geom_names"].tolist()
    targets = set(metadata["geometry_ids"]["target"])
    gripper = {i for i, name in enumerate(names) if name.startswith("gripper0_")}
    fingers = set(metadata["geometry_ids"]["left_finger"]) | set(metadata["geometry_ids"]["right_finger"])
    if not gripper or not fingers <= gripper or targets & gripper:
        raise ValueError("夹爪命名组与已记录的手指几何编号不一致。")
    offsets = evidence["contact_offsets"]
    frames = len(evidence["states"])
    pairs = evidence["target_contact_geom_pairs"]
    if len(offsets) != frames + 1 or offsets[0] != 0 or offsets[-1] != len(pairs):
        raise ValueError("接触偏移与观测数量不一致。")
    if np.any(np.diff(offsets) < 0):
        raise ValueError("接触偏移不能倒退。")
    any_gripper = np.zeros(frames, dtype=bool)
    outside = np.zeros(frames, dtype=bool)
    for frame in range(frames):
        for first, second in pairs[offsets[frame]:offsets[frame + 1]]:
            if first not in targets and second not in targets:
                raise ValueError("目标接触记录混入了其他接触。")
            partners = {int(first), int(second)} - targets
            any_gripper[frame] |= bool(partners & gripper)
            outside[frame] |= bool(partners - gripper)
    return any_gripper, outside


def causal_holding_labels(evidence, metadata, *, confirmation_frames=3, maximum_relative_span_m=0.003):
    """只看当前及过去三帧生成1／0／-1标签；-1表示不计分类损失，返回逐帧原因与审计证据。"""
    if confirmation_frames != 3 or maximum_relative_span_m != 0.003:
        raise ValueError("首版只执行用户已批准的三帧／三毫米规则。")
    states = np.asarray(evidence["states"])
    relative = np.asarray(evidence["target_minus_hand_m"])
    if states.shape != (len(states), 8) or relative.shape != (len(states), 3):
        raise ValueError("机械臂与目标局部相对位置数组不匹配。")
    if not np.isfinite(states).all() or not np.isfinite(relative).all():
        raise ValueError("物理取证出现非有限位置，不能自动补值。")
    local_relative = Rotation.from_rotvec(states[:, 3:6]).inv().apply(relative)
    any_gripper, outside = contact_facts(evidence, metadata)
    bilateral = evidence["left_finger_contact"] & evidence["right_finger_contact"]
    labels = np.full(len(states), -1, dtype=np.int8)
    reasons = np.full(len(states), "insufficient_history", dtype="<U40")
    spans = np.full(len(states), np.nan, dtype=np.float64)
    for t in range(2, len(states)):
        window = slice(t - 2, t + 1)
        q = local_relative[window]
        span = float(np.linalg.norm(q[:, None] - q[None, :], axis=-1).max())
        spans[t] = span
        if not any_gripper[window].any():
            labels[t], reasons[t] = 0, "no_gripper_contact_three_frames"
        elif bilateral[window].all() and not outside[window].any() and span <= maximum_relative_span_m:
            labels[t], reasons[t] = 1, "bilateral_free_stable_three_frames"
        elif outside[window].any():
            reasons[t] = "outside_contact_transition"
        elif not bilateral[window].all():
            reasons[t] = "one_sided_or_contact_interruption"
        else:
            reasons[t] = "relative_slip_over_three_mm"
    return {
        "labels": labels, "reason": reasons, "any_gripper_contact": any_gripper,
        "outside_contact": outside, "both_fingers_contact": bilateral,
        "hand_local_relative_m": local_relative, "three_frame_span_m": spans,
    }
