"""将完整成功示教的末端目标位姿移到补抓现场，严格分离老师动作标签与离线物体真值。

本模块没有神经网络或优化器。位置、姿态增量沿用仿真原生OSC控制器的缩放，
不增加新的控制增益；插值速度由成功示教的实际位移统计得到。
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass(frozen=True)
class OscScaling:
    """原生六维OSC输入与实际米／弧度范围，不包含第七维夹爪命令。"""
    input_min: np.ndarray
    input_max: np.ndarray
    output_min: np.ndarray
    output_max: np.ndarray

    def __post_init__(self):
        """要求六维有限且严格递增的映射，防止错误地把角度当成平移。"""
        for name in ("input_min", "input_max", "output_min", "output_max"):
            value = np.asarray(getattr(self, name), dtype=np.float64)
            if value.shape != (6,) or not np.isfinite(value).all():
                raise ValueError("OSC缩放必须是有限六维数组。")
            object.__setattr__(self, name, value)
        if np.any(self.input_max <= self.input_min) or np.any(self.output_max <= self.output_min):
            raise ValueError("OSC缩放上下界必须严格递增。")

    @classmethod
    def from_controller(cls, controller):
        """读取运行中控制器的实际范围；拒绝变阻抗或绝对位姿接口。"""
        if controller.impedance_mode != "fixed" or not controller.use_delta:
            raise ValueError("补抓老师只适用于现有固定阻抗、位姿增量OSC。")
        return cls(**{name: getattr(controller, name) for name in
                      ("input_min", "input_max", "output_min", "output_max")})

    def physical_delta(self, action):
        """按robosuite原公式把归一化六维动作换成米／弧度，并裁到原范围。"""
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError("位姿增量必须是有限六维数组。")
        scale = (self.output_max - self.output_min) / (self.input_max - self.input_min)
        return ((np.clip(action, self.input_min, self.input_max)
                 - (self.input_max + self.input_min) / 2) * scale
                + (self.output_max + self.output_min) / 2)

    def normalized_delta(self, delta):
        """反解同一原生缩放，裁剪后返回合法的六维增量命令。"""
        delta = np.asarray(delta, dtype=np.float64)
        if delta.shape != (6,) or not np.isfinite(delta).all():
            raise ValueError("目标误差必须是有限六维数组。")
        scale = (self.output_max - self.output_min) / (self.input_max - self.input_min)
        action = ((delta - (self.output_max + self.output_min) / 2) / scale
                  + (self.input_max + self.input_min) / 2)
        return np.clip(action, self.input_min, self.input_max)

    def as_dict(self):
        """导出实际控制范围，便于复现且不修改环境参数。"""
        return {name: getattr(self, name).tolist() for name in
                ("input_min", "input_max", "output_min", "output_max")}


def reference_goals(states, actions, scaling):
    """还原每条示教动作设定的绝对末端目标；零旋转命令沿用上次姿态目标。

    states[t]在actions[t]之前。输出目标与动作等长，不能使用执行后状态冒充动作。
    原生OSC在旋转增量为零时不重置姿态目标，因此需要从原始第0帧顺序还原。
    """
    states, actions = np.asarray(states), np.asarray(actions)
    if states.shape != (len(actions) + 1, 8) or actions.shape[1:] != (7,):
        raise ValueError("参考示教必须满足观测数等于动作数加一。")
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("参考示教含非有限值。")
    positions, rotations = [], []
    goal_rotation = Rotation.from_rotvec(states[0, 3:6]).as_matrix()
    for state, action in zip(states[:-1], actions):
        delta = scaling.physical_delta(action[:6])
        positions.append(state[:3] + delta[:3])
        if np.any(delta[3:] != 0):
            goal_rotation = (Rotation.from_rotvec(delta[3:]).as_matrix()
                             @ Rotation.from_rotvec(state[3:6]).as_matrix())
        rotations.append(goal_rotation.copy())
    return np.asarray(positions), np.asarray(rotations)


def pose_action(state, target_position, target_rotation, gripper_command, scaling):
    """用当前实际末端观测追踪绝对目标，并反解原生OSC增量；夹爪保持显式开／合。

    位置保持是反复追同一绝对目标，不是重复最后一条平移增量。
    """
    state = np.asarray(state)
    position = np.asarray(target_position)
    rotation = np.asarray(target_rotation)
    if state.shape != (8,) or position.shape != (3,) or rotation.shape != (3, 3):
        raise ValueError("末端状态或目标位姿维数错误。")
    if gripper_command not in (-1, 1):
        raise ValueError("夹爪命令只能沿用原开爪-1／合爪+1约定。")
    current_rotation = Rotation.from_rotvec(state[3:6]).as_matrix()
    rotation_delta = Rotation.from_matrix(rotation @ current_rotation.T).as_rotvec()
    delta = np.r_[position - state[:3], rotation_delta]
    return np.r_[scaling.normalized_delta(delta), float(gripper_command)]


def demonstration_speed(states, scaling):
    """从参考示教取非零逐步位移／转角中位数；没有旋转时退回原生旋转范围。"""
    states = np.asarray(states)
    distance = np.linalg.norm(np.diff(states[:, :3], axis=0), axis=1)
    positive = distance[distance > 0]
    if not positive.size:
        raise ValueError("参考示教没有位移，不能据此连接到抓取轨迹。")
    matrices = Rotation.from_rotvec(states[:, 3:6]).as_matrix()
    angles = Rotation.from_matrix(matrices[1:] @ matrices[:-1].transpose(0, 2, 1)).magnitude()
    positive_angles = angles[angles > 0]
    angular = float(np.median(positive_angles)) if positive_angles.size else float(scaling.output_max[3:].min())
    return float(np.median(positive)), angular


def interpolate_poses(start_position, start_rotation, end_position, end_rotation,
                      translation_per_step, rotation_per_step):
    """用示教速度连接两个位姿；返回不含起点、含终点的平移与旋转序列。"""
    if translation_per_step <= 0 or rotation_per_step <= 0:
        raise ValueError("连接速度必须为正。")
    start_position, end_position = np.asarray(start_position), np.asarray(end_position)
    rotation_distance = float(Rotation.from_matrix(end_rotation @ start_rotation.T).magnitude())
    steps = max(1, math.ceil(float(np.linalg.norm(end_position - start_position)) / translation_per_step),
                math.ceil(rotation_distance / rotation_per_step))
    fractions = np.arange(1, steps + 1) / steps
    positions = start_position + fractions[:, None] * (end_position - start_position)
    rotations = Slerp([0, 1], Rotation.from_matrix(np.stack([start_rotation, end_rotation])))(fractions).as_matrix()
    return positions, rotations


def transplanted_goals(positions, bowl_offset, plate_offset, first_held_frame, final_open_action):
    """抓取前跟随现场碗偏移，持物后逐步换成盘子偏移；两端来自真实成功模板。"""
    positions = np.asarray(positions)
    if not 0 <= first_held_frame < final_open_action < len(positions):
        raise ValueError("参考示教必须先稳定拿起，再有最终松爪动作。")
    weight = np.clip((np.arange(len(positions)) - first_held_frame)
                     / (final_open_action - first_held_frame), 0, 1)
    offsets = ((1 - weight[:, None]) * np.asarray(bowl_offset)
               + weight[:, None] * np.asarray(plate_offset))
    return positions + offsets


def supervision_mask(action_actors, accepted):
    """只有整条老师样片验收通过时才允许老师动作作标签；失败历史始终不监督。"""
    actors = np.asarray(action_actors)
    if actors.ndim != 1 or not np.isin(actors, ["historical_context", "teacher"]).all():
        raise ValueError("动作来源必须明确区分旧历史和自动老师。")
    return (actors == "teacher") & bool(accepted)


def learner_arrays(images, wrist_images, states, actions, action_mask):
    """按白名单构造候选模型数据，不接受物体坐标、接触、阶段真值或成功标记。"""
    images, wrist_images = np.asarray(images), np.asarray(wrist_images)
    states, actions, action_mask = np.asarray(states), np.asarray(actions), np.asarray(action_mask)
    frames = len(states)
    if states.shape != (frames, 8) or actions.shape != (frames - 1, 7):
        raise ValueError("候选数据观测／动作数量没有对齐。")
    if images.shape != (frames, 256, 256, 3) or wrist_images.shape != images.shape:
        raise ValueError("样片必须保留原256像素的两个真实视角。")
    if images.dtype != np.uint8 or wrist_images.dtype != np.uint8:
        raise ValueError("相机应为原始uint8画面。")
    if action_mask.shape != (frames - 1,) or action_mask.dtype != bool:
        raise ValueError("监督掩码必须与动作逐条对齐。")
    return dict(images=images, wrist_images=wrist_images, states=states, actions=actions,
                action_supervision_mask=action_mask)
