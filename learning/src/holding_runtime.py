"""将冻结腕部持物判断器接到真实观测流，显式对齐图像、机械臂和已执行动作；本模块不决定控制分支。"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from holding_data import file_digest
from holding_judge import HoldingJudge
from holding_observation import HoldingState, freeze_reused_models, prepare_holding_observation


@dataclass(frozen=True)
class HoldingThresholds:
    """由调用者明确提供的运行分数门槛；模块不自行选择部署数字。"""

    lower: float
    upper: float

    def __post_init__(self):
        """拒绝颠倒或越界门槛，避免空手和持物区间重叠。"""
        if not 0 <= self.lower < self.upper <= 1:
            raise ValueError("门槛须满足0≤空手上限<持物下限≤1。")


@dataclass(frozen=True)
class HoldingEstimate:
    """当前判断及其真实历史范围；不包含未来预测、物体真值或新控制动作。"""

    probability: float
    state: HoldingState
    thresholds_configured: bool
    first_control_step: int
    current_control_step: int
    observed_frames: int


def wrist_image_from_observation(observation):
    """只取腕部RGB并沿用项目180度方向约定，不读取物体位置或成功标记。"""
    return np.ascontiguousarray(observation["robot0_eye_in_hand_image"][::-1, ::-1])


class WristHoldingRuntime:
    """复用主流程的冻结ResNet／PCA和标准化，独立读取腕部图像，不占用第二份视觉模型。"""

    def __init__(self, checkpoint_path, observer, *, thresholds=None):
        """核对腕部最佳权重及标准化，冻结小判断器；门槛未给定时只提供分数并标为证据不足。"""
        self.path = Path(checkpoint_path)
        checkpoint = torch.load(self.path, map_location=observer.dev, weights_only=False)
        self.config = checkpoint["config"]
        if self.config.get("camera") != "robot0_eye_in_hand":
            raise ValueError("当前接入只接受腕部相机训练的判断器。")
        if checkpoint["epoch"] != checkpoint["best_epoch"]:
            raise ValueError("请接入开发验证选中的best权重，不能误用最后一轮。")
        if checkpoint["snapshot"]["normalizer"] != observer.norm.state_dict():
            raise ValueError("主流程和持物判断器的标准化必须完全一致。")
        for name in ("holding_judge.py", "holding_observation.py"):
            path = Path(__file__).parent / name
            expected = checkpoint["snapshot"]["source_sha256"].get(str(path))
            if expected != file_digest(path):
                raise ValueError(f"判断网络或观测接口与训练记录不一致：{name}")
        network = {key: self.config["network"][key] for key in
                   ("projection_width", "hidden_width", "classifier_width", "dropout")}
        self.observer, self.device, self.thresholds = observer, torch.device(observer.dev), thresholds
        self.model = HoldingJudge(**network).to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        if sum(p.numel() for p in self.model.parameters()) != self.config["network"]["expected_parameters"]:
            raise ValueError("接入网络参数量与已批准版本不一致。")
        freeze_reused_models(self.model, observer.encoder)
        self.checkpoint_sha256 = file_digest(self.path)
        self.best_epoch = checkpoint["epoch"]
        self.frames = deque(maxlen=self.config["network"]["history"])

    def reset(self):
        """开始新轨迹时清除八帧缓存，不改权重，也不把上一回合隐藏信息带进来。"""
        self.frames.clear()

    def append(self, *, control_step, wrist_image, robot_state, previous_action=None):
        """追加同一真实控制步的画面和状态；前动作必须是到达这一帧已经实际执行的动作。"""
        image = np.asarray(wrist_image)
        robot = np.asarray(robot_state)
        if not isinstance(control_step, int) or control_step < 0:
            raise ValueError("实际控制步编号必须是非负整数。")
        if self.frames and control_step != self.frames[-1]["step"] + 1:
            raise ValueError("腕部观测必须逐控制步连续，不能把隔八步的画面冒充连续八帧。")
        if image.dtype != np.uint8 or image.shape != (256, 256, 3):
            raise ValueError("腕部图像应为既有256×256 RGB原观测。")
        if robot.shape != (8,) or not np.isfinite(robot).all():
            raise ValueError("机械臂观测应为有限八维实际状态。")
        if self.frames and previous_action is None:
            raise ValueError("非首帧必须提供此前实际执行的七维动作。")
        if previous_action is not None:
            previous_action = np.asarray(previous_action)
            if previous_action.shape != (7,) or not np.isfinite(previous_action).all():
                raise ValueError("前动作应为有限七维实际控制。")
        self.frames.append({
            "step": control_step, "image": image.copy(), "robot": robot.copy(),
            "previous_action": None if previous_action is None else previous_action.copy(),
            "features": None, "normalized_robot": None,
        })

    @torch.inference_mode()
    def observation(self):
        """只编码尚未缓存的腕部帧，构造与离线训练相同的左补齐历史和七条过去动作。"""
        if not self.frames:
            raise ValueError("没有实际腕部观测时不能生成持物判断。")
        records = list(self.frames)
        missing = [row for row in records if row["features"] is None]
        with torch.autocast(device_type=self.device.type, enabled=False):
            if missing:
                visual, robot = self.observer.features(
                    [row["image"] for row in missing], [row["robot"] for row in missing])
                for index, row in enumerate(missing):
                    row["features"], row["normalized_robot"] = visual[0, index], robot[0, index]
            count = len(records)
            features = torch.zeros(1, 8, 16, 128, dtype=torch.float32, device=self.device)
            states = torch.zeros(1, 8, 8, dtype=torch.float32, device=self.device)
            actions = torch.zeros(1, 7, 7, dtype=torch.float32, device=self.device)
            valid = torch.zeros(1, 8, dtype=torch.bool, device=self.device)
            features[0, -count:] = torch.stack([row["features"] for row in records])
            states[0, -count:] = torch.stack([row["normalized_robot"] for row in records])
            valid[0, -count:] = True
            if count > 1:
                previous = torch.as_tensor(np.stack([row["previous_action"] for row in records[1:]]),
                                           dtype=torch.float32, device=self.device)
                actions[0, -(count-1):] = (previous-self.observer.nt["a_mean"]) / self.observer.nt["a_std"]
        return prepare_holding_observation(history_features=features, history_states=states,
                                           history_actions=actions, history_mask=valid)

    @torch.inference_mode()
    def estimate(self):
        """返回当前持物分数；门槛必须由外部配置明确给定，这里不会丢弃动作或结束回合。"""
        observation = self.observation()
        self.model.eval()
        with torch.autocast(device_type=self.device.type, enabled=False):
            probability = float(self.model(observation).sigmoid()[0])
        state = HoldingState.INSUFFICIENT
        if self.thresholds is not None:
            if probability <= self.thresholds.lower:
                state = HoldingState.NOT_HELD
            elif probability >= self.thresholds.upper:
                state = HoldingState.HELD
        return HoldingEstimate(probability, state, self.thresholds is not None,
                               self.frames[0]["step"], self.frames[-1]["step"], len(self.frames))
