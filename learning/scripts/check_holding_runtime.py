"""核验腕部持物判断器在线接口与原离线输入一致，覆盖逐步对齐、滚动缓存、冻结及缺失观测处理。"""

import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

LEARNING = Path(__file__).resolve().parents[1]
LAB = LEARNING.parent / "wm-robot-lab"
sys.path.insert(0, str(LEARNING / "src"))
from holding_data import HoldingDataset, HoldingEpisode
from holding_observation import HoldingState
from holding_runtime import HoldingThresholds, WristHoldingRuntime, wrist_image_from_observation
from wm_data import Normalizer

CHECKPOINT = LAB / "outputs/holding-judge/wrist-seed7-20261126/best.pt"


class CachedObserver:
    """测试中以原真实缓存代替昂贵编码器，机械臂标准化仍执行正式运算。"""

    def __init__(self, features, normalizer):
        """保存原视觉特征和标准化，为冻结检查放入一个有参数的占位编码器。"""
        self.dev, self.norm = "cpu", normalizer
        self.nt = normalizer.to_torch("cpu")
        self.encoder = torch.nn.Linear(1, 1)
        self.features_by_frame = features
        self.calls = []

    def features(self, images, states):
        """按测试图像内帧号取同一帧缓存，记录实际编码次数，标准化八维实测状态。"""
        frames = [int(image[0, 0, 0]) for image in images]
        self.calls.append(frames)
        features = torch.as_tensor(self.features_by_frame[frames], dtype=torch.float32)
        robot = torch.as_tensor(np.stack(states), dtype=torch.float32)
        return features[None], ((robot-self.nt["s_mean"]) / self.nt["s_std"])[None]


class HoldingRuntimeChecks(unittest.TestCase):
    """逐项防止把未来动作、跨步稀疏帧或另一回合历史错误地传给冻结判断器。"""

    @classmethod
    def setUpClass(cls):
        """读取一条既有示教的真实缓存与动作，不创建优化器或启动仿真。"""
        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        cls.norm = Normalizer.from_state_dict(checkpoint["snapshot"]["normalizer"])
        cls.source = LAB / "outputs/holding-camera/20261126-wrist/demonstrations/task34-ep1273.npz"
        with np.load(cls.source, allow_pickle=False) as z:
            cls.states, cls.actions = z["states"], z["actions"]
        feature_dir = LAB / "outputs/holding-camera/20261126-wrist/features"
        import csv
        with (feature_dir/"replays.csv").open(encoding="utf-8-sig", newline="") as stream:
            row = next(r for r in csv.DictReader(stream) if r["task"] == "34" and r["episode"] == "1273")
        with np.load(feature_dir/"wm_store.npz", allow_pickle=False) as z:
            start, length = int(row["row"]), int(row["length"])
            cls.visual = z["feats"][start:start+length].astype(np.float32) / cls.norm.img_scale
        with np.load(LAB/"outputs/holding-judge/20261126-labels/task34-ep1273.npz") as z:
            cls.labels, cls.reasons = z["labels"], z["reason"]

    def setUp(self):
        """每项检查重新建立小判断器及空历史，防止测试之间相互污染。"""
        self.observer = CachedObserver(self.visual, self.norm)
        self.runtime = WristHoldingRuntime(CHECKPOINT, self.observer)

    def append_frame(self, frame):
        """把同一帧原机械臂和此前原动作按在线接口送入，图像仅携带测试帧索引。"""
        image = np.full((256, 256, 3), frame, dtype=np.uint8)
        self.runtime.append(control_step=frame, wrist_image=image, robot_state=self.states[frame],
                            previous_action=None if frame == 0 else self.actions[frame-1])

    def test_first_frame_padding(self):
        """只有一帧时掩码明确有效帧数量，七条不存在的过去动作全部补零。"""
        self.append_frame(0)
        obs = self.runtime.observation()
        self.assertEqual(int(obs.history_valid.sum()), 1)
        self.assertFalse(obs.executed_actions.any())
        self.assertFalse(obs.visual_history[:, :7].any())

    def test_rolling_input_matches_offline(self):
        """经过多次短块检查和滚动淘汰后，最后八帧及七条动作与离线输入逐值一致。"""
        for frame in range(13):
            self.append_frame(frame)
            if frame in (2, 4):
                self.runtime.estimate()
        episode = HoldingEpisode(self.visual, self.states, self.actions, self.labels, self.reasons,
                                 {"task": 34, "episode": 1273}, True)
        dataset = HoldingDataset([episode], self.norm, "cpu")
        expected = dataset.observation([12])
        actual = self.runtime.observation()
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        expected_score = float(self.runtime.model(expected).sigmoid()[0])
        self.assertEqual(self.runtime.estimate().probability, expected_score)

    def test_repeated_check_uses_cached_frames(self):
        """相同真实观测重复检查不会再次编码，也不会改变分数。"""
        for frame in range(8):
            self.append_frame(frame)
        first = self.runtime.estimate()
        calls = len(self.observer.calls)
        second = self.runtime.estimate()
        self.assertEqual(first, second)
        self.assertEqual(len(self.observer.calls), calls)

    def test_sparse_or_missing_action_rejected(self):
        """跳过控制步或漏掉前动作均报错，不能把每八步一张图当成连续历史。"""
        self.append_frame(0)
        with self.assertRaises(ValueError):
            self.runtime.append(control_step=8, wrist_image=np.zeros((256,256,3), np.uint8),
                                robot_state=self.states[8], previous_action=self.actions[7])
        with self.assertRaises(ValueError):
            self.runtime.append(control_step=1, wrist_image=np.zeros((256,256,3), np.uint8),
                                robot_state=self.states[1])
        self.assertEqual(len(self.runtime.frames), 1)

    def test_privileged_input_rejected(self):
        """公开接口拒绝对象位置、接触或成功信息等额外输入。"""
        with self.assertRaises(TypeError):
            self.runtime.append(control_step=0, wrist_image=np.zeros((256,256,3), np.uint8),
                                robot_state=self.states[0], object_positions=np.zeros(3))

    def test_models_frozen_and_no_default_control_threshold(self):
        """主编码器与小判断器全部冻结；运行门槛未给定时不擅自输出空手确认。"""
        self.assertFalse(any(p.requires_grad for p in self.runtime.model.parameters()))
        self.assertFalse(any(p.requires_grad for p in self.observer.encoder.parameters()))
        self.append_frame(0)
        result = self.runtime.estimate()
        self.assertEqual(result.state, HoldingState.INSUFFICIENT)
        self.assertFalse(result.thresholds_configured)

    def test_normalizer_mismatch_rejected(self):
        """机械臂或视觉标准化不同则拒绝接入，防止新主模型错用小判断器尺度。"""
        wrong = Normalizer.from_state_dict(self.norm.state_dict())
        wrong.img_scale += 1
        with self.assertRaises(ValueError):
            WristHoldingRuntime(CHECKPOINT, CachedObserver(self.visual, wrong))

    def test_reset_and_image_direction(self):
        """新回合清空历史，腕部图像沿用180度方向约定且只读取相机键。"""
        self.append_frame(0); self.runtime.estimate(); self.runtime.reset()
        self.assertEqual(len(self.runtime.frames), 0)
        raw = np.arange(256*256*3, dtype=np.uint8).reshape(256,256,3)
        np.testing.assert_array_equal(wrist_image_from_observation({"robot0_eye_in_hand_image": raw}), raw[::-1,::-1])

    def test_threshold_configuration_validated(self):
        """正式门槛必须显式给出且区间不重叠，测试数值不部署到控制器。"""
        with self.assertRaises(ValueError):
            HoldingThresholds(0.9, 0.1)
        self.assertEqual(HoldingThresholds(0.1,0.9).upper, 0.9)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
