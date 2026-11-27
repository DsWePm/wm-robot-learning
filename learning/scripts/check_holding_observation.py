"""核对独立持物观测接口隔离未来与真值输入，并确保复用视觉和主模型保持冻结。"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from holding_observation import prepare_holding_observation, freeze_reused_models


class HoldingObservationChecks(unittest.TestCase):
    """验证输入边界和梯度隔离，不选择真实判断器架构或运行训练。"""

    def setUp(self):
        """构造现有接口尺寸的合成历史，仅用于代码检查。"""
        self.batch = {
            "history_features": torch.zeros(1, 8, 16, 128, requires_grad=True),
            "history_states": torch.zeros(1, 8, 8, requires_grad=True),
            "history_actions": torch.zeros(1, 7, 7, requires_grad=True),
            "history_mask": torch.ones(1, 8, dtype=torch.bool),
        }

    def test_observation_is_detached(self):
        """复用特征与状态不向已有模型反传梯度。"""
        observation = prepare_holding_observation(**self.batch)
        self.assertTrue(all(not value.requires_grad for value in observation))
        self.assertEqual(observation.visual_history.shape, (1, 8, 16, 128))

    def test_privileged_or_future_inputs_are_rejected(self):
        """严格命名接口拒绝物体坐标与未来目标，防止与离线标签混淆。"""
        for key in ("objects", "success", "goal_features", "future_actions"):
            with self.assertRaises(TypeError):
                prepare_holding_observation(**self.batch, **{key: torch.zeros(1)})

    def test_bad_alignment_is_rejected(self):
        """过去动作数与八帧历史不对齐时不能静默补答案。"""
        self.batch["history_actions"] = torch.zeros(1, 8, 7)
        with self.assertRaises(ValueError):
            prepare_holding_observation(**self.batch)

    def test_current_observation_must_exist(self):
        """缺失当前帧时拒绝预测，后续不能误报仍拿着。"""
        self.batch["history_mask"][:, -1] = False
        with self.assertRaises(ValueError):
            prepare_holding_observation(**self.batch)

    def test_freeze_protection(self):
        """冻结保护关闭复用模块的训练模式与参数梯度，不执行优化。"""
        fixture = torch.nn.Linear(2, 2)
        freeze_reused_models(fixture)
        self.assertFalse(fixture.training)
        self.assertTrue(all(not p.requires_grad for p in fixture.parameters()))


if __name__ == "__main__":
    unittest.main()
