"""核验新增持物输入兼容9000次主模型，覆盖目标／步数／联合流等价、梯度隔离和输入时间布局。"""

import sys
import unittest
from pathlib import Path

import torch

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING/"src"))
from artifact_paths import historical_weight
from holding_conditioned_transformer import HoldingConditionedJointTransformer
from instruction import InstructionFeatures
from joint_transformer import GoalConditionedJointTransformer

BASELINE = historical_weight(LEARNING.parent/"wm-robot-lab/outputs/route-one/release-withdraw-seed7-20261125/best.pt")


class HoldingConditionedChecks(unittest.TestCase):
    """只做兼容与梯度测试；不训练主模型，也不选择门槛、损失权重或训练预算。"""

    @classmethod
    def setUpClass(cls):
        """加载原权重到原模型和新接口，冻结随机测试输入以便逐值比较。"""
        torch.manual_seed(7)
        checkpoint=torch.load(BASELINE,map_location="cpu",weights_only=False)
        config={**checkpoint["snapshot"]["config"]["model"],"text_width":384}
        cls.original=GoalConditionedJointTransformer(**config).eval()
        cls.original.load_state_dict(checkpoint["model"])
        cls.connected=HoldingConditionedJointTransformer(**config).eval()
        cls.connected.load_baseline_state(checkpoint["model"])
        cls.input={
            "visual":torch.randn(1,8,16,128),
            "robot_state":torch.randn(1,8,8),
            "executed_actions":torch.randn(1,7,7),
            "valid":torch.tensor([[0,0,1,1,1,1,1,1]],dtype=torch.bool),
            "instruction":InstructionFeatures(torch.randn(1,3,384),torch.ones(1,3,dtype=torch.bool)),
        }
        cls.holding=torch.stack((torch.rand(1,8),torch.randint(0,2,(1,8)).float()),dim=-1)

    def test_zero_projection_preserves_goal_and_steps(self):
        """新输入任意变化时，零初始化新增投影使历史、目标和步数输出与原9000模型逐值一致。"""
        with torch.inference_mode():
            before=self.original.encode_history(**self.input)
            after=self.connected.encode_history(**self.input,holding_history=self.holding)
            torch.testing.assert_close(before.tokens,after.tokens,rtol=0,atol=0)
            goal=self.original.predict_goal(before)
            torch.testing.assert_close(goal,self.connected.predict_goal(after),rtol=0,atol=0)
            torch.testing.assert_close(self.original.predict_steps(before,goal),self.connected.predict_steps(after,goal),
                                       rtol=0,atol=0)

    def test_joint_flow_compatibility(self):
        """动作和未来视觉的联合流输出也兼容原权重，不仅检查目标头。"""
        with torch.inference_mode():
            before=self.original.encode_history(**self.input)
            after=self.connected.encode_history(**self.input,holding_history=self.holding)
            values={"goal_features":self.original.predict_goal(before),"chunk_steps":torch.tensor([2]),
                    "future_visual_noisy":torch.randn(1,2,16,128),"future_actions_noisy":torch.randn(1,2,7),
                    "flow_time":torch.tensor([0.5])}
            first=self.original.predict_joint_velocity(before,**values)
            second=self.connected.predict_joint_velocity(after,**values)
            torch.testing.assert_close(first.visual,second.visual,rtol=0,atol=0)
            torch.testing.assert_close(first.actions,second.actions,rtol=0,atol=0)

    def test_only_768_parameters_added(self):
        """新增参数仅为2到256的权重与偏置，原每帧令牌数量保持18。"""
        self.assertEqual(sum(p.numel() for p in self.connected.parameters())-
                         sum(p.numel() for p in self.original.parameters()),768)
        with torch.inference_mode():
            history=self.connected.encode_history(**self.input,holding_history=self.holding)
        self.assertEqual(history.tokens.shape[1],8*18)

    def test_judge_gradient_detached(self):
        """主模型可学习新增投影，但动作目标损失不能反向修改持物分数提供方。"""
        self.connected.zero_grad(set_to_none=True)
        holding=self.holding.clone().requires_grad_(True)
        history=self.connected.encode_history(**self.input,holding_history=holding)
        self.connected.predict_goal(history).square().mean().backward()
        self.assertIsNone(holding.grad)
        self.assertGreater(float(self.connected.holding_projection.weight.grad.abs().sum()),0)
        self.connected.zero_grad(set_to_none=True)

    def test_invalid_holding_features_rejected(self):
        """错误长度、越界分数或非二值确定标记不能悄悄进入主模型。"""
        with self.assertRaises(ValueError):
            self.connected.encode_history(**self.input,holding_history=self.holding[:,:7])
        wrong=self.holding.clone();wrong[...,0]=2
        with self.assertRaises(ValueError):
            self.connected.encode_history(**self.input,holding_history=wrong)
        wrong=self.holding.clone();wrong[...,1]=0.5
        with self.assertRaises(ValueError):
            self.connected.encode_history(**self.input,holding_history=wrong)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
