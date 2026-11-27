"""核验联合主模型新增持物历史与原目标／动作窗口对齐，验证标签范围不变和未来分数不泄漏。"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

LEARNING=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LEARNING/"src"))
from holding_joint_data import connect_holding_predictions
from train_route_one import load_samplers
from finetune_route_one_holding import require_approval


class HoldingJointDataChecks(unittest.TestCase):
    """只检查数据与开训保护，不执行优化器更新或自动关机。"""

    @classmethod
    def setUpClass(cls):
        """加载原主模型采样器与冻结判断器分数，构造可比较的原／新批次。"""
        cls.config=yaml.safe_load((LEARNING/"configs/route-one-holding-finetune.proposal.yaml").read_text())
        cls.original_train,cls.original_val,cls.norm,_=load_samplers(
            Path(cls.config["data"]["subgoals"]),"cpu")
        cls.train,cls.val,cls.snapshot=connect_holding_predictions(
            cls.original_train,cls.original_val,normalizer=cls.norm,
            holding_checkpoint=cls.config["holding"]["checkpoint"],lower=0.1,upper=0.9)

    def test_original_data_unchanged(self):
        """训练／开发数量与全部原批次字段保持逐值相同，不偷偷改变目标或动作监督。"""
        self.assertEqual((len(self.train),len(self.val)),(4627,1188))
        ids=np.asarray([0,7,100,len(self.train)-1])
        old=self.original_train.batch(ids)
        new=self.train.batch(ids)
        self.assertEqual(set(new)-set(old),{"holding_history"})
        for key,value in old.items():
            torch.testing.assert_close(value,new[key],rtol=0,atol=0)

    def test_history_padding_and_certainty(self):
        """持物历史补齐与相机掩码一致，确定标记严格对应调用者提供的0.1／0.9示例门槛。"""
        batch=self.train.batch(np.asarray([0,7,30]))
        holding=batch["holding_history"]
        self.assertEqual(tuple(holding.shape),(3,8,2))
        self.assertFalse(holding[~batch["history_mask"]].any())
        p,c=holding[...,0],holding[...,1]
        expected=((p<=0.1)|(p>=0.9)).float()*batch["history_mask"]
        torch.testing.assert_close(c,expected,rtol=0,atol=0)

    def test_future_score_not_read(self):
        """改变当前窗口之后的分数，当前八帧持物输入必须完全不变。"""
        position=next(i for i,(sequence,start) in enumerate(self.train.windows)
                      if start>=0 and start+8<len(self.train.seqs[sequence]["rows"]))
        ids=np.asarray([position])
        before=self.train.batch(ids)["holding_history"].clone()
        sequence,start=self.train.windows[position]
        future_row=self.train.seqs[sequence]["rows"][start+8]
        old=self.train.observations[future_row].clone()
        self.train.observations[future_row]=torch.tensor([0.55,0.0])
        after=self.train.batch(ids)["holding_history"]
        torch.testing.assert_close(before,after,rtol=0,atol=0)
        self.train.observations[future_row]=old

    def test_pending_recipe_cannot_start_training(self):
        """待确认配置即使代码与数据都已备齐，也不能误触发正式开训。"""
        pending={**self.config,"approval":{"status":"pending_user_decisions","data":None,
                 "holding_condition":None,"training_recipe":None}}
        with self.assertRaises(ValueError):
            require_approval(pending)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
