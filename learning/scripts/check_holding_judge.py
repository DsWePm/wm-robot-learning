"""检查独立判断器的因果标签、掌部接触、动作对齐、补齐掩码、参数量及训练开发隔离。"""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))
from holding_data import HoldingDataset, HoldingEpisode, load_baseline, load_demo_episodes
from holding_judge import HoldingJudge, classify_scores
from holding_labels import causal_holding_labels
from holding_observation import HoldingObservation, prepare_holding_observation
from wm_data import Normalizer, WindowSampler


def synthetic_evidence(mode="bilateral", frames=6):
    """构造位置明确的接触片段，用于测试而不是额外训练数据。"""
    geometry = np.asarray(["bowl", "gripper0_left", "gripper0_right", "gripper0_hand_collision", "table"])
    partners = {"bilateral": [1, 2], "palm": [3], "none": [], "table": [1, 2, 4]}[mode]
    pairs = np.asarray([(0, p) for _ in range(frames) for p in partners], dtype=np.int64).reshape(-1, 2)
    evidence = {
        "geom_names": geometry, "states": np.zeros((frames, 8)),
        "target_minus_hand_m": np.tile([0, 0, -0.1], (frames, 1)),
        "contact_offsets": np.arange(frames + 1, dtype=np.int64) * len(partners),
        "target_contact_geom_pairs": pairs,
        "left_finger_contact": np.full(frames, 1 in partners),
        "right_finger_contact": np.full(frames, 2 in partners),
    }
    metadata = {"geometry_ids": {"target": [0], "left_finger": [1], "right_finger": [2]}}
    return evidence, metadata


class HoldingJudgeChecks(unittest.TestCase):
    """验证错误的物理解释和未来泄漏不会进入正式小判断器。"""

    def test_positive_and_negative_need_three_past_frames(self):
        """明确正负标签都须累积过去三帧，不能在接触第一帧提前宣布。"""
        for mode, target in (("bilateral", 1), ("none", 0)):
            evidence, metadata = synthetic_evidence(mode)
            self.assertEqual(causal_holding_labels(evidence, metadata)["labels"].tolist(), [-1, -1] + [target] * 4)

    def test_palm_contact_is_not_empty(self):
        """左右指垫没碰但掌部仍碰碗时，应保留灰区而不是误贴未持物。"""
        evidence, metadata = synthetic_evidence("palm")
        self.assertTrue((causal_holding_labels(evidence, metadata)["labels"] == -1).all())

    def test_supported_bowl_is_gray(self):
        """双指触碰仍有桌面支撑时不强贴持物正例。"""
        evidence, metadata = synthetic_evidence("table")
        self.assertTrue((causal_holding_labels(evidence, metadata)["labels"] == -1).all())

    def test_rotation_preserves_hand_local_relative_position(self):
        """手和碗一同转动但局部相对位置不变，不应被误判为三毫米滑动。"""
        evidence, metadata = synthetic_evidence()
        rotations = np.zeros((6, 3)); rotations[:, 0] = np.arange(6) * 0.2
        evidence["states"][:, 3:6] = rotations
        evidence["target_minus_hand_m"] = Rotation.from_rotvec(rotations).apply(evidence["target_minus_hand_m"])
        self.assertTrue((causal_holding_labels(evidence, metadata)["labels"][2:] == 1).all())

    def test_slip_is_gray(self):
        """超过三毫米的手局部相对变化即使有双指接触也不计正例损失。"""
        evidence, metadata = synthetic_evidence()
        evidence["target_minus_hand_m"][2:, 0] = 0.01
        self.assertEqual(causal_holding_labels(evidence, metadata)["labels"][2], -1)

    def test_label_does_not_see_future(self):
        """改变未来接触和位置，当前与过去的标签必须保持完全相同。"""
        evidence, metadata = synthetic_evidence()
        before = causal_holding_labels(evidence, metadata)
        evidence["target_minus_hand_m"][4:] += 100
        evidence["left_finger_contact"][4:] = False
        after = causal_holding_labels(evidence, metadata)
        np.testing.assert_array_equal(before["labels"][:4], after["labels"][:4])

    def test_model_parameters(self):
        """包括偏置的参数总量须与用户确认的120289一致。"""
        self.assertEqual(sum(p.numel() for p in HoldingJudge().parameters()), 120289)

    def test_previous_action_alignment(self):
        """每帧拼接上一条已经执行的动作，最早帧不伪造上一动作。"""
        model = HoldingJudge().eval()
        actions = torch.arange(49, dtype=torch.float32).reshape(1, 7, 7)
        obs = HoldingObservation(torch.zeros(1, 8, 16, 128), torch.zeros(1, 8, 8),
                                 actions, torch.ones(1, 8, dtype=torch.bool))
        aligned = model.aligned_inputs(obs)
        torch.testing.assert_close(aligned[:, 0, 520:528], torch.zeros(1, 8))
        torch.testing.assert_close(aligned[:, 1:, 520:527], actions)
        self.assertTrue(aligned[:, 1:, 527].all())

    def test_padding_does_not_update_memory(self):
        """无效帧即使填极大数也不应影响有效三帧的输出。"""
        model = HoldingJudge().eval()
        obs = HoldingObservation(torch.randn(1, 8, 16, 128), torch.randn(1, 8, 8),
                                 torch.randn(1, 7, 7), torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1]], dtype=torch.bool))
        changed = HoldingObservation(obs.visual_history.clone(), obs.robot_history.clone(),
                                     obs.executed_actions.clone(), obs.history_valid)
        changed.visual_history[:, :5] = 100
        changed.robot_history[:, :5] = 100
        changed.executed_actions[:, :5] = 100
        torch.testing.assert_close(model(obs), model(changed))

    def test_explicit_thresholds(self):
        """拒判门槛必须由调用者给出，分数中间区域可明确表示不确定。"""
        self.assertEqual([v.value for v in classify_scores([0.05, 0.5, 0.95], lower=0.1, upper=0.9)],
                         ["not_held", "insufficient_evidence", "held"])


class ActualDataChecks(unittest.TestCase):
    """核对原53条示教的真实输入与现有窗口实现完全一致。"""

    @classmethod
    def setUpClass(cls):
        """一次加载已批准缓存，整个测试过程不更新任何网络。"""
        cls.config = yaml.safe_load((LEARNING / "configs/holding-judge.yaml").read_text())
        cls.normalizer = load_baseline(cls.config)
        cls.episodes = load_demo_episodes(cls.config)

    def test_split_and_full_observations(self):
        """所有原观测保留，整条示教不跨训练与开发分区。"""
        train = {(e.metadata["task"], e.metadata["episode"]) for e in self.episodes["train"]}
        val = {(e.metadata["task"], e.metadata["episode"]) for e in self.episodes["val"]}
        self.assertFalse(train & val)
        self.assertEqual((len(train), len(val)), (43, 10))
        self.assertEqual(sum(len(e.labels) for v in self.episodes.values() for e in v), 5868)

    def test_existing_window_matches(self):
        """起始补齐、完整历史和末帧输入均与现有主模型公共窗口标准化逐值相同。"""
        episode = self.episodes["train"][0]
        dataset = HoldingDataset([episode], self.normalizer, "cpu")
        n = len(episode.labels)
        source = {"feats": episode.features, "states": episode.states,
                  "actions": np.concatenate((episode.actions, np.full((1, 7), np.nan, dtype=episode.actions.dtype)))}
        sequence = {"rows": np.arange(n), "intent": np.ones(n, bool), "task": 0, "branch_t": None}
        sampler = WindowSampler(source, [sequence], self.normalizer, T=8, H=8, dev="cpu")
        frames = [0, 2, 7, n - 1]
        sampler.windows = np.asarray([[0, t - 7] for t in frames])
        reference = sampler.batch(np.arange(4))
        obs = dataset.observation(frames)
        for actual, expected in [
            (obs.visual_history, reference["feats"]), (obs.robot_history, reference["states"]),
            (obs.executed_actions, reference["actions"][:, :7]),
            (obs.history_valid, reference["rows"] >= 0),
        ]:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_future_action_not_in_input(self):
        """改掉当前帧之后的所有动作，不允许改变当前判断输入。"""
        episode = copy.deepcopy(self.episodes["train"][0])
        dataset = HoldingDataset([episode], self.normalizer, "cpu")
        before = dataset.observation([9])
        dataset.actions[9:] = 1234
        after = dataset.observation([9])
        for first, second in zip(before, after):
            torch.testing.assert_close(first, second, rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
