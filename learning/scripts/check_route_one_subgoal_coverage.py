"""检查完整示教的目标索引，防止环境成功后丢失松爪和撤手动作。

使用合成回放测试标签生成接口，不启动仿真或训练。
在项目环境运行：python ../learning/scripts/check_route_one_subgoal_coverage.py。
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))
from prepare_route_one_subgoals import replay_labels
from route_one_subgoals import SubgoalCriteria, select_subgoals


class CompleteDemonstrationCoverage(unittest.TestCase):
    """验证中间成功帧仍可分段，但监督必须延伸至真实回放末尾。"""

    def setUp(self):
        """读取现有选帧参数，为每个检查建立独立的临时回放目录。"""
        config = yaml.safe_load((LEARNING / "configs/route-one.yaml").read_text())
        self.criteria = SubgoalCriteria(**config["labels"])
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def write_replay(self, length, success_start):
        """写入包含先合爪后张开的合成序列，返回真实标签入口所需的元信息。"""
        folder = self.root / "34" / "ep0001"
        folder.mkdir(parents=True, exist_ok=True)
        states = np.zeros((length, 8), dtype=np.float64)
        objects = np.zeros((length, 2, 3), dtype=np.float64)
        objects[:, 1, 0] = 0.3
        actions = np.zeros((length - 1, 7), dtype=np.float64)
        actions[:, 6] = -1
        actions[1:13, 6] = 1
        success = np.arange(length) >= success_start
        np.savez(folder / "replay.npz", states=states, objects=objects, actions=actions,
                 success=success, obj_keys=np.array(["akita_black_bowl_1_pos", "plate_1_pos"]))
        record = {"task": "34", "episode": "1", "split": "train", "kind": "replay",
                  "name": "replay", "row": "0", "length": str(length)}
        return record, actions

    def test_success_does_not_cut_release_tail(self):
        """成功帧早于松爪时，后续每个动作仍有监督样本和执行后目标。"""
        record, actions = self.write_replay(length=20, success_start=10)
        rows = list(replay_labels(record, self.root, self.criteria, None))
        self.assertEqual({row["start_frame"] for row in rows}, set(range(len(actions))))
        self.assertEqual(max(row["goal_frame"] for row in rows), len(actions))
        after_success = [row for row in rows if row["start_frame"] >= 10]
        self.assertTrue(after_success)
        self.assertTrue(all("demonstration_end" in row["goal_reasons"] for row in after_success))
        self.assertTrue(any(actions[row["start_frame"], 6] < 0 for row in after_success))

    def test_midpoint_is_retained(self):
        """补齐尾段时，原有环境成功关键帧继续作为中间分段目标。"""
        record, _ = self.write_replay(length=20, success_start=10)
        rows = list(replay_labels(record, self.root, self.criteria, None))
        middle = next(row for row in rows if row["start_frame"] == 9)
        self.assertEqual(middle["goal_frame"], 10)
        self.assertIn("task_success", middle["goal_reasons"])

    def test_success_from_first_frame_keeps_actions(self):
        """起点已满足环境条件时，完整回放中的实际动作也不能全部消失。"""
        record, actions = self.write_replay(length=20, success_start=0)
        rows = list(replay_labels(record, self.root, self.criteria, None))
        self.assertEqual(len(rows), len(actions))
        self.assertEqual(max(row["goal_frame"] for row in rows), len(actions))

    def test_last_frame_goal_is_not_duplicated(self):
        """环境成功恰好在末帧时，只保留一个该帧目标并标明示教结束。"""
        zeros = np.zeros((20, 3))
        success = np.arange(20) == 19
        candidates = select_subgoals(zeros, zeros, zeros, success, self.criteria)
        frames = [candidate.frame for candidate in candidates]
        self.assertEqual(len(frames), len(set(frames)))
        self.assertEqual(frames[-1], 19)
        self.assertIn("demonstration_end", candidates[-1].reasons)

    def test_unsuccessful_replay_is_still_rejected(self):
        """完整覆盖不会放宽已批准清单对回放末帧成功的要求。"""
        zeros = np.zeros((20, 3))
        with self.assertRaises(ValueError):
            select_subgoals(zeros, zeros, zeros, np.zeros(20, dtype=bool), self.criteria)


if __name__ == "__main__":
    unittest.main()
