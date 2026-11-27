"""验证实际松爪与安全撤离关键点，防止命令、物体移动或短尾段伪造完成。

使用合成序列检查离线标帧与真实标签入口，不运行仿真或训练。
在项目环境运行：python ../learning/scripts/check_route_one_release_subgoals.py。
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))
from prepare_route_one_subgoals import load_release_criteria, replay_labels
from route_one_subgoals import (
    ReleaseCriteria, SubgoalCriteria, select_release_subgoals, merge_subgoal_candidates,
)


class ReleaseGoalChecks(unittest.TestCase):
    """检查开爪后真实观测与手撤离的证据，而不是只识别命令符号。"""

    def setUp(self):
        """读取用户确认参数，构造能分别完成两项技能的确定性数组。"""
        self.criteria = load_release_criteria(LEARNING / "configs/route-one-release-subgoals.yaml")
        self.hand = np.zeros((20, 3))
        self.hand[:, 2] = .05
        self.hand[10:, 2] = .08
        self.bowl = np.zeros((20, 3))
        self.plate = np.zeros((20, 3))
        self.success = np.ones(20, dtype=bool)
        self.width = np.full(20, .01)
        self.width[5:] = .07
        self.command = np.ones(19)
        self.command[4:] = -1

    def select(self):
        """把测试数组接到与真实标注相同的纯数值选择接口。"""
        return select_release_subgoals(
            self.hand, self.bowl, self.plate, self.success, self.width, self.command,
            self.criteria,
        )

    def frames_for(self, selection, reason):
        """从结果中读取某类技能的帧号，保持断言易读。"""
        return [point.frame for point in selection.candidates if reason in point.reasons]

    def test_separate_confirmed_targets(self):
        """三帧实际开度先确认松爪，再由手自身撤离确认第二个目标。"""
        chosen = self.select()
        self.assertEqual(self.frames_for(chosen, "gripper_released"), [7])
        self.assertEqual(self.frames_for(chosen, "stable_withdrawal"), [12])
        self.assertEqual(chosen.events[0]["unconfirmed_reasons"], [])

    def test_open_command_is_not_actual_opening(self):
        """虽然发出开爪命令，实际开度不足时两项技能都不能标完成。"""
        self.width[:] = .01
        chosen = self.select()
        self.assertEqual(chosen.candidates, ())
        self.assertIn("actual_opening_not_confirmed", chosen.events[0]["unconfirmed_reasons"])

    def test_unsupported_bowl_is_not_released_goal(self):
        """夹爪张开但碗没有盘内支撑证据，不把它标为有效放盘松爪。"""
        self.success[:] = False
        chosen = self.select()
        self.assertEqual(chosen.candidates, ())
        self.assertIn("plate_support_not_confirmed", chosen.events[0]["unconfirmed_reasons"])

    def test_bowl_motion_cannot_replace_hand_motion(self):
        """手未移动而物体位置改变时，手碗距离增加不能冒充撤手。"""
        self.hand[:, 2] = .05
        self.bowl[5:, 2] = -.03
        self.plate[5:, 2] = -.03
        chosen = self.select()
        self.assertEqual(self.frames_for(chosen, "gripper_released"), [7])
        self.assertEqual(self.frames_for(chosen, "stable_withdrawal"), [])

    def test_bowl_motion_after_release_blocks_withdrawal(self):
        """松爪确认后碗漂移超过已定容差时，不宣布稳定撤离。"""
        self.bowl[8:, 0] = .004
        chosen = self.select()
        self.assertEqual(self.frames_for(chosen, "stable_withdrawal"), [])
        self.assertIn("bowl_moved_after_release", chosen.events[0]["unconfirmed_reasons"])

    def test_lost_support_after_release_blocks_withdrawal(self):
        """松爪到撤手之间曾丢失盘内支撑，后面不能仅靠三帧恢复掩盖这次偏离。"""
        self.success[9] = False
        chosen = self.select()
        self.assertEqual(self.frames_for(chosen, "stable_withdrawal"), [])
        self.assertIn("plate_support_lost_after_release", chosen.events[0]["unconfirmed_reasons"])

    def test_reclose_ends_open_segment(self):
        """再次合爪之后的手移动，不归入前一次开爪段的撤离。"""
        self.command[9:] = 1
        chosen = self.select()
        self.assertEqual(self.frames_for(chosen, "gripper_released"), [7])
        self.assertEqual(self.frames_for(chosen, "stable_withdrawal"), [])

    def test_initial_opening_is_not_a_release(self):
        """任务开始时本来就张开的夹爪，不作为抓取之后的松爪技能。"""
        self.command[:] = -1
        self.assertEqual(self.select().events, ())

    def test_short_tail_does_not_invent_a_goal(self):
        """两帧开爪后观测不足以满足已定三帧确认，不伪造关键点。"""
        chosen = select_release_subgoals(
            self.hand[:7], self.bowl[:7], self.plate[:7], self.success[:7],
            self.width[:7], self.command[:6], self.criteria,
        )
        self.assertEqual(chosen.candidates, ())
        self.assertIn("not_enough_open_observations", chosen.events[0]["unconfirmed_reasons"])

    def test_simultaneous_skills_share_the_real_frame(self):
        """同帧完成两项技能时合并原因，避免重复帧或人为延迟目标。"""
        self.hand[5:, 2] = .08
        chosen = merge_subgoal_candidates(self.select().candidates)
        self.assertEqual(len(chosen), 1)
        self.assertEqual(chosen[0].frame, 7)
        self.assertEqual(set(chosen[0].reasons), {"gripper_released", "stable_withdrawal"})

    def test_later_bowl_motion_rejects_only_withdrawal(self):
        """后续已知碗又移动时撤销撤离完成，仍保留真实松爪目标。"""
        self.bowl[15:, 0] = .004
        chosen = self.select()
        self.assertEqual(self.frames_for(chosen, "gripper_released"), [7])
        self.assertEqual(self.frames_for(chosen, "stable_withdrawal"), [])
        self.assertEqual(chosen.events[0]["withdraw_candidate_frame"], 12)
        self.assertIn("later_bowl_moved", chosen.events[0]["unconfirmed_reasons"])

    def test_later_lost_support_rejects_withdrawal(self):
        """确认之后回放还会失去盘内支撑时，不标最终安全撤离。"""
        self.success[16] = False
        chosen = self.select()
        self.assertEqual(self.frames_for(chosen, "stable_withdrawal"), [])
        self.assertIn("later_plate_support_lost", chosen.events[0]["unconfirmed_reasons"])

    def test_tail_check_keeps_the_release_reference(self):
        """不能在撤离帧重置碗参考位置，把两段小漂移掩盖成始终稳定。"""
        self.bowl[10:, 0] = .002
        self.bowl[15:, 0] = .004
        chosen = self.select()
        self.assertEqual(self.frames_for(chosen, "stable_withdrawal"), [])
        event = chosen.events[0]
        self.assertLessEqual(event["later_bowl_drift_m"], .003)
        self.assertGreater(event["bowl_drift_from_release_through_end_m"], .003)

    def test_invalid_criteria_are_rejected(self):
        """数值必须合法，不能默默以不明确的确认窗生成标签。"""
        with self.assertRaises(ValueError):
            ReleaseCriteria(2.5, .06, .003, .02)
        with self.assertRaises(ValueError):
            ReleaseCriteria(3, float("nan"), .003, .02)

    def test_real_label_interface_keeps_every_action(self):
        """加入两个目标后，真实回放读取入口仍覆盖全部有效动作。"""
        base = SubgoalCriteria(**yaml.safe_load((LEARNING / "configs/route-one.yaml").read_text())["labels"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "34" / "ep0001"
            folder.mkdir(parents=True)
            states = np.zeros((20, 8))
            states[:, :3] = self.hand
            states[:, 6] = self.width / 2
            states[:, 7] = -self.width / 2
            objects = np.stack((self.bowl, self.plate), axis=1)
            actions = np.zeros((19, 7))
            actions[:, 6] = self.command
            np.savez(folder / "replay.npz", states=states, objects=objects, actions=actions,
                     success=self.success, obj_keys=np.array(["akita_black_bowl_1_pos", "plate_1_pos"]))
            record = {"task": "34", "episode": "1", "split": "train", "kind": "replay",
                      "name": "replay", "row": "0", "length": "20"}
            audit = []
            labels = list(replay_labels(
                record, root, base, None, release_criteria=self.criteria, release_audit=audit,
            ))
        self.assertEqual({row["start_frame"] for row in labels}, set(range(19)))
        self.assertEqual(max(row["goal_frame"] for row in labels), 19)
        self.assertIn("gripper_released", labels[0]["goal_reasons"])
        self.assertEqual(labels[7]["goal_frame"], 12)
        self.assertIn("stable_withdrawal", labels[7]["goal_reasons"])
        self.assertEqual(audit[0]["release_frames"], [7])
        self.assertEqual(audit[0]["withdraw_frames"], [12])


if __name__ == "__main__":
    unittest.main()
