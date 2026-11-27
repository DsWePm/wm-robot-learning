"""核对完整任务验收接入真实闭环入口：环境放盘不截断、实际松爪撤离才结束、旧评估仍可复现。"""

import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import eval_route_one_closed_loop as evaluation
from eval_route_one_complete_tasks import write_json
from route_one_subgoals import ReleaseCriteria


class CompleteExecutionChecks(unittest.TestCase):
    """用确定轨迹驱动正式闭环函数，不运行训练或新的仿真样本。"""

    def setUp(self):
        """构造第5步环境放盘、第7步实际松爪、第12步确认撤离的合成观测。"""
        self.criteria = ReleaseCriteria(3, 0.06, 0.003, 0.02, True)
        self.states = np.zeros((17, 8), dtype=np.float64)
        self.states[:, 2] = 0.1
        self.states[5:, 6:8] = [0.04, -0.04]
        self.states[10:, 2] = 0.13
        self.objects = np.zeros((17, 5, 3), dtype=np.float64)
        self.objects[:, 0, 2] = 0.03
        self.objects[:, 2, 0] = 0.1
        self.support = np.arange(17) >= 5
        self.actions = np.zeros((16, 7), dtype=np.float64)
        self.actions[:4, 6] = 1
        self.actions[4:, 6] = -1

    def execute(self, criteria, *, carry_check="segment", plan_steps=None, observation_hook=None):
        """把合成环境和相机接口接到正式run_episode，返回完整执行记录。"""
        fixture = self

        class Environment:
            """仅保存当前合成帧号，实际动作由正式控制循环推进。"""

            def __init__(self):
                """从第0帧开始，不提前执行示教前缀。"""
                self.index = 0

        class Recorder:
            """保持正式记录器的观测与动作对齐约定。"""

            def __init__(self):
                """建立真实闭环函数使用的各项轨迹列表。"""
                self.state, self.obj, self.succ, self.act, self.img = [], [], [], [], []

            def add(self, env, observation, action=None):
                """按环境帧号记录合成传感器，执行后观测比动作多一帧。"""
                i = env.index
                self.state.append(fixture.states[i].copy())
                self.obj.append(fixture.objects[i].copy())
                self.succ.append(bool(fixture.support[i]))
                self.img.append(np.zeros((4, 4, 3), dtype=np.uint8))
                if action is not None:
                    self.act.append(np.asarray(action).copy())

            def arrays(self):
                """导出正式验收函数所需的状态、物体与环境标记。"""
                return np.asarray(self.state), np.asarray(self.obj), np.asarray(self.succ)

        class Runner:
            """提供确定动作，验证验收不会更改模型输入或中途重算规则。"""

            config = {"eval": {"control_steps_per_check": 8, "max_steps_per_episode": 16},
                      "labels": {"comparison_steps": 8, "confirmation_steps": 3, "carried_bowl_drift_m": 0.015}}

            def observe(self, images, states):
                """只接收相机与机械臂观测，不接收物体坐标或环境成功标记。"""
                return (torch.zeros((1, len(images), 16, 128)),
                        torch.as_tensor(np.asarray(states)[None], dtype=torch.float32),
                        np.zeros(len(images)))

            def plan(self, features, states, actions, instruction, generator):
                """返回预先固定的16步动作；验收结果不影响动作内容。"""
                chosen = fixture.actions[len(actions):]
                if plan_steps is not None:
                    chosen = chosen[:plan_steps]
                length = len(chosen)
                probabilities = np.zeros(33)
                probabilities[length - 1] = 1
                return evaluation.Plan(np.zeros((16, 128)), probabilities, length,
                                       chosen.copy(), np.zeros((length, 16, 128)))

        def reset(env, initial, layout_seed):
            """将环境恢复到同一第0帧。"""
            env.index = 0
            return {}

        def step(env, action):
            """执行一次控制，使正式闭环读到下一帧观测。"""
            env.index += 1
            return {}

        with patch.object(evaluation, "Recorder", Recorder), patch.object(evaluation, "step", step), \
                patch.object(evaluation.cl, "reset_to", reset), \
                patch.object(evaluation.cl, "obs_image", lambda obs: np.zeros((4, 4, 3), dtype=np.uint8)), \
                patch.object(evaluation.cl, "state_from_obs", lambda obs: fixture.states[0].copy()):
            return evaluation.run_episode(Environment(), None, 0, Runner(), None, None,
                                          lambda *_: None, completion_criteria=criteria, carry_check=carry_check,
                                          observation_hook=observation_hook)

    def test_observation_hook_sees_every_actual_step(self):
        """控制器每八步检查，但新增相机回调仍逐真实控制步收到同帧观测与此前实际动作。"""
        captured = []

        def capture(step, observation, previous_action):
            """保存回调时序并核验动作属于到达当前帧的上一控制步。"""
            captured.append(step)
            if step == 0:
                self.assertIsNone(previous_action)
            else:
                np.testing.assert_array_equal(previous_action, self.actions[step - 1])

        result = self.execute(self.criteria, observation_hook=capture)
        self.assertEqual(captured, list(range(len(result[0].act) + 1)))
        self.assertEqual(len(captured), 13)

    def test_continuous_check_accumulates_across_two_step_chunks(self):
        """连续两步短块仍能累计八步证据；旧分段检测在同样动作下始终无法凑够三帧。"""
        self.states[:, 2] = 0.1 + np.arange(17) * 0.006
        self.actions[:, 6] = 1
        old = self.execute(self.criteria, carry_check="segment", plan_steps=2)
        new = self.execute(self.criteria, carry_check="continuous", plan_steps=2)
        self.assertFalse(any(c["bowl_lagging"] for c in old[3]))
        alarms = [c for c in new[3] if c["decision"] == "camera_bowl_not_following"]
        self.assertTrue(alarms)
        self.assertEqual((alarms[0]["end_step"], alarms[0]["evidence_start_step"]), (8, 0))
        np.testing.assert_array_equal(old[0].act, new[0].act)

    def test_detected_failure_discards_remaining_chunk(self):
        """满八步后发现失跟，下一计划在第八步重算，旧块后八步不再直接执行。"""
        self.states[:, 2] = 0.1 + np.arange(17) * 0.006
        self.actions[:, 6] = 1
        result = self.execute(self.criteria, carry_check="continuous")
        self.assertEqual(result[2][0]["executed_steps"], 8)
        self.assertEqual(result[2][1]["start_step"], 8)
        self.assertEqual(result[2][1]["reason"], "camera_bowl_not_following")

    def test_opening_does_not_trigger_closed_grasp_alarm(self):
        """手上抬但正在开爪时，不满足原连续合爪判据，不能直接报该类失跟。"""
        self.states[:, 2] = 0.1 + np.arange(17) * 0.006
        check = evaluation.check_continuous_bowl_following(
            self.states, self.actions, np.zeros(17), 8, 8, 3, 0.015,
        )
        self.assertFalse(check["bowl_lagging"])

    def test_written_evidence_is_readable_json(self):
        """逐回合证据落盘后必须可读取，避免把字符串换行转义写到JSON正文末尾。"""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.json"
            write_json(path, {"成功": False, "步数": 12})
            self.assertEqual(json.loads(path.read_text()), {"成功": False, "步数": 12})

    def test_legacy_stops_at_environment_success(self):
        """不传新判据时，历史入口仍在第5步环境成功结束。"""
        result = self.execute(None)
        self.assertEqual((len(result[0].act), result[-1]), (5, "task_success"))

    def test_complete_mode_continues_until_withdrawal(self):
        """正式闭环跨过首次环境成功，保留真正松爪和撤离动作。"""
        result = self.execute(self.criteria)
        recorder, _, _, checks, _, outcome = result
        self.assertEqual((len(recorder.act), outcome), (12, "stable_withdrawal"))
        self.assertEqual(len(recorder.state), len(recorder.act) + 1)
        np.testing.assert_array_equal(recorder.act, self.actions[:12])
        self.assertEqual([row["end_step"] for row in checks], [8, 12])

    def test_command_without_actual_opening_is_not_complete(self):
        """只有开爪命令、指间距没有打开，执行到上限仍判未完成。"""
        self.states[:, 6:8] = 0
        result = self.execute(self.criteria)
        self.assertEqual((len(result[0].act), result[-1]), (16, "step_limit"))

    def test_later_bowl_motion_prevents_withdrawal_completion(self):
        """松爪后碗偏移超过已确认容差，不能把后来的抬手误报完整成功。"""
        self.objects[9:, 0, 0] += 0.01
        result = self.execute(self.criteria)
        self.assertEqual((len(result[0].act), result[-1]), (16, "step_limit"))

    def test_support_loss_prevents_completion(self):
        """放盘条件在松爪后丢失时，不允许宣布撤离完成。"""
        self.support[9:] = False
        result = self.execute(self.criteria)
        self.assertEqual((len(result[0].act), result[-1]), (16, "step_limit"))


if __name__ == "__main__":
    unittest.main()
