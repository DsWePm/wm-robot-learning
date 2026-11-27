"""核对补抓老师的位姿缩放、原生旋转约定、时间对齐及错误动作屏蔽；不运行仿真或训练。"""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recovery_teacher import (OscScaling, reference_goals, pose_action, transplanted_goals,
                              supervision_mask, learner_arrays, interpolate_poses)


class TeacherChecks(unittest.TestCase):
    """保护会影响实际动作和训练数据泄漏的接口约定。"""

    def setUp(self):
        """使用当前原生OSC的对称范围，不改变仿真参数。"""
        self.scaling = OscScaling(-np.ones(6), np.ones(6), -np.array([.05]*3+[.5]*3),
                                  np.array([.05]*3+[.5]*3))

    def test_native_roundtrip_and_clip(self):
        """反解与原生缩放互逆，过大的目标仍限制在原输入界内。"""
        command = np.array([.4,-.1,.5,-.2,.6,.1])
        np.testing.assert_allclose(self.scaling.normalized_delta(self.scaling.physical_delta(command)), command)
        self.assertTrue(np.all(abs(self.scaling.normalized_delta(np.full(6,100.))) <= 1))

    def test_goal_rotation_is_world_left_multiplication(self):
        """非零旋转左乘当前姿态，零旋转保留前一目标而不是执行后姿态。"""
        states = np.zeros((3,8)); states[0,3:6] = [.3,0,0]; states[1,3:6] = [.1,.2,.3]
        actions = np.zeros((2,7)); actions[0,5]=.4
        _, rotations = reference_goals(states,actions,self.scaling)
        expected = Rotation.from_rotvec([0,0,.2]).as_matrix() @ Rotation.from_rotvec([.3,0,0]).as_matrix()
        np.testing.assert_allclose(rotations[0],expected)
        np.testing.assert_array_equal(rotations[1],rotations[0])

    def test_pose_action_returns_native_increment(self):
        """当前姿态下的绝对目标可还原成同一六维增量，末端保持时没有平移积累。"""
        state=np.zeros(8);state[3:6]=[.1,.2,.3]
        delta=np.array([.01,-.02,.005,.03,-.01,.04])
        goalrot=Rotation.from_rotvec(delta[3:]).as_matrix() @ Rotation.from_rotvec(state[3:6]).as_matrix()
        command=pose_action(state,delta[:3],goalrot,1,self.scaling)
        np.testing.assert_allclose(self.scaling.physical_delta(command[:6]),delta,atol=1e-15)
        command=pose_action(state,state[:3],Rotation.from_rotvec(state[3:6]).as_matrix(),-1,self.scaling)
        np.testing.assert_allclose(command[:6],0,atol=1e-15)

    def test_transplant_endpoints_and_alignment(self):
        """拿起前使用碗偏移，最终松爪时完整换到盘偏移，动作长度不改变。"""
        positions=np.zeros((8,3))
        result=transplanted_goals(positions,[1,0,0],[0,2,0],2,6)
        np.testing.assert_array_equal(result[:3],np.tile([1,0,0],(3,1)))
        np.testing.assert_array_equal(result[6:],np.tile([0,2,0],(2,1)))
        np.testing.assert_allclose(result[4],[.5,1,0])

    def test_failed_prefix_and_rejected_episode_never_supervised(self):
        """通过样片也不监督历史；未通过样片连老师动作也不监督。"""
        actors=["historical_context","historical_context","teacher","teacher"]
        np.testing.assert_array_equal(supervision_mask(actors,True),[False,False,True,True])
        self.assertFalse(supervision_mask(actors,False).any())

    def test_learner_whitelist_and_time_alignment(self):
        """输出只含两个相机、机械臂、动作和掩码，动作不能与末帧错配。"""
        images=np.zeros((3,256,256,3),np.uint8)
        data=learner_arrays(images,images,np.zeros((3,8)),np.zeros((2,7)),np.array([False,True]))
        self.assertEqual(set(data),{"images","wrist_images","states","actions","action_supervision_mask"})
        with self.assertRaises(ValueError):
            learner_arrays(images,images,np.zeros((3,8)),np.zeros((3,7)),np.ones(3,bool))

    def test_connection_includes_endpoint_not_start(self):
        """连接段按示教速度插值，首帧确实向目标移动，末帧到目标。"""
        rot=np.eye(3)
        positions,rotations=interpolate_poses(np.zeros(3),rot,np.array([.03,0,0]),rot,.01,.1)
        self.assertEqual(len(positions),3)
        np.testing.assert_allclose(positions[0],[.01,0,0])
        np.testing.assert_allclose(positions[-1],[.03,0,0])
        np.testing.assert_allclose(rotations[-1],rot)


class ReactiveTeacherChecks(unittest.TestCase):
    """核对旧空手搬运症状、物体相对目标和新持物门控。"""

    def test_old_saved_failures_expose_transport_without_hold(self):
        """原三例在没有拿稳证据时进入过搬运，这正是修复要阻断的调用位置。"""
        import json
        root=Path(__file__).resolve().parents[2]
        summary=json.loads((root/"wm-robot-lab/outputs/recovery-teacher/expansion-20261127/summary.json").read_text())
        cases=[row for row in summary["records"] if row["failure_type"]=="held_lost_while_close_command"]
        self.assertEqual(len(cases),3)
        for row in cases:
            with np.load(Path(row["data_directory"])/"audit.npz",allow_pickle=False) as audit:
                starts=np.flatnonzero(audit["action_phase"]=="搬运并放盘")
                self.assertGreater(len(starts),0)
                self.assertNotEqual(int(audit["holding_labels"][starts[0]]),1)

    def test_guard_requires_confirmed_actual_hold(self):
        """空手和证据不足都不能取得搬运许可，不能靠参考时间放行。"""
        from reactive_recovery_teacher import TransportGuard,GraspNotConfirmed
        for label in (0,-1):
            guard=TransportGuard()
            with self.assertRaises(GraspNotConfirmed):guard.enter(label,120)
            self.assertIsNone(guard.confirmed_at)
        guard=TransportGuard();guard.enter(1,120)
        self.assertEqual(guard.confirmed_at,120)

    def test_guard_blocks_empty_closed_transport_but_allows_release(self):
        """确认持物后再丢失也应阻断搬运；已放盘或开爪后的空手属于正常释放。"""
        from reactive_recovery_teacher import TransportGuard,HoldLostDuringTransport
        guard=TransportGuard();guard.enter(1,120)
        with self.assertRaises(HoldLostDuringTransport):
            guard.check(0,bowl_on_plate=False,gripper_command=1)
        guard.check(0,bowl_on_plate=True,gripper_command=1)
        guard.check(0,bowl_on_plate=False,gripper_command=-1)
        guard.check(-1,bowl_on_plate=False,gripper_command=1)

    def test_relative_grasp_geometry_survives_object_rotation(self):
        """碗的位置和朝向改变后，手相对碗的抓取几何仍与参考一致。"""
        from reactive_recovery_teacher import object_relative_goal
        old_b=np.array([-.06,.2,.9]);new_b=np.array([-.03,.18,.91])
        old_r=Rotation.from_rotvec([.1,.2,.3]).as_matrix()
        new_r=Rotation.from_rotvec([.4,-.2,.5]).as_matrix()
        hand=np.array([-.08,.13,.93]);hand_r=Rotation.from_rotvec([3.,.1,0]).as_matrix()
        goal,rotation=object_relative_goal(hand,hand_r,old_b,old_r,new_b,new_r)
        np.testing.assert_allclose(new_r.T@(goal-new_b),old_r.T@(hand-old_b),atol=1e-14)
        np.testing.assert_allclose(new_r.T@rotation,old_r.T@hand_r,atol=1e-14)

    def test_transport_handoff_keeps_actual_held_pose(self):
        """轻抬后搬运从真实拿稳位姿接续，末端不能突然跳回较低参考高度。"""
        from reactive_recovery_teacher import anchored_transport_goal
        ref=np.array([-.07,.12,.97]);actual=ref+np.array([.01,0,.04])
        ref_r=np.eye(3);actual_r=Rotation.from_rotvec([.3,0,0]).as_matrix();offset=np.array([.02,.01,0])
        goal,rot=anchored_transport_goal(ref,ref_r,ref,ref_r,actual,actual_r,offset,0.)
        np.testing.assert_allclose(goal,actual)
        np.testing.assert_allclose(rot,actual_r)
        goal,rot=anchored_transport_goal(ref,ref_r,ref,ref_r,actual,actual_r,offset,1.)
        np.testing.assert_allclose(goal,ref+offset)
        np.testing.assert_allclose(rot,ref_r,atol=1e-14)

    def test_live_goal_reads_latest_pose_on_each_call(self):
        """第二次读取更新后的碗位置会改变目标，而不是复用接管时缓存。"""
        from reactive_recovery_teacher import live_grasp_goal
        class Recorder:
            """只为接口检查提供可更新的当前物体位姿。"""
            def __init__(self):
                """初始化一个当前物体位置，不执行仿真。"""
                self.position=np.array([0.,0.,1.])
                self.states=[np.zeros(8)]
            def bowl_pose(self):
                """返回最新位置和单位姿态。"""
                return self.position.copy(),np.eye(3)
        recorder=Recorder();reference={"states":np.zeros((2,8))}
        cache={"bowl_positions":np.zeros((2,3)),"bowl_quaternions_xyzw":np.tile([0,0,0,1.],(2,1))}
        before,_=live_grasp_goal(recorder,reference,cache,1);recorder.position[0]=.02
        after,_=live_grasp_goal(recorder,reference,cache,1)
        np.testing.assert_allclose(after-before,[.02,0,0])


if __name__ == "__main__":
    unittest.main()
