"""修复离线补抓老师的物体位姿更新与真实持物门控；不训练、不读取未来模型预测。

几何目标来自同一成功示教的实际末端和碗位姿。所有速度、轻抬量取自参考示教，
持物、稳定和撤离使用已批准规则，不额外搜索抓取参数或自动重试。
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from recovery_teacher import demonstration_speed, interpolate_poses, pose_action, reference_goals
from route_one_subgoals import ReleaseCriteria

CRITERIA=ReleaseCriteria(3,.06,.003,.02,True)


class GraspNotConfirmed(RuntimeError):
    """当前试抓未确认拿稳，本次复验结束并保留记录，不进入空手搬运。"""


class HoldLostDuringTransport(RuntimeError):
    """合爪搬运时连续三帧无夹爪接触且尚未放盘，本次示教不能作为正确标签。"""


def object_relative_goal(reference_position,reference_rotation,reference_bowl_position,
                         reference_bowl_rotation,current_bowl_position,current_bowl_rotation):
    """保留示教中手相对碗的位置与朝向，把目标刚体变换到当前碗上。"""
    delta=current_bowl_rotation @ reference_bowl_rotation.T
    position=current_bowl_position+delta @ (reference_position-reference_bowl_position)
    return position,delta @ reference_rotation


def pose_span(positions):
    """按原3毫米判据计算最近观测中碗位置最大两两距离，不新增角度门槛。"""
    positions=np.asarray(positions,dtype=np.float64)
    if positions.ndim!=2 or positions.shape[1]!=3 or not np.isfinite(positions).all():
        raise ValueError("碗位置必须是有限三维观测。")
    return float(np.linalg.norm(positions[:,None]-positions[None,:],axis=-1).max())


def first_close_action(commands):
    """取成功示教第一次从开爪进入合爪的动作，接近锚点由真实事件给出。"""
    commands=np.asarray(commands)
    indices=np.flatnonzero((commands>0)&~np.r_[False,commands[:-1]>0])
    if not len(indices) or indices[0]==0:
        raise ValueError("参考示教必须先开爪接近，再有明确合爪事件。")
    return int(indices[0])


class TransportGuard:
    """进入搬运前要求真实持物标签1；明确失物后禁止继续合爪空手搬运。"""

    def __init__(self):
        """初始没有搬运许可，只有实际确认能打开许可。"""
        self.confirmed_at=None

    def enter(self,holding_label,control_step):
        """当前帧未确认持物就拒绝进入搬运，不能按参考时间提前放行。"""
        if holding_label!=1:
            raise GraspNotConfirmed("未出现原三帧稳定持物证据，禁止进入搬运。")
        self.confirmed_at=int(control_step)

    def check(self,holding_label,*,bowl_on_plate,gripper_command):
        """搬运中灰区继续保留证据；明确空手且未放盘时拒绝再发搬运动作。"""
        if self.confirmed_at is None:
            raise GraspNotConfirmed("尚未取得实际持物许可。")
        if holding_label==0 and gripper_command>0 and not bowl_on_plate:
            raise HoldLostDuringTransport("搬运时已连续三帧全夹爪无接触，停止本次老师示教。")


def execute_goal(recorder,position,rotation,grip,scaling,phase,source_index=-1):
    """执行可审计的绝对目标，目标只记录到audit，不进入模型观测。"""
    action=pose_action(recorder.states[-1],position,rotation,grip,scaling)
    recorder.set_next_goal(position,rotation)
    recorder.act(action,actor="teacher",phase=phase,source_index=source_index)


def static_connection(recorder,position,rotation,speed,scaling,phase):
    """按原成功示教速度连接一个静态安全目标，全程张爪。"""
    state=recorder.states[-1]
    points,rotations=interpolate_poses(state[:3],Rotation.from_rotvec(state[3:6]).as_matrix(),
                                      position,rotation,*speed)
    for point,orientation in zip(points,rotations):
        execute_goal(recorder,point,orientation,-1,scaling,phase)


def live_grasp_goal(recorder,reference,pose_cache,close):
    """接近每步重新读取当前碗位置和朝向，计算示教合爪前真实末端对应的目标。"""
    current_position,current_rotation=recorder.bowl_pose()
    return object_relative_goal(reference["states"][close,:3],
        Rotation.from_rotvec(reference["states"][close,3:6]).as_matrix(),
        pose_cache["bowl_positions"][close],
        Rotation.from_quat(pose_cache["bowl_quaternions_xyzw"][close]).as_matrix(),
        current_position,current_rotation)


def dynamic_connection(recorder,reference,pose_cache,close,speed,scaling):
    """接近途中持续更新物体目标；插值步数从当前距离与原示教速度计算。"""
    start=recorder.states[-1].copy()
    start_rotation=Rotation.from_rotvec(start[3:6]).as_matrix()
    target,rotation=live_grasp_goal(recorder,reference,pose_cache,close)
    points,_=interpolate_poses(start[:3],start_rotation,target,rotation,*speed)
    count=len(points)
    for index in range(count):
        target,rotation=live_grasp_goal(recorder,reference,pose_cache,close)
        fraction=(index+1)/count
        point=start[:3]+fraction*(target-start[:3])
        orientation=Slerp([0,1],Rotation.from_matrix(np.stack([start_rotation,rotation])))(fraction).as_matrix()
        execute_goal(recorder,point,orientation,-1,scaling,"按当前碗位姿接近")
    # 使用既有确认窗给末端追踪目标，期间仍每步刷新，不引入新的对准距离阈值。
    for _ in range(CRITERIA.confirmation_steps):
        target,rotation=live_grasp_goal(recorder,reference,pose_cache,close)
        execute_goal(recorder,target,rotation,-1,scaling,"合爪前刷新物体位姿")


def anchored_transport_goal(reference_goal,reference_rotation,reference_held_position,
                            reference_held_rotation,actual_held_position,actual_held_rotation,
                            plate_offset,weight):
    """从实际拿稳时末端接续搬运，并逐渐回到示教放盘姿态，避免轻抬后目标跳回。"""
    delta=actual_held_rotation @ reference_held_rotation.T
    carry=actual_held_position+delta @ (reference_goal-reference_held_position)
    place=reference_goal+plate_offset
    position=(1-weight)*carry+weight*place
    rotation=Slerp([0,1],Rotation.from_matrix(np.stack([delta@reference_rotation,reference_rotation])))(weight).as_matrix()
    return position,rotation


def run_reactive_teacher(recorder,reference,pose_cache,scaling,first_held,final_open,metadata):
    """重新定位试抓，真实确认后才搬运；未抓住时结束该例，不增加自动重试。"""
    handoff=len(recorder.actions)
    close=first_close_action(reference["actions"][:,6])
    if not close<first_held<final_open:
        raise ValueError("参考合爪、持物、松爪事件顺序错误。")
    positions,rotations=reference_goals(reference["states"],reference["actions"],scaling)
    speed=demonstration_speed(reference["states"],scaling)
    metadata.update(method="current_object_pose_and_actual_hold_gate",first_close_action=close,
                    first_held_frame=first_held,final_open_action=final_open,
                    max_grasp_attempts=1,translation_per_step_m=speed[0],rotation_per_step_rad=speed[1],
                    transport_entered=False,grasp_confirmed_at=None,transport_start_at=None,
                    pose_cache_reference="source_success_replay_verified",
                    reference_lift_m=float(reference["states"][first_held,2]-reference["states"][close,2]))
    position=recorder.states[-1][:3].copy()
    rotation=Rotation.from_rotvec(recorder.states[-1][3:6]).as_matrix()
    while abs(recorder.states[-1][6]-recorder.states[-1][7])<CRITERIA.open_width_m:
        execute_goal(recorder,position,rotation,-1,scaling,"打开空夹爪")
    high=position.copy()
    high[2]=max(float(np.max(reference["states"][:,2])),float(position[2]))
    static_connection(recorder,high,rotation,speed,scaling,"抬手避让")
    while pose_span(np.asarray(recorder.objects)[-CRITERIA.confirmation_steps:,0])>CRITERIA.stationary_bowl_m:
        execute_goal(recorder,high,rotation,-1,scaling,"等碗位置落稳")
    metadata["bowl_settled_at"]=len(recorder.actions)
    target,target_rotation=live_grasp_goal(recorder,reference,pose_cache,close)
    above=target.copy();above[2]=max(high[2],target[2])
    static_connection(recorder,above,target_rotation,speed,scaling,"移到当前抓取目标上方")
    dynamic_connection(recorder,reference,pose_cache,close,speed,scaling)
    bowl_position,bowl_rotation=recorder.bowl_pose()
    reference_bowl_position=pose_cache["bowl_positions"][close]
    reference_bowl_rotation=Rotation.from_quat(pose_cache["bowl_quaternions_xyzw"][close]).as_matrix()
    metadata.update(bowl_position_at_close=bowl_position.tolist(),bowl_rotation_at_close=bowl_rotation.tolist(),
                    close_control_step=len(recorder.actions))
    last_position,last_rotation=None,None
    for t in range(close,first_held):
        last_position,last_rotation=object_relative_goal(positions[t],rotations[t],
            reference_bowl_position,reference_bowl_rotation,bowl_position,bowl_rotation)
        execute_goal(recorder,last_position,last_rotation,int(reference["actions"][t,6]),scaling,
                     "重新合爪并按示教试抬",t)
    # 参考试抬后，若仍与桌面接触，沿重力反方向轻抬；幅度直接取该成功示教的实际抬升。
    label=int(recorder.holding_labels()["labels"][-1])
    if label<0:
        lift=max(0.,metadata["reference_lift_m"])
        probe=recorder.states[-1][:3].copy();probe[2]+=lift
        points,probe_rotations=interpolate_poses(recorder.states[-1][:3],last_rotation,probe,last_rotation,*speed)
        for point,orientation in zip(points,probe_rotations):
            execute_goal(recorder,point,orientation,1,scaling,"向上试抬确认真实持物")
            if int(recorder.holding_labels()["labels"][-1])==0:
                raise GraspNotConfirmed("试抬过程中明确空手，未进入搬运。")
        last_position,last_rotation=probe,last_rotation
    while True:
        label=int(recorder.holding_labels()["labels"][-1])
        if label==1:break
        if label==0:
            raise GraspNotConfirmed("合爪试抬后仍连续三帧无夹爪接触，未进入搬运。")
        execute_goal(recorder,last_position,last_rotation,1,scaling,"等待原三帧持物确认")
    guard=TransportGuard();guard.enter(label,len(recorder.actions))
    metadata.update(transport_entered=True,grasp_confirmed_at=guard.confirmed_at,
                    transport_start_at=len(recorder.actions))
    actual=recorder.states[-1].copy()
    actual_rotation=Rotation.from_rotvec(actual[3:6]).as_matrix()
    reference_held=reference["states"][first_held]
    reference_held_rotation=Rotation.from_rotvec(reference_held[3:6]).as_matrix()
    plate_index=recorder.keys.index("plate_1_pos")
    plate_offset=recorder.objects[-1][plate_index]-reference["objects"][first_held,plate_index]
    for t in range(first_held,len(reference["actions"])):
        grip=int(reference["actions"][t,6])
        if t<final_open:
            guard.check(int(recorder.holding_labels()["labels"][-1]),
                        bowl_on_plate=bool(recorder.success[-1]),gripper_command=grip)
        weight=float(np.clip((t-first_held)/(final_open-first_held),0,1))
        last_position,last_rotation=anchored_transport_goal(positions[t],rotations[t],
            reference_held[:3],reference_held_rotation,actual[:3],actual_rotation,plate_offset,weight)
        phase="真实持物后搬运放盘" if t<final_open else "实际松爪并撤离"
        execute_goal(recorder,last_position,last_rotation,grip,scaling,phase,t)
    metadata["post_reference_goal_hold_steps"]=0
    while True:
        execute_goal(recorder,last_position,last_rotation,-1,scaling,"追踪最终撤离目标并核验")
        metadata["post_reference_goal_hold_steps"]+=1
        events=[event for event in recorder.release_selection().events
                if event["open_action_index"]>=handoff and event["withdraw_frame"] is not None]
        if events and len(recorder.states)-1-events[-1]["withdraw_frame"]>=CRITERIA.confirmation_steps:
            break
