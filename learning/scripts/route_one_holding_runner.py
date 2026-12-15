"""把冻结腕部持物判断与新增持物输入的联合主模型接进现有闭环，保留原控制与完整松爪撤离规则。"""

from collections import deque
from pathlib import Path
import sys

import numpy as np
import torch

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))

import closed_loop as cl
from holding_conditioned_transformer import HoldingConditionedJointTransformer
from holding_runtime import HoldingThresholds, WristHoldingRuntime, wrist_image_from_observation
from route_one_flow import sample_joint_flow
from route_one_subgoals import HISTORY_FRAMES, MAX_CHUNK_STEPS
from eval_route_one_closed_loop import EpisodeStart, Plan, RouteOneRunner, padded_history, run_episode


def make_holding_env(task, size=256):
    """创建同时提供固定与腕部RGB的原LIBERO任务；控制器、初始状态与步频保持原配置。"""
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    suite = benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
    sid = cl.SUITE_ID[task]
    if suite.get_task(sid).name != cl.TASK_NAME[task]:
        raise ValueError("任务身份与既有配置不一致。")
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(sid),
                            camera_heights=size, camera_widths=size,
                            camera_names=["agentview", "robot0_eye_in_hand"])
    env.seed(0)
    env.reset()
    env.env.horizon = 100000
    return env, suite.get_task_init_states(sid)


class RouteOneHoldingRunner(RouteOneRunner):
    """两个视角共用冻结编码器：双视角模型另将腕部特征直接传给主干，旧模型只接收持物分数。"""

    def __init__(self, checkpoint, instruction_width, device, over_32="cap"):
        """加载接入版主权重及冻结腕部best，沿用原标准化、采样和控制设置。"""
        if checkpoint["snapshot"].get("architecture")!="holding_conditioned_joint_transformer":
            raise ValueError("请提供持物接入版主模型，不能把旧基线冒充新模型。")
        core={**checkpoint,"model":{key:value for key,value in checkpoint["model"].items()
                                   if not key.startswith("holding_projection.")}}
        super().__init__(core,instruction_width,device,over_32)
        self.model=HoldingConditionedJointTransformer(
            **self.config["model"],text_width=instruction_width).to(device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval().requires_grad_(False)
        settings=self.config["holding"]
        self.holding=WristHoldingRuntime(settings["checkpoint"],self.observer,
                        thresholds=HoldingThresholds(settings["lower"],settings["upper"]))
        self.holding_history=deque(maxlen=HISTORY_FRAMES)
        self.holding_log=[]

    def reset_holding(self):
        """新回合清空真实持物历史与审计日志，保留共享编码器和所有权重。"""
        self.holding.reset()
        self.holding_history.clear()
        self.holding_log.clear()

    def accept_actual_observation(self, control_step, observation, previous_action):
        """每个真实控制步追加腕部画面与机械臂，生成同一帧持物分数供下一次主模型重算。"""
        self.holding.append(control_step=control_step,wrist_image=wrist_image_from_observation(observation),
                            robot_state=cl.state_from_obs(observation),previous_action=previous_action)
        self.record_holding_estimate(control_step)

    def record_holding_estimate(self, control_step):
        """从已追加的因果腕部历史计算当前分数；只向主模型提供概率与是否确定。"""
        estimate=self.holding.estimate()
        certain=estimate.state.value!="insufficient_evidence"
        self.holding_history.append((estimate.probability,float(certain)))
        self.holding_log.append({"control_step":control_step,"probability":estimate.probability,
                                 "threshold_confident":certain,"state":estimate.state.value,
                                 "observed_frames":estimate.observed_frames})

    def prime_holding_history(self, history):
        """用接管前完整真实历史初始化最近八个持物分数；每个分数仍只看其当时及之前七帧。"""
        validate_recovery_history(history)
        self.reset_holding()
        frames=len(history["states"])
        for step in range(frames):
            self.holding.append(control_step=step,wrist_image=history["wrist_images"][step],
                                robot_state=history["states"][step],
                                previous_action=history["actions"][step-1] if step else None)
            if step>=max(0,frames-HISTORY_FRAMES):
                self.record_holding_estimate(step)
        return frames-1

    @torch.inference_mode()
    def plan(self, features, states, actions, instruction, generator):
        """把真实八帧持物分数与原历史一起送入主模型，目标／步数／联合流的生成流程保持原样。"""
        images,robot,previous_actions,valid=padded_history(features,states,actions,self.observer.nt)
        count=len(self.holding_history)
        if int(valid.sum())!=count:
            raise ValueError("持物观测与主模型当前历史没有对齐。")
        if self.model.dual_view:
            # 复用判断器已经编码过的同一帧，不能另取下一帧或用固定画面代替腕部。
            wrist = self.holding.observation()
            if (not torch.equal(wrist.history_valid, valid)
                    or not torch.allclose(wrist.robot_history, robot, atol=1e-6, rtol=1e-5)):
                raise ValueError("固定与腕部观测没有按同一段真实机械臂历史对齐。")
            images = torch.cat((images, wrist.visual_history), dim=2)
        holding=states.new_zeros((1,HISTORY_FRAMES,2))
        holding[0,-count:]=torch.as_tensor(list(self.holding_history),device=self.device,dtype=torch.float32)
        with torch.autocast("cuda",dtype=torch.float16,enabled=self.device=="cuda"):
            history=self.model.encode_history(visual=images,robot_state=robot,executed_actions=previous_actions,
                                             valid=valid,instruction=instruction,holding_history=holding)
            goal=self.model.predict_goal(history)
            logits=self.model.predict_steps(history,goal).float()[0]
            probabilities=logits.softmax(dim=0).cpu().numpy()
            goal_array=goal[0].float().cpu().numpy()
            if not (np.isfinite(probabilities).all() and np.isfinite(goal_array).all()):
                raise FloatingPointError("目标或步数预测非有限。")
            estimate=int(probabilities.argmax())+1
            if estimate>MAX_CHUNK_STEPS and self.over_32=="stop":
                return Plan(goal_array,probabilities,estimate,None,None)
            chunk_steps=min(estimate,MAX_CHUNK_STEPS)
            generated=sample_joint_flow(self.model,history,goal_features=goal,
                chunk_steps=torch.tensor([chunk_steps],device=self.device),
                iterations=self.config["eval"]["flow_iterations"],generator=generator)
        raw=generated.actions[0].float().cpu().numpy()
        actions=np.clip(raw*self.norm.a_std+self.norm.a_mean,-1.0,1.0)
        actions[:,6]=np.where(raw[:,6]>0,1.0,-1.0)
        visual=generated.visual[0].float().cpu().numpy()
        if not (np.isfinite(actions).all() and np.isfinite(visual).all()):
            raise FloatingPointError("联合生成输出非有限。")
        return Plan(goal_array,probabilities,estimate,actions,visual)


def run_holding_episode(env, initial, layout_seed, runner, instruction, generator, on_check, *,
                        completion_criteria, carry_check="segment"):
    """通过原闭环的真实观测回调接入小判断器，不新增空手即终止或手工重抓规则。"""
    runner.reset_holding()
    return run_episode(env,initial,layout_seed,runner,instruction,generator,on_check,
                       completion_criteria=completion_criteria,carry_check=carry_check,
                       observation_hook=runner.accept_actual_observation)


def validate_recovery_history(history):
    """恢复接口只接受真实双相机、八维状态和已执行七维动作；拒绝真值或监督字段混入。"""
    if set(history)!={"images","wrist_images","states","actions"}:
        raise ValueError("恢复历史只允许两路RGB、实际机械臂状态与已执行动作。")
    frames=len(history["states"])
    if frames<1 or history["states"].shape!=(frames,8) or history["actions"].shape!=(frames-1,7):
        raise ValueError("恢复历史必须满足动作数=观测数-1，且状态8维／动作7维。")
    if not np.isfinite(history["states"]).all() or not np.isfinite(history["actions"]).all():
        raise ValueError("恢复历史含非有限观测或动作。")
    for name in ("images","wrist_images"):
        if history[name].shape!=(frames,256,256,3) or history[name].dtype!=np.uint8:
            raise ValueError("恢复相机历史必须为原256×256 RGB逐步连续观测。")


def prepare_holding_recovery_start(runner, observation, history, instruction, generator):
    """核对现场末帧、初始化真实持物历史，再从相同失败现场计算首个计划，不执行动作。"""
    validate_recovery_history(history)
    if not np.array_equal(cl.state_from_obs(observation),history["states"][-1]):
        raise ValueError("当前仿真机械臂与保存的接管状态不一致。")
    # 调用方须逐物理帧重放核对。GPU再次渲染可能有少量像素差；两模型共用已锁定的真实RGB历史。
    observation=dict(observation)
    observation["agentview_image"]=np.ascontiguousarray(history["images"][-1][::-1,::-1])
    observation["robot0_eye_in_hand_image"]=np.ascontiguousarray(history["wrist_images"][-1][::-1,::-1])
    if (not np.array_equal(cl.obs_image(observation),history["images"][-1])
            or not np.array_equal(wrist_image_from_observation(observation),history["wrist_images"][-1])):
        raise ValueError("已锁定真实相机历史的方向或相机键不匹配。")
    absolute_step=runner.prime_holding_history(history)
    images=list(history["images"][-HISTORY_FRAMES:])
    states=list(history["states"][-HISTORY_FRAMES:])
    actions=history["actions"][-(HISTORY_FRAMES-1):].copy()
    features,normalized_states,_=runner.observe(images,states)
    first_plan=runner.plan(features,normalized_states,list(actions),instruction,generator)
    start=EpisodeStart(observation,images,states,actions,first_plan,True)
    return start,absolute_step


def run_holding_recovery_episode(env, runner, instruction, generator, on_check, *, observation,
                                 history, completion_criteria, carry_check="continuous",
                                 audit_observation_hook=None):
    """保留接管前历史并执行最多300个新动作；腕部步号连续，物理审计回调不进入主模型。"""
    start,offset=prepare_holding_recovery_start(runner,observation,history,instruction,generator)

    def accept(step, actual, previous):
        """第0帧已初始化，不重复追加；新动作后的腕部观测沿原绝对步号继续。"""
        if step==0:
            if not np.array_equal(cl.state_from_obs(actual),history["states"][-1]):
                raise ValueError("恢复回调首帧重复初始化或现场错位。")
        else:
            runner.accept_actual_observation(offset+step,actual,previous)
        if audit_observation_hook is not None:
            audit_observation_hook(step,actual,previous)

    return run_episode(env,None,0,runner,instruction,generator,on_check,start_context=start,
                       completion_criteria=completion_criteria,carry_check=carry_check,
                       observation_hook=accept)
