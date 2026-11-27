"""重放已批准的73个训练区候选，核对真实空手与先前持物证据；不生成新老师动作、不训练。

仅关闭图像输出以加快已有动作的物理核对；逐观测机械臂、全部物体和成功标记仍须精确相同。
"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np

LEARNING=Path(__file__).resolve().parents[1]
ROOT=LEARNING.parent
LAB=ROOT/"wm-robot-lab"
sys.path.insert(0,str(LEARNING/"src"))

import closed_loop as cl
from collect_holding_contacts import build_contact_groups,compare_frame,frame_contacts,file_digest,write_json
from collect_recovery_teacher_pilot import CHALLENGE,TARGET
from eval_route_one_closed_loop import check_continuous_bowl_following
from holding_labels import causal_holding_labels
from run_monitor import RunLogger


def make_contact_env(task):
    """创建原控制和动力学配置的无图像环境，官方初始状态与布局种子不改变。"""
    from libero.libero import benchmark
    from libero.libero.envs.env_wrapper import ControlEnv
    suite=benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
    sid=cl.SUITE_ID[task]
    if suite.get_task(sid).name!=cl.TASK_NAME[task]:
        raise ValueError("任务身份不匹配。")
    env=ControlEnv(bddl_file_name=suite.get_task_bddl_file_path(sid),
                   use_camera_obs=False,has_renderer=False,has_offscreen_renderer=False,
                   camera_names=["agentview","robot0_eye_in_hand"],camera_heights=256,camera_widths=256)
    env.seed(0);env.reset();env.env.horizon=100000
    return env,suite.get_task_init_states(sid)


class ContactReplay:
    """只收集离线接触与位姿证据，避免为只读筛选渲染相机。"""

    def __init__(self,env,observation,keys):
        """建立实际几何组并录第0帧；物体真值只供此次离线筛选。"""
        self.env,self.obs,self.keys=env,observation,keys
        self.gripper,self.names,self.groups=build_contact_groups(env.env,TARGET)
        self.states,self.objects,self.success,self.actions=[],[],[],[]
        self.flags,self.pairs,self.offsets=[],[],[0]
        self.geom_names=[str(env.env.sim.model.geom_id2name(i)) for i in range(env.env.sim.model.ngeom)]
        self.append()

    def append(self):
        """记录当前观测和所有目标接触，保持观测数比动作数多一。"""
        self.states.append(cl.state_from_obs(self.obs))
        self.objects.append(np.stack([self.obs[key] for key in self.keys]))
        self.success.append(bool(self.env.env._check_success()))
        flags,_,pairs,_,_=frame_contacts(self.env.env,self.gripper,self.names,self.groups)
        self.flags.append(flags);self.pairs.extend(pairs);self.offsets.append(len(self.pairs))

    def step(self,action):
        """逐条执行原记录动作；不修改命令、不插入控制步。"""
        self.obs,*_=self.env.step(np.asarray(action,dtype=np.float64))
        self.env.env.done=False
        self.actions.append(action);self.append()

    def arrays(self):
        """导出足够重算已有持物标签的物理证据，不包含图像。"""
        states,objects=np.asarray(self.states),np.asarray(self.objects)
        result=dict(states=states,objects=objects,success=np.asarray(self.success,bool),
                    actions=np.asarray(self.actions),obj_keys=np.asarray(self.keys),
                    geom_names=np.asarray(self.geom_names),contact_offsets=np.asarray(self.offsets,np.int64),
                    target_contact_geom_pairs=np.asarray(self.pairs,np.int64).reshape(-1,2),
                    target_minus_hand_m=objects[:,self.keys.index(TARGET+"_pos")]-states[:,:3])
        for name in self.flags[0]:
            result[name]=np.asarray([flags[name] for flags in self.flags],bool)
        return result

    def metadata(self):
        """保存全夹爪和左右指接触编号的解释，便于复算而非依赖脚本分类字符串。"""
        return dict(geometry_groups=self.names,
                    geometry_ids={key:sorted(value) for key,value in vars(self.groups).items()})


def load_physical(path):
    """仅解压原轨迹物理数组，不读大图像，也不改动源文件。"""
    with np.load(path,allow_pickle=False) as data:
        return {name:data[name] for name in ("states","objects","actions","success","obj_keys")}


def inspect_candidate(env,initials,row,directory):
    """精确重放候选完整前缀，使用已有因果接触标签确认接管帧和先前是否拿稳。"""
    task,episode=int(row["task"]),int(row["episode"])
    prefix=LAB/f"outputs/d4-branches/{task}/ep{episode:04d}/replay.npz"
    branch=LAB/"outputs/d4-branches"/row["file"]
    original,recorded=load_physical(prefix),load_physical(branch)
    keys=original["obj_keys"].tolist()
    if keys!=recorded["obj_keys"].tolist():
        raise ValueError("前缀与分支的物体顺序不同。")
    obs=cl.reset_to(env,initials[int(row["init"])],int(row["layout_seed"]))
    replay=ContactReplay(env,obs,keys)
    compare_frame(env.env,obs,original,0,keys)
    prefix_steps=int(row["t"])
    for t,action in enumerate(original["actions"][:prefix_steps]):
        replay.step(action);compare_frame(env.env,replay.obs,original,t+1,keys)
    compare_frame(env.env,replay.obs,recorded,0,keys)
    for t,action in enumerate(recorded["actions"][:max(row["candidate_frames"])]):
        replay.step(action);compare_frame(env.env,replay.obs,recorded,t+1,keys)
    arrays=replay.arrays()
    labels=causal_holding_labels(arrays,replay.metadata())
    chosen=None
    checks=[]
    for frame in row["candidate_frames"]:
        absolute=prefix_steps+frame
        evidence=check_continuous_bowl_following(
            replay.states,replay.actions,arrays["objects"][:,keys.index(TARGET+"_pos"),2],
            absolute,8,3,.015)
        empty=int(labels["labels"][absolute])==0
        eligible=empty and evidence["bowl_lagging"] and not any(replay.success[:absolute+1])
        checks.append(dict(branch_frame=frame,absolute_frame=absolute,empty_three_frames=empty,
                           prior_task_completion=any(replay.success[:absolute+1]),**evidence))
        if eligible and chosen is None:
            chosen=absolute
    result=dict(source={key:row[key] for key in row if key!="candidate_frames"},
                source_sha256=file_digest(branch),prefix_sha256=file_digest(prefix),
                checks=checks,eligible=chosen is not None,alignment_exact=True,
                error="",evidence_file="",failure_type="",branch_frame=None)
    if chosen is not None:
        prior=np.flatnonzero(labels["labels"][:chosen]==1)
        last=int(prior[-1]) if len(prior) else None
        closed=bool(np.all(arrays["actions"][last:chosen,6]>0)) if last is not None else False
        kind=("held_lost_while_close_command" if closed else "held_reopened_then_empty") if last is not None else "no_prior_confirmed_hold"
        result.update(branch_frame=chosen-prefix_steps,absolute_frame=chosen,failure_type=kind,
                      prior_confirmed_held_frames=int(len(prior)),last_confirmed_held_frame=last,
                      close_commands_after_last_hold=closed,
                      bowl_position_at_handoff_m=arrays["objects"][chosen,0].tolist(),
                      hand_position_at_handoff_m=arrays["states"][chosen,:3].tolist())
    stem=f"task{task}-ep{episode}-{Path(row['file']).stem}"
    np.savez_compressed(directory/(stem+".npz"),**arrays,holding_labels=labels["labels"],
                        any_gripper_contact=labels["any_gripper_contact"],outside_contact=labels["outside_contact"],
                        three_frame_span_m=labels["three_frame_span_m"])
    result["evidence_file"]=stem+".npz";result["geometry"]=replay.metadata()
    write_json(directory/(stem+".json"),result)
    return result


def validate_scope(rows):
    """固定本轮73分支授权，排除旧验证／测试／挑战起点，拒绝重复源文件。"""
    import csv
    origins=list(csv.DictReader((LEARNING/"reports/d4-branches/manifest.csv").open(encoding="utf-8-sig")))
    protected={task:{int(x["init"]) for x in origins
                     if int(x["task"])==task and x["split"] in ("val","test")}|CHALLENGE[task]
               for task in (34,38)}
    if len(rows)!=73 or len({x["file"] for x in rows})!=73:
        raise ValueError("本轮仅核对已呈报的73个不同分支。")
    for row in rows:
        if row["split"]!="train" or int(row["init"]) in protected[int(row["task"])]:
            raise ValueError("候选包含受保护起点，不能自动改动分区。")


def main():
    """逐一审计73个已存候选；接管条件和持物标签均沿用原值，不采老师动作。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rows=json.loads(args.candidates.read_text());validate_scope(rows)
    args.out.mkdir(parents=True,exist_ok=False)
    protocol=dict(authorization="用户批准全部73个候选核对，合格现场逐个补充示教；本程序只读核对。",
                  candidate_source=str(args.candidates),candidate_sha256=file_digest(args.candidates),
                  source_sha256=file_digest(Path(__file__)),frames=3,relative_span_m=.003,
                  comparison_steps=8,hand_lift_m=.03,allowed_bowl_lag_m=.015,
                  candidate_count=73,new_teacher_actions=False,training_started=False,
                  created_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat())
    write_json(args.out/"protocol.json",protocol)
    monitor=RunLogger("recovery-expansion/20261127-contact-audit",73,unit="个分支",
                      group="补抓示教扩充",meta=dict(output=str(args.out),training=False,phase="已有动作接触核对"))
    results=[];started=time.perf_counter()
    try:
        for task in (34,38):
            env,initials=make_contact_env(task)
            try:
                for row in rows:
                    if int(row["task"])!=task:continue
                    try:result=inspect_candidate(env,initials,row,args.out)
                    except Exception as exc:
                        result=dict(source={k:row[k] for k in row if k!="candidate_frames"},
                                    eligible=False,alignment_exact=False,error=f"{type(exc).__name__}: {exc}")
                    results.append(result)
                    write_json(args.out/"progress.json",dict(checked=len(results),total=73,
                               eligible=sum(x["eligible"] for x in results),last=result))
                    monitor.log(len(results),{"audit/eligible":sum(x["eligible"] for x in results),
                                               "audit/errors":sum(bool(x.get("error")) for x in results)},
                                note=f"任务{task} {row['file']}：{'可接管' if result['eligible'] else '排除'}")
                    print(json.dumps({k:result.get(k) for k in ("eligible","failure_type","branch_frame","error")}
                                     |{"checked":len(results),"file":row["file"]},ensure_ascii=False),flush=True)
            finally:env.close()
        eligible=[x for x in results if x["eligible"]]
        summary=dict(checked=len(results),eligible=len(eligible),errors=sum(bool(x.get("error")) for x in results),
                     by_type=dict(Counter(x["failure_type"] for x in eligible)),
                     by_task=dict(Counter(x["source"]["task"] for x in eligible)),
                     distinct_origins=len({(x["source"]["task"],x["source"]["init"]) for x in eligible}),
                     seconds=time.perf_counter()-started,training_started=False,new_teacher_actions=False)
        write_json(args.out/"contexts.json",results);write_json(args.out/"summary.json",summary)
        monitor.finish("done",summary=summary);print(json.dumps(summary,ensure_ascii=False),flush=True)
    except Exception as exc:
        write_json(args.out/"failure.json",dict(error=str(exc),results=results))
        monitor.finish("failed",summary=dict(error=str(exc),training_started=False));raise


if __name__=="__main__":
    main()
