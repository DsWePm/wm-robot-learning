"""执行已批准补抓微调的开发选权重与一次最终测试，保存完整轨迹及Windows视频；不更新任何模型权重。"""

import argparse
import csv
import hashlib
import html
import json
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

LEARNING=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LEARNING/"src"))
from audit_recovery_expansion import ContactReplay
from collect_branches import OBJ_KEYS
from collect_recovery_teacher_pilot import restore_context
from eval_route_one_closed_loop import run_episode, save_episode, training_start_ids
from eval_route_one_complete_tasks import score_completion
from eval_route_one_placement_duration import FONT_PATH, VIDEO_FPS
from holding_data import file_digest, write_json
from holding_labels import causal_holding_labels
from instruction import InstructionFeatures, encode_instructions
from route_one_holding_runner import RouteOneHoldingRunner, make_holding_env, run_holding_recovery_episode
from route_one_subgoals import ReleaseCriteria
from run_monitor import RunLogger
import closed_loop as cl

STAGE_LABELS={"development_recovery":"开发恢复验证","development_normal":"开发正常任务回归",
              "test_recovery":"最终恢复测试","test_normal":"最终新摆放普通任务"}


def select_candidate(rows, candidates):
    """只读取开发结果：正常任务不低于基线，再按恢复类型宏平均、正常成功、低损失、早节点排序。"""
    if any(row["stage"].startswith("test") for row in rows):
        raise ValueError("最终测试结果不得参与选权重。")
    scores={}
    for identifier,meta in candidates.items():
        normal=[row for row in rows if row["candidate"]==identifier and row["stage"]=="development_normal"]
        recovery=[row for row in rows if row["candidate"]==identifier and row["stage"]=="development_recovery"]
        if len(normal)!=10 or not recovery:
            raise ValueError("开发结果不完整，不能选权重。")
        types=sorted({row["failure_type"] for row in recovery})
        per_type={kind:{"successes":sum(row["recovery_success"] for row in recovery if row["failure_type"]==kind),
                        "episodes":sum(row["failure_type"]==kind for row in recovery)} for kind in types}
        macro=float(np.mean([value["successes"]/value["episodes"] for value in per_type.values()]))
        scores[identifier]={"additional_step":meta["step"],"normal_successes":sum(row["full_task_success"] for row in normal),
                            "normal_episodes":len(normal),"recovery_successes":sum(row["recovery_success"] for row in recovery),
                            "recovery_episodes":len(recovery),"recovery_by_type":per_type,"recovery_macroaverage":macro,
                            "normal_development_flow":meta["normal_development_flow"]}
    baseline=next(identifier for identifier,meta in candidates.items() if meta["step"]==0)
    floor=scores[baseline]["normal_successes"]
    eligible=[identifier for identifier,value in scores.items() if value["normal_successes"]>=floor]
    winner=max(eligible,key=lambda identifier:(scores[identifier]["recovery_macroaverage"],
                scores[identifier]["normal_successes"],-scores[identifier]["normal_development_flow"],
                -scores[identifier]["additional_step"]))
    return {"selected":winner,"baseline":baseline,"scores":scores,
            "normal_regression_minimum_successes":floor,"test_results_used":False}


def selection_check():
    """用正常任务退步的反例核对约束，并确认最终测试行会被拒绝。"""
    candidates={"base":{"step":0,"normal_development_flow":.6},
                "bad":{"step":5000,"normal_development_flow":.3},
                "good":{"step":1000,"normal_development_flow":.5}}
    rows=[]
    for name,normal,recovered in (("base",8,0),("bad",7,3),("good",8,1)):
        rows.extend({"candidate":name,"stage":"development_normal","full_task_success":int(i<normal)}
                    for i in range(10))
        rows.extend({"candidate":name,"stage":"development_recovery","failure_type":"no_prior_confirmed_hold",
                     "recovery_success":int(i<recovered)} for i in range(3))
    assert select_candidate(rows,candidates)["selected"]=="good"
    try:select_candidate(rows+[{"stage":"test_normal"}],candidates)
    except ValueError:pass
    else:raise AssertionError("最终测试数据参与了选权重。")
    return {"passed":True,"regressing_candidate_rejected":True,"test_rows_rejected":True}


def candidate_files(model_run):
    """读取0次、普通开发best、5000次，按实际更新节点去重，不重复测相同权重。"""
    summary=json.loads((model_run/"summary.json").read_text())
    if summary["status"]!="done" or summary["additional_steps"]!=5000:
        raise ValueError("本次训练尚未按5000次上限正常完成，不能提前执行整套最终评估。")
    history={row["additional_step"]:row for row in json.loads((model_run/"history.json").read_text())}
    candidates={}
    for label,path in (("baseline",model_run/"step-000000.pt"),("normal_best",model_run/"best.pt"),
                       ("final_5000",model_run/"step-005000.pt")):
        checkpoint=torch.load(path,map_location="cpu",weights_only=False)
        step=int(checkpoint["step"]);identifier=f"additional-{step}"
        if identifier in candidates:
            candidates[identifier]["roles"].append(label)
            continue
        candidates[identifier]={"step":step,"roles":[label],"checkpoint":str(path),
                                "sha256":file_digest(path),
                                "normal_development_flow":history[step]["joint_selection"]}
    return candidates


class PhysicalAudit:
    """逐真实控制步保存接触和腕部RGB，仅供离线验收，不反馈物体真值给主模型。"""

    def __init__(self,env):
        """建立空审计缓冲；第0次回调才取得当前现场。"""
        self.env,self.replay,self.wrists=env,None,[]

    def observe(self,step,observation,action):
        """核对连续局部步号，记录当前观测；不在此处调用仿真step或选择动作。"""
        if self.replay is None:
            if step!=0 or action is not None:
                raise ValueError("物理审计必须从当前接管观测开始。")
            self.replay=ContactReplay(self.env,observation,list(OBJ_KEYS))
        else:
            if step!=len(self.replay.actions)+1:
                raise ValueError("物理审计回调缺帧或重复。")
            self.replay.obs=observation
            self.replay.actions.append(np.asarray(action).copy())
            self.replay.append()
        self.wrists.append(np.ascontiguousarray(observation["robot0_eye_in_hand_image"][::-1,::-1]))

    def save(self,path):
        """保存接触原证据与因果持物标签，返回新执行过程是否曾真正拿稳。"""
        arrays=self.replay.arrays()
        labels=causal_holding_labels(arrays,self.replay.metadata())
        np.savez_compressed(path,**arrays,holding_labels=labels["labels"],
                            any_gripper_contact=labels["any_gripper_contact"])
        held=np.flatnonzero(labels["labels"]==1)
        return {"new_actual_hold_confirmed":bool(len(held)),
                "first_new_actual_hold_step":int(held[0]) if len(held) else None}


def render_video(path,simulation,wrists,holding_log,row):
    """按每个真实控制帧导出固定／腕部双视角视频，不补造动作或成功画面。"""
    recorder=simulation[0]
    if len(wrists)!=len(recorder.img):
        raise ValueError("腕部与实际轨迹录像长度不同。")
    fonts=[ImageFont.truetype(FONT_PATH,size) for size in (24,19,17)]
    values={item["control_step"]:item["probability"] for item in holding_log}
    offset=row["context_actions"]
    temporary=path.with_name(path.stem+".partial.mp4")
    with imageio.get_writer(temporary,fps=VIDEO_FPS,codec="libx264",quality=8,
                            pixelformat="yuv420p",macro_block_size=16,ffmpeg_log_level="error") as writer:
        for index,(fixed,wrist) in enumerate(zip(recorder.img,wrists)):
            canvas=Image.new("RGB",(640,448),"#f2f1ed");draw=ImageDraw.Draw(canvas)
            draw.text((20,8),f"任务{row['task']}  起点{row['init']}  新增{row['additional_step']}次",font=fonts[0],fill="#20221f")
            draw.text((20,43),f"{STAGE_LABELS[row['stage']]}   实际执行 {index}/{row['steps']} 步",font=fonts[1],fill="#454b43")
            probability=values.get(offset+index)
            description="无分数" if probability is None else f"持物预测 {probability:.3f}"
            draw.text((20,72),description+"；此分数没有直接终止或重抓权限",font=fonts[2],fill="#454b43")
            draw.text((20,104),"固定相机",font=fonts[1],fill="#454b43")
            draw.text((328,104),"腕部相机",font=fonts[1],fill="#454b43")
            canvas.paste(Image.fromarray(fixed),(20,136));canvas.paste(Image.fromarray(wrist),(328,136))
            outcome="完整完成" if row["full_task_success"] else "未完整完成"
            draw.text((20,409),f"本回合结果：{outcome}    终止原因：{row['stop_reason']}",font=fonts[2],
                      fill="#1d6a42" if row["full_task_success"] else "#8c3434")
            writer.append_data(np.asarray(canvas))
    temporary.replace(path)


def write_video_index(directory,rows):
    """生成Windows直接可打开的逐回合审阅页，保留全部成功和未成功录像。"""
    pieces=["<!doctype html><meta charset='utf-8'><title>补抓微调实际执行</title>",
            "<style>body{font:17px system-ui;max-width:1160px;margin:30px auto;background:#f2f1ed;color:#20221f}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #ccc;text-align:left}a{color:#246151}</style>",
            "<h1>补抓微调：全部实际执行录像</h1><p>新增次数从原9000参考点开始计算。最终测试不参与选权重；未完成回合也全部保留。</p>",
            "<table><tr><th>范围</th><th>任务／起点</th><th>新增次数</th><th>实际拿稳</th><th>完整完成</th><th>录像</th></tr>"]
    for row in rows:
        name=Path(row["video"]).name
        pieces.append(f"<tr><td>{html.escape(STAGE_LABELS[row['stage']])}</td><td>{row['task']} / {row['init']}</td>"
                      f"<td>{row['additional_step']}</td><td>{'是' if row['new_actual_hold_confirmed'] else '否'}</td>"
                      f"<td>{'是' if row['full_task_success'] else '否'}</td><td><a href='{html.escape(name)}'>完整录像</a></td></tr>")
    pieces.append("</table>")
    (directory/"index.html").write_text("".join(pieces),encoding="utf-8")


def execute_case(env,initials,runner,instruction,meta,case,stage,output,video_dir,criteria,monitor):
    """用既定现场和相同初始随机种子执行一个真实回合，完整保存计划、物理验收与录像。"""
    task,init=int(case["task"]),int(case["initial_state"])
    recovery=stage.endswith("_recovery")
    generator=torch.Generator(device=runner.device).manual_seed(7)
    audit=PhysicalAudit(env)
    failure_suffix=("-"+case["failure_type"]) if recovery else ""
    identifier=f"{stage}-task{task}-init{init}{failure_suffix}-add{meta['step']}"
    def progress(steps,plans,decision):
        """在既有检查点记录当前执行步数与重算原因，不改变控制频率或动作。"""
        monitor.update_meta(case=identifier,control_steps=steps,plans=plans,decision=decision)
    if recovery:
        if file_digest(case["context_file"])!=case["context_sha256"]:
            raise ValueError("锁定的恢复真实历史被修改。")
        with np.load(case["context_file"],allow_pickle=False) as saved:
            history={key:saved[key] for key in saved.files}
        source={"episode":str(case["episode"]),"t":str(case["branch_start"]),
                "init":str(init),"layout_seed":str(case["layout_seed"])}
        context,_=restore_context(SimpleNamespace(task=task,failure_file=case["failure_file"],
                                                  branch_frame=case["branch_frame"]),source,env,initials)
        np.testing.assert_array_equal(np.asarray(context.states),history["states"])
        np.testing.assert_array_equal(np.asarray(context.actions),history["actions"])
        simulation=run_holding_recovery_episode(env,runner,instruction,generator,progress,
                    observation=context.observation,history=history,completion_criteria=criteria,
                    carry_check="continuous",audit_observation_hook=audit.observe)
        offset=len(history["actions"]);layout=int(case["layout_seed"])
    else:
        runner.reset_holding()
        def observe(step,actual,previous):
            """每个真实步同时更新腕部预测和离线审计，两者的数据通道独立。"""
            runner.accept_actual_observation(step,actual,previous)
            audit.observe(step,actual,previous)
        layout=cl.layout_seed(task,init)
        simulation=run_episode(env,initials[init],layout,runner,instruction,generator,progress,
                               completion_criteria=criteria,carry_check="continuous",observation_hook=observe)
        offset=0
    row=save_episode(output,task,init,layout,case.get("seen_in_normal_training",False),simulation,stem=identifier,
                     wrist_images=np.asarray(audit.wrists),additional_step=np.int64(meta["step"]))
    completion,evidence=score_completion(simulation,criteria)
    physical=audit.save(output/(identifier+"-contact-audit.npz"))
    row.update(completion);row.update(physical)
    row.update({"candidate":f"additional-{meta['step']}","additional_step":meta["step"],
                "stage":stage,"failure_type":case.get("failure_type",""),
                "context_actions":offset,"case_id":case.get("case_id",f"task{task}-init{init}"),
                "recovery_success":int(bool(completion["full_task_success"]) and physical["new_actual_hold_confirmed"]) if recovery else None,
                "context_sha256":case.get("context_sha256",""),"video":str(video_dir/(identifier+".mp4"))})
    write_json(output/(identifier+"-completion.json"),evidence)
    write_json(output/(identifier+"-holding-log.json"),runner.holding_log)
    render_video(Path(row["video"]),simulation,audit.wrists,runner.holding_log,row)
    print(json.dumps({key:row[key] for key in ("stage","task","init","candidate","full_task_success",
                                              "new_actual_hold_confirmed","recovery_success","steps")},ensure_ascii=False),flush=True)
    return row


def run(config_path,model_run,output,video_dir):
    """先完成开发选择并落盘，再只对基线和选中权重打开一次最终测试。"""
    config=yaml.safe_load(config_path.read_text())
    if config["approval"]["status"]!="confirmed_by_user" or not config["approval"]["recovery_evaluation"]:
        raise ValueError("本轮恢复评估没有用户授权。")
    path=Path(config["evaluation"]["qualified_manifest"])
    if file_digest(path)!=config["evaluation"]["qualified_manifest_sha256"]:
        raise ValueError("恢复评估清单与训练前锁定摘要不符。")
    qualified=json.loads(path.read_text())
    candidates=candidate_files(model_run)
    output.mkdir(parents=True,exist_ok=False);video_dir.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    task_config=yaml.safe_load((LEARNING/"configs/tasks.yaml").read_text())["tasks"]
    text=encode_instructions([task_config[task]["language_dataset"] for task in (34,38)])
    criteria=ReleaseCriteria(**yaml.safe_load((LEARNING/"configs/route-one-release-subgoals.yaml").read_text())["release"])
    runners={identifier:RouteOneHoldingRunner(torch.load(meta["checkpoint"],map_location="cpu",weights_only=False),
                    text.tokens.shape[-1],"cuda",over_32="cap") for identifier,meta in candidates.items()}
    protocol={"approved_config":config,"approved_config_sha256":file_digest(config_path),
              "qualified_manifest_sha256":file_digest(path),"candidates":candidates,
              "selection_check":selection_check(),"carry_check":"continuous","seed":7,
              "paired_noise":"每回合从同seed7开始；模型选择的长度不同时，后续噪声张量形状与消耗量可不同。",
              "real_context":"接管前共用锁定真实两路RGB／状态／实际动作，逐物理帧复核；不喂物体真值。",
              "maximum_new_actions":300,"flow_iterations":10,"control_steps_per_check":8,
              "test_not_used_for_selection":True,"video_fps":VIDEO_FPS,
              "source_sha256":file_digest(Path(__file__)),"training_or_rl_updates":0,"shutdown_requested":False}
    write_json(output/"protocol.json",protocol)
    for source in (Path(__file__),LEARNING/"scripts/route_one_holding_runner.py",
                   LEARNING/"scripts/eval_route_one_closed_loop.py"):
        shutil.copy2(source,output/source.name)
    monitor=RunLogger("route-one-recovery/"+output.name,
                     len(candidates)*(10+len(qualified["development_cases"]))+2*(4+len(qualified["test_cases"])),
                     unit="回合",group="补抓微调实际恢复评估",meta={"output":str(output),"video":str(video_dir)})
    rows=[];started=time.perf_counter();seen=training_start_ids()
    def phase(name,identifiers,recovery_cases,normal_starts):
        """每阶段按任务复用仿真环境，同一现场为各候选分别恢复同一物理前缀。"""
        for task in (34,38):
            env,initials=make_holding_env(task)
            try:
                ti=(34,38).index(task)
                instruction=InstructionFeatures(text.tokens[ti:ti+1].cuda(),text.mask[ti:ti+1].cuda())
                cases=[(name+"_recovery",case) for case in recovery_cases if case["task"]==task]
                cases.extend((name+"_normal",{"task":task,"initial_state":initial}) for initial in normal_starts[task])
                for stage,case in cases:
                    case={**case,"seen_in_normal_training":(task,int(case["initial_state"])) in seen}
                    for identifier in identifiers:
                        row=execute_case(env,initials,runners[identifier],instruction,candidates[identifier],
                                         case,stage,output,video_dir,criteria,monitor)
                        rows.append(row)
                        write_json(output/"episodes.json",rows);write_video_index(video_dir,rows)
                        monitor.log(len(rows),{"full_task_success":row["full_task_success"],"steps":row["steps"],
                                              "actual_hold":int(row["new_actual_hold_confirmed"])},note=row["case_id"]+" "+identifier)
            finally:env.close()
    try:
        phase("development",list(candidates),qualified["development_cases"],config["evaluation"]["normal_regression_starts"])
        selection=select_candidate(rows,candidates)
        write_json(output/"selection-before-test.json",selection)
        final_ids=list(dict.fromkeys([selection["baseline"],selection["selected"]]))
        monitor.meta["total"]=len(rows)+len(final_ids)*(4+len(qualified["test_cases"]))
        monitor.progress(len(rows),force=True)
        phase("test",final_ids,qualified["test_cases"],config["evaluation"]["normal_final_test_starts"])
        test={}
        for identifier in final_ids:
            test[identifier]={}
            for stage in ("test_recovery","test_normal"):
                group=[row for row in rows if row["candidate"]==identifier and row["stage"]==stage]
                field="recovery_success" if stage=="test_recovery" else "full_task_success"
                test[identifier][stage]={"successes":sum(row[field] for row in group),"episodes":len(group)}
        summary={"status":"done","seconds":time.perf_counter()-started,"episodes":len(rows),
                 "selection":selection,"final_test":test,"qualified_recovery_development":len(qualified["development_cases"]),
                 "qualified_recovery_test":len(qualified["test_cases"]),
                 "missing_recovery_types":qualified["missing_types_reported_without_filling"],
                 "final_recovery_test_has_task38":any(row["task"]==38 for row in qualified["test_cases"]),
                 "video_directory":str(video_dir),"new_training_updates":0,"shutdown_requested":False}
        write_json(output/"summary.json",summary);monitor.finish("done",summary=summary)
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    except BaseException as error:
        write_json(output/"error.json",{"error":str(error),"completed_episodes":len(rows),"training_updates":0})
        monitor.finish("failed",summary={"error":str(error),"completed_episodes":len(rows)})
        raise


def main():
    """按已批准的固定阶段执行评估，或仅检查不依赖模型的选权重约束。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path)
    parser.add_argument("--model-run",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--video-dir",type=Path)
    parser.add_argument("--check-selection",action="store_true")
    args=parser.parse_args()
    if args.check_selection:
        print(json.dumps(selection_check()));return
    if any(value is None for value in (args.config,args.model_run,args.out,args.video_dir)):
        parser.error("正式评估需要config、model-run、out和video-dir。")
    run(args.config,args.model_run,args.out,args.video_dir)


if __name__=="__main__":
    main()
