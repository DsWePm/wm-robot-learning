"""只在原三条失物现场复验修复后的离线老师，保留旧版对照并导出Windows审阅；不训练或扩量。"""
import argparse
from collections import Counter
from datetime import datetime
import html
import json
from pathlib import Path
import shutil
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
from scipy.spatial.transform import Rotation

LEARNING=Path(__file__).resolve().parents[1]
ROOT=LEARNING.parent
LAB=ROOT/"wm-robot-lab"
sys.path.insert(0,str(LEARNING/"src"))

from collect_holding_contacts import file_digest,write_json
from collect_recovery_teacher_pilot import (
    EvidenceRecorder,PilotCase,CRITERIA,MANIFEST,MAX_STEPS,restore_context,template_data,
    finish_case,verify_frozen_weights)
from recovery_teacher import OscScaling
from reactive_recovery_teacher import run_reactive_teacher
from route_one_holding_runner import make_holding_env
from run_monitor import RunLogger
from verify_recovery_expansion import verify_record
from render_recovery_expansion import render_record,fonts,copy_atomic,make_review_reel

OLD=LAB/"outputs/recovery-teacher/expansion-20261127"
EXPECTED_FILES={"34/ep1491/b1_0.npz","34/ep1617/b0_3.npz","34/ep1617/b1_1.npz"}
POSE_CACHE=LEARNING/"reports/recovery-teacher-repair-20261127/reference-task34-ep1282-poses.npz"
RECOVERY_MANIFEST=LEARNING/"data/manifests/route-one-recovery-20261127.csv"


class PoseEvidenceRecorder(EvidenceRecorder):
    """额外记录实际碗朝向和老师每步目标；这些真值只存audit，不改变模型白名单。"""

    def __init__(self,env,observation,object_keys):
        """先建额外审计列表，再由原录制器追加第0帧。"""
        self.bowl_quaternions=[];self.plate_quaternions=[]
        self.goal_positions=[];self.goal_quaternions=[];self.goal_available=[]
        self.next_goal=None
        super().__init__(env,observation,object_keys)

    def append_observation(self):
        """保留原双相机／物理证据，并附加同一实际观测的物体朝向。"""
        super().append_observation()
        self.bowl_quaternions.append(np.asarray(self.observation["akita_black_bowl_1_quat"]).copy())
        self.plate_quaternions.append(np.asarray(self.observation["plate_1_quat"]).copy())

    def set_next_goal(self,position,rotation):
        """标记下一条老师动作所追的绝对目标，不执行控制。"""
        self.next_goal=(np.asarray(position).copy(),Rotation.from_matrix(rotation).as_quat())

    def act(self,action,*,actor,phase,source_index=-1):
        """沿用原实际执行并记录目标是否已知；原历史不虚构目标。"""
        goal=self.next_goal;self.next_goal=None
        if actor=="teacher" and goal is None:
            raise ValueError("修复老师的每条动作必须先记录所追目标。")
        super().act(action,actor=actor,phase=phase,source_index=source_index)
        self.goal_positions.append(goal[0] if goal is not None else np.zeros(3))
        self.goal_quaternions.append(goal[1] if goal is not None else np.array([0.,0.,0.,1.]))
        self.goal_available.append(goal is not None)

    def bowl_pose(self):
        """取得最新实际碗位置／朝向，不能复用接管时位置作为后续当前值。"""
        index=self.keys.index("akita_black_bowl_1_pos")
        return self.objects[-1][index].copy(),Rotation.from_quat(self.bowl_quaternions[-1]).as_matrix()

    def audit_arrays(self):
        """在原审计中加物体朝向与老师目标，模型候选数据仍由原白名单另存。"""
        arrays=super().audit_arrays()
        arrays.update(bowl_quaternions_xyzw=np.asarray(self.bowl_quaternions),
                      plate_quaternions_xyzw=np.asarray(self.plate_quaternions),
                      teacher_goal_positions=np.asarray(self.goal_positions).reshape(-1,3),
                      teacher_goal_quaternions_xyzw=np.asarray(self.goal_quaternions).reshape(-1,4),
                      teacher_goal_available=np.asarray(self.goal_available,bool))
        return arrays


def load_cases():
    """固定原三个先持物后失去接触现场，不搜索新案例或改变旧接管帧。"""
    summary=json.loads((OLD/"summary.json").read_text())
    rows=[row for row in summary["records"] if row["failure_type"]=="held_lost_while_close_command"]
    if {row["case"]["failure_file"] for row in rows}!=EXPECTED_FILES or len(rows)!=3:
        raise ValueError("原三例清单不一致，不能自动替换。")
    return rows


def load_pose_cache(reference):
    """核对成功示教逐帧物体位置与已精确重放补采的朝向缓存。"""
    with np.load(POSE_CACHE,allow_pickle=False) as data:
        cache={key:data[key] for key in data.files}
    index=reference["obj_keys"].tolist().index("akita_black_bowl_1_pos")
    np.testing.assert_array_equal(cache["bowl_positions"],reference["objects"][:,index])
    if cache["bowl_quaternions_xyzw"].shape!=(len(reference["states"]),4):
        raise ValueError("朝向缓存与参考示教时间未对齐。")
    return cache


def verify_repair(record,old):
    """重算原数据边界，并验证旧前缀不变、任何搬运都先有真实持物许可。"""
    result=verify_record(record)
    with np.load(Path(record["data_directory"])/"audit.npz",allow_pickle=False) as new:
        with np.load(Path(old["data_directory"])/"audit.npz",allow_pickle=False) as before:
            handoff=record["handoff_control_step"]
            for name in ("states","objects","success"):
                np.testing.assert_array_equal(new[name][:handoff+1],before[name][:handoff+1])
            np.testing.assert_array_equal(new["actions"][:handoff],before["actions"][:handoff])
        carry=np.flatnonzero(new["action_phase"]=="真实持物后搬运放盘")
        if len(carry):
            start=int(carry[0])
            if int(new["holding_labels"][start])!=1:
                raise ValueError("修复后仍在没有确认拿稳时进入搬运。")
        if record["teacher"].get("transport_entered"):
            at=record["teacher"]["grasp_confirmed_at"]
            if int(new["holding_labels"][at])!=1:
                raise ValueError("持物许可缺少同帧真实证据。")
        if not np.array_equal(new["teacher_goal_available"][:handoff],np.zeros(handoff,bool)):
            raise ValueError("原历史不能被虚构成新老师目标。")
        if not new["teacher_goal_available"][handoff:].all():
            raise ValueError("老师控制目标未完整记录。")
        if new["bowl_quaternions_xyzw"].shape!=(record["observations"],4):
            raise ValueError("实际碗朝向未与观测对齐。")
    return {**result,"old_prefix_exact":True,"transport_has_actual_hold_gate":True,
            "object_orientation_audit_separate":True}


def write_review(records,output,site,*,done):
    """生成原三例旧版／修复后成对审阅页，不把老师效果称为主模型成功率。"""
    cards=[]
    for row in records:
        identifier=row["case_id"];old=row["old_case_id"]
        accepted="完整通过" if row["accepted"] else "未完整通过，动作不作正确标签"
        held=row["first_teacher_held_frame"]
        cards.append(f'<article><h2>{html.escape(old)}：{accepted}</h2><p>修复后首次真实拿稳：{held}；'
                     f'搬运许可：{row["teacher"].get("transport_entered",False)}；'
                     f'松爪：{row.get("confirmed_release_frame")}；撤离：{row["accepted_withdraw_frame"]}。</p>'
                     f'<div class="pair"><section><h3>旧老师（已失败）</h3><video controls preload="none" src="{old}-old.mp4"></video></section>'
                     f'<section><h3>修复后（本次真实复验）</h3><video controls preload="metadata" src="{identifier}.mp4" poster="{identifier}-overview.png"></video></section></div>'
                     f'<p>{html.escape(row["error"])}</p><p><a href="{identifier}-summary.json">完整来源、目标与验收</a> · '
                     f'<a href="{identifier}-overview.png">六个关键时刻</a></p></article>')
    status="三例复验完成，等待用户审阅" if done else "正在复验与导出，结果尚未齐全"
    text="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>修老师：原三条失物现场复验</title><style>
body{background:#f1f0eb;color:#28342f;font:17px/1.75 system-ui;margin:0}main{max-width:1450px;margin:36px auto;padding:0 24px}
h1{font-size:30px}h2{font-size:23px}h3{font-size:18px}article{border-top:1px solid #c8cdc4;padding:24px 0}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}video{width:100%;background:#222}.note{padding:16px;background:#e2e7df}a{color:#276c5c}
@media(max-width:850px){.pair{grid-template-columns:1fr}}
</style><main><h1>修老师：原三条失物现场复验</h1>"""
    text+=f"<p>{status}。已形成{len(records)}/3条记录，完整通过{sum(row['accepted'] for row in records)}条。</p>"
    text+='<p class="note">仅修离线老师，原9000主模型、冻结腕部判断器与19条教材清单未改。每个现场一次试抓，未增加自动重试。仍用原接触、松爪、撤离规则和300步总上限。视频为双相机半速；物体真值与老师目标只存审计，不进入模型观测。</p>'
    if (output/"review-selection.mp4").exists():
        seconds=sum(row["observations"] for row in records)/10
        text+=f'<h2>修复后三例合辑（{seconds:.0f}秒，半速）</h2><video controls preload="metadata" src="review-selection.mp4"></video>'
    text+="".join(cards)+"</main></html>"
    (output/"index.html").write_text(text,encoding="utf-8");copy_atomic(output/"index.html",site/"index.html")


def main():
    """固定三例各一次新老师复验，旧数据与教材清单不覆盖，完整交用户审阅。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--windows-out",type=Path,required=True)
    parser.add_argument("--site-out",type=Path,required=True)
    parser.add_argument("--render-only",action="store_true",help="只读已有三例导出审阅材料，不重放或执行老师。")
    args=parser.parse_args()
    if args.render_only:
        summary=json.loads((args.out/"summary.json").read_text());records=summary["cases"]
        make_review_reel(records,args.windows_out,args.site_out,
                         picks=[(row["old_case_id"]+"修复后",row) for row in records])
        write_review(records,args.windows_out,args.site_out,done=True)
        print("仅导出已有录像合辑，未执行新仿真或训练。",flush=True)
        return
    args.out.mkdir(parents=True,exist_ok=False)
    args.windows_out.mkdir(parents=True,exist_ok=True);args.site_out.mkdir(parents=True,exist_ok=True)
    old_cases=load_cases();weights=verify_frozen_weights()
    protocol=dict(authorization="用户选择先修老师、复验原三例；不扩量、不训练。",
                  created_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                  old_run=str(OLD),cases=[row["case"] for row in old_cases],
                  trials_per_case=1,max_total_control_steps=MAX_STEPS,
                  reference_pose_cache=str(POSE_CACHE),reference_pose_sha256=file_digest(POSE_CACHE),
                  old_formal_manifest_sha256=file_digest(MANIFEST),
                  recovery19_manifest_sha256=file_digest(RECOVERY_MANIFEST),
                  frozen_weights_sha256=weights,training_started=False,rl_started=False,
                  shutdown_requested=False,sources={str(path):file_digest(path) for path in
                     (Path(__file__),LEARNING/"src/reactive_recovery_teacher.py",
                      LEARNING/"src/recovery_teacher.py",LEARNING/"scripts/collect_recovery_teacher_pilot.py")})
    write_json(args.out/"protocol.json",protocol)
    for path in (Path(__file__),LEARNING/"src/reactive_recovery_teacher.py"):
        shutil.copy2(path,args.out/path.name)
    records=[];checks=[];started=time.perf_counter();font_set=fonts()
    monitor=RunLogger("recovery-teacher/repair-three-20261127",3,unit="个原现场",group="补抓老师修复",
                     meta=dict(output=str(args.out),training=False,scope="same_three_failed_contexts"))
    env,initials=make_holding_env(34)
    try:
        for old in old_cases:
            case=PilotCase(**old["case"]);identifier=old["case_id"]+"-repaired"
            row={**old["origin"],"task":str(case.task),"episode":str(case.failure_file.split('/')[1][2:])}
            recorder,failure=restore_context(case,row,env,initials,recorder_factory=PoseEvidenceRecorder)
            handoff=len(recorder.actions);scaling=OscScaling.from_controller(env.env.robots[0].controller)
            reference,_,_,first_held,final_open,teacher=template_data(case,scaling)
            cache=load_pose_cache(reference);teacher["reference_pose_sha256"]=protocol["reference_pose_sha256"]
            error=""
            monitor.update_meta(case_id=identifier,phase="更新物体位姿与试抓")
            try:run_reactive_teacher(recorder,reference,cache,scaling,first_held,final_open,teacher)
            except Exception as exc:error=f"{type(exc).__name__}: {exc}"
            directory=args.out/identifier
            result=finish_case(directory,recorder,case,row,handoff,failure,teacher,error)
            result.update(case_id=identifier,old_case_id=old["case_id"],data_directory=str(directory),
                          old_data_directory=old["data_directory"],reused_pilot=False,new_this_batch=True,
                          source_kind=old["source_kind"],failure_type=old["failure_type"],split="train")
            write_json(directory/"summary.json",result)
            check=verify_repair(result,old);records.append(result);checks.append(check)
            write_json(args.out/"progress.json",dict(processed=len(records),total=3,records=records))
            render_record(result,args.windows_out,args.site_out,font_set)
            source=Path("/mnt/e/Research/Job/videos/2026-11-27_recovery_expansion")/(old["case_id"]+".mp4")
            copy_atomic(source,args.windows_out/(old["case_id"]+"-old.mp4"))
            copy_atomic(source,args.site_out/(old["case_id"]+"-old.mp4"))
            write_review(records,args.windows_out,args.site_out,done=False)
            monitor.log(len(records),{"teacher/complete":sum(row["accepted"] for row in records),
                                      "teacher/held":sum(row["first_teacher_held_frame"] is not None for row in records)},
                        note=identifier+("：完整通过" if result["accepted"] else "：未完整通过"))
            print(json.dumps({key:result[key] for key in
                  ("case_id","accepted","observations","first_teacher_held_frame","confirmed_release_frame",
                   "accepted_withdraw_frame","error")},ensure_ascii=False),flush=True)
            del recorder
        verify_frozen_weights()
        if file_digest(MANIFEST)!=protocol["old_formal_manifest_sha256"] or file_digest(RECOVERY_MANIFEST)!=protocol["recovery19_manifest_sha256"]:
            raise ValueError("旧训练或19条教材清单被改写。")
        summary=dict(cases=records,samples=3,accepted=sum(row["accepted"] for row in records),
                     actual_regrasp_confirmed=sum(row["first_teacher_held_frame"] is not None for row in records),
                     old_accepted=0,seconds=time.perf_counter()-started,
                     old_prefixes_exact=True,old_manifests_unchanged=True,
                     frozen_weights_unchanged=True,training_started=False,shutdown_requested=False)
        write_json(args.out/"summary.json",summary);write_json(args.out/"verification.json",dict(checks=checks,all_checks_passed=True))
        for name in ("summary.json","verification.json","protocol.json"):
            copy_atomic(args.out/name,args.windows_out/name);copy_atomic(args.out/name,args.site_out/name)
        make_review_reel(records,args.windows_out,args.site_out,
                         picks=[(row["old_case_id"]+"修复后",row) for row in records])
        write_review(records,args.windows_out,args.site_out,done=True)
        monitor.finish("done",summary={key:value for key,value in summary.items() if key!="cases"})
    except Exception as exc:
        write_json(args.out/"failure.json",dict(error=f"{type(exc).__name__}: {exc}",cases=records))
        monitor.finish("failed",summary=dict(error=str(exc),training_started=False));raise
    finally:
        env.close()


if __name__=="__main__":
    main()
