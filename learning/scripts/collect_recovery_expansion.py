"""对用户批准的73分支审计结果逐个采集补抓老师动作；只扩充教材，不训练或新造扰动。

复用两条已通过样片，不重复计数；其余合格现场各执行一次相同老师，
老师失败也保留完整记录，但不作为正确动作标签。
"""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import time
from zoneinfo import ZoneInfo

LEARNING=Path(__file__).resolve().parents[1]
LAB=LEARNING.parent/"wm-robot-lab"
sys.path.insert(0,str(LEARNING/"src"))

from collect_holding_contacts import file_digest,read_rows,write_json
from collect_recovery_teacher_pilot import (
    CASES,MANIFEST,ORIGINS,CRITERIA,MAX_STEPS,PilotCase,restore_context,run_teacher,finish_case,verify_frozen_weights)
from route_one_holding_runner import make_holding_env
from run_monitor import RunLogger

PILOT=LAB/"outputs/recovery-teacher/auto-pilot-20261126-complete-tail"
TEMPLATES={34:1282,38:1345}


def case_identifier(record):
    """用原失败分支构成稳定编号，保证同分支多帧不重复算多条示教。"""
    source=record["source"]
    return f"task{int(source['task'])}-ep{int(source['episode'])}-{Path(source['file']).stem}"


def load_audit(directory):
    """核对完整73分支审计及源摘要，只有已确认空手的训练区现场能接管。"""
    protocol=json.loads((directory/"protocol.json").read_text())
    summary=json.loads((directory/"summary.json").read_text())
    records=json.loads((directory/"contexts.json").read_text())
    if summary["checked"]!=73 or len(records)!=73 or protocol["candidate_count"]!=73:
        raise ValueError("本轮必须使用已批准73分支的完整审计，不自行扩样。")
    seen=set()
    for record in records:
        source=record["source"]
        if source["file"] in seen:
            raise ValueError("审计重复了同一个失败分支。")
        seen.add(source["file"])
        if source["split"]!="train" or source["point_src"]!="replay":
            raise ValueError("候选来源与本轮训练区原示教前缀协议不同。")
        if record["eligible"]:
            if not record["alignment_exact"] or record["branch_frame"] is None:
                raise ValueError("未精确对齐或没有明确接管帧的记录不能采集。")
            branch=LAB/"outputs/d4-branches"/source["file"]
            prefix=branch.parent/"replay.npz"
            if file_digest(branch)!=record["source_sha256"] or file_digest(prefix)!=record["prefix_sha256"]:
                raise ValueError("源动作在审计后有变化，不能沿用接触标签。")
    return records


def pilot_map():
    """读取原两条通过样片并验证摘要；仅引用原文件，不重复执行或计成新增。"""
    summary=json.loads((PILOT/"summary.json").read_text())
    result={}
    for record in summary["cases"]:
        if not record["accepted"]:
            raise ValueError("原样片汇总存在未通过记录。")
        directory=PILOT/f"task{record['case']['task']}"
        for name,digest in record["files"].items():
            if file_digest(directory/name)!=digest:
                raise ValueError("原通过样片文件摘要不一致。")
        result[record["case"]["failure_file"]]=(directory,record)
    if set(result)!={case.failure_file for case in CASES}:
        raise ValueError("原两条样片清单发生变化。")
    return result


def augment_summary(summary,audit_record,directory,*,reused):
    """为采集结果附加来源与失败类型；这些信息属于审计，不喂给模型。"""
    return {**summary,"case_id":case_identifier(audit_record),
            "failure_type":audit_record["failure_type"],
            "source_kind":audit_record["source"]["kind"],
            "data_directory":str(directory),"reused_pilot":bool(reused),
            "new_this_batch":not reused,"split":"train",
            "contact_audit_file":audit_record["evidence_file"]}


def manifest_rows(records):
    """仅列通过样片作候选训练清单，失败原始记录仍在汇总中保留。"""
    rows=[]
    for record in records:
        if not record.get("accepted"):continue
        rows.append(dict(split="train",case_id=record["case_id"],task=record["case"]["task"],
                         initial_state=int(record["origin"]["init"]),
                         layout_seed=int(record["origin"]["layout_seed"]),
                         failure_file=record["case"]["failure_file"],
                         failure_type=record["failure_type"],source_kind=record["source_kind"],
                         teacher_template_episode=record["case"]["template_episode"],
                         reused_pilot=record["reused_pilot"],
                         data_directory=record["data_directory"],
                         observations_file="observations.npz",audit_file="audit.npz",
                         observations_sha256=record["files"]["observations.npz"],
                         audit_sha256=record["files"]["audit.npz"],
                         context_actions=record["context_actions"],teacher_actions=record["teacher_actions"],
                         eligible_teacher_action_labels=record["eligible_teacher_action_labels"],
                         promoted_to_formal_training=False))
    return rows


def write_manifest(directory,rows):
    """写独立候选教材清单，不改原43／10的正式训练入口。"""
    import csv
    path=directory/"candidate-training-manifest.csv"
    if rows:
        with path.open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    write_json(directory/"candidate-training-manifest.json",rows)


def main():
    """每个合格新现场只执行一次既有老师，完整保存通过与未通过记录并保持主权重冻结。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--task",type=int,choices=(34,38),help="两个任务可在独立进程并行执行；不改变各自现场或动作。")
    args=parser.parse_args()
    audited=load_audit(args.audit)
    eligible=[record for record in audited if record["eligible"]]
    pilots=pilot_map()
    if not set(pilots)<={record["source"]["file"] for record in eligible}:
        raise ValueError("已通过两条样片不在此次合格审计内，必须核对原因。")
    all_eligible_count=len(eligible)
    if args.task is not None:
        eligible=[record for record in eligible if int(record["source"]["task"])==args.task]
    weights=verify_frozen_weights()
    args.out.mkdir(parents=True,exist_ok=False)
    protocol=dict(authorization="用户选择核对全部73候选，对合格现场全部补充示教。",
                  created_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                  audit_directory=str(args.audit),audit_sha256=file_digest(args.audit/"contexts.json"),
                  candidate_count=73,eligible_contexts=len(eligible),
                  global_eligible_contexts=all_eligible_count,selected_task=args.task,
                  reused_pilot_count=sum(record["source"]["file"] in pilots for record in eligible),
                  max_total_control_steps=MAX_STEPS,
                  release_criteria=asdict(CRITERIA),templates=TEMPLATES,
                  teacher_method="复用样片已验证的末端目标位姿迁移和同目标撤离反馈",
                  attempts_per_new_context=1,new_perturbations=False,
                  training_started=False,rl_started=False,shutdown_requested=False,
                  frozen_weights_sha256=weights,formal_manifest_sha256=file_digest(MANIFEST),
                  files={str(path):file_digest(path) for path in
                         (Path(__file__),LEARNING/"scripts/collect_recovery_teacher_pilot.py",
                          LEARNING/"src/recovery_teacher.py",ORIGINS,MANIFEST)})
    write_json(args.out/"protocol.json",protocol)
    for path in (Path(__file__),LEARNING/"scripts/collect_recovery_teacher_pilot.py",LEARNING/"src/recovery_teacher.py"):
        shutil.copy2(path,args.out/path.name)
    monitor=RunLogger("recovery-expansion/20261127-teacher"+(f"-task{args.task}" if args.task else ""),len(eligible),unit="个现场",group="补抓示教扩充",
                     meta=dict(output=str(args.out),training=False,phase="正确老师接管"))
    records=[];start=time.perf_counter()
    try:
        for task in (34,38):
            if args.task is not None and task!=args.task:
                continue
            env,initials=make_holding_env(task)
            try:
                for audit_record in eligible:
                    row=audit_record["source"]
                    if int(row["task"])!=task:continue
                    case=PilotCase(task,row["file"],int(audit_record["branch_frame"]),TEMPLATES[task])
                    identifier=case_identifier(audit_record)
                    monitor.update_meta(task=task,case_id=identifier,initial_state=int(row["init"]),phase="恢复失败现场")
                    if row["file"] in pilots:
                        directory,past=pilots[row["file"]]
                        if past["case"]!=asdict(case):
                            raise ValueError("已有样片的接管帧与当前接触审计不一致。")
                        record=augment_summary(past,audit_record,directory,reused=True)
                    else:
                        directory=args.out/identifier
                        recorder=None
                        try:
                            recorder,failure=restore_context(case,row,env,initials)
                            handoff=len(recorder.actions)
                            monitor.update_meta(phase="自动老师生成补抓动作",handoff_control_step=handoff)
                            teacher,error={},""
                            try:run_teacher(recorder,case,teacher)
                            except Exception as exc:error=f"{type(exc).__name__}: {exc}"
                            summary=finish_case(directory,recorder,case,row,handoff,failure,teacher,error)
                            record=augment_summary(summary,audit_record,directory,reused=False)
                        except Exception as exc:
                            record=dict(case=asdict(case),case_id=identifier,accepted=False,
                                        failure_type=audit_record["failure_type"],source_kind=row["kind"],
                                        data_directory=str(directory),reused_pilot=False,new_this_batch=True,
                                        split="train",error=f"{type(exc).__name__}: {exc}",
                                        collection_failed_before_complete_record=True,
                                        eligible_teacher_action_labels=0,training_started=False)
                            directory.mkdir(exist_ok=True)
                            write_json(directory/"collection-error.json",record)
                        finally:
                            del recorder
                    records.append(record)
                    write_json(args.out/"progress.json",dict(processed=len(records),total=len(eligible),
                                accepted=sum(x.get("accepted",False) for x in records),
                                newly_accepted=sum(x.get("accepted",False) and not x["reused_pilot"] for x in records),
                                last=record))
                    monitor.log(len(records),{"data/accepted":sum(x.get("accepted",False) for x in records),
                                              "data/rejected":sum(not x.get("accepted",False) for x in records)},
                                note=identifier+("：复用已通过样片" if record["reused_pilot"] else "：通过" if record["accepted"] else "：未通过，标签为0"))
                    print(json.dumps(dict(case_id=identifier,processed=len(records),total=len(eligible),
                                          accepted=record["accepted"],reused=record["reused_pilot"],
                                          teacher_actions=record.get("teacher_actions"),error=record.get("error","")),
                                     ensure_ascii=False),flush=True)
            finally:env.close()
        verify_frozen_weights()
        if file_digest(MANIFEST)!=protocol["formal_manifest_sha256"]:
            raise ValueError("正式训练示教清单被改写。")
        accepted=[x for x in records if x.get("accepted")]
        rows=manifest_rows(records);write_manifest(args.out,rows)
        result=dict(candidates_audited=73,eligible_contexts=len(eligible),
                    processed=len(records),accepted=len(accepted),rejected=len(records)-len(accepted),
                    reused_pilots=sum(x["reused_pilot"] for x in records),
                    newly_accepted=sum(not x["reused_pilot"] for x in accepted),
                    accepted_teacher_actions=sum(x["eligible_teacher_action_labels"] for x in accepted),
                    new_teacher_actions=sum(x["eligible_teacher_action_labels"] for x in accepted if not x["reused_pilot"]),
                    by_type=dict(Counter(x["failure_type"] for x in accepted)),
                    by_task=dict(Counter(str(x["case"]["task"]) for x in accepted)),
                    distinct_accepted_origins=len({(x["case"]["task"],x["origin"]["init"]) for x in accepted}),
                    seconds=time.perf_counter()-start,records=records,
                    formal_training_manifest_unchanged=True,frozen_weights_unchanged=True,
                    promoted_to_formal_training=False,training_started=False,shutdown_requested=False)
        write_json(args.out/"summary.json",result)
        monitor.finish("done",summary={key:value for key,value in result.items() if key!="records"})
        print(json.dumps({key:value for key,value in result.items() if key!="records"},ensure_ascii=False),flush=True)
    except Exception as exc:
        write_json(args.out/"failure.json",dict(error=str(exc),records=records))
        monitor.finish("failed",summary=dict(error=str(exc),training_started=False));raise


if __name__=="__main__":
    main()
