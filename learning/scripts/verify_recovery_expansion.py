"""合并两个任务的补抓采集结果，按原物理规则逐条独立核验并输出单独训练教材清单；不训练。"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np

LEARNING=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LEARNING/"src"))

from collect_holding_contacts import file_digest,write_json,read_rows
from collect_recovery_expansion import manifest_rows,write_manifest,verify_frozen_weights
from collect_recovery_teacher_pilot import CRITERIA,MANIFEST,ORIGINS,CHALLENGE
from holding_labels import causal_holding_labels
from route_one_subgoals import select_release_subgoals


def load_physical(path):
    """读取审计数组用于重算，不使用汇总里的通过标记代替证据。"""
    with np.load(path,allow_pickle=False) as data:
        return {name:data[name] for name in data.files}


def verify_record(record):
    """重算接触持物、实际松爪撤离及监督掩码，核对完整前段不会变成正确标签。"""
    if record.get("collection_failed_before_complete_record"):
        if record["accepted"] or record["eligible_teacher_action_labels"]:
            raise ValueError("没有完整录制的采集错误不能进入正确教材。")
        return dict(case_id=record["case_id"],accepted=False,recorded=False,error=record["error"])
    directory=Path(record["data_directory"])
    for name,digest in record["files"].items():
        if file_digest(directory/name)!=digest:
            raise ValueError("数据摘要不一致："+record["case_id"]+"/"+name)
    with np.load(directory/"observations.npz",allow_pickle=False) as data:
        allowed={"images","wrist_images","states","actions","action_supervision_mask"}
        if set(data.files)!=allowed:
            raise ValueError("模型候选数据含白名单外字段。")
        states,actions,mask=data["states"],data["actions"],data["action_supervision_mask"]
        for camera in ("images","wrist_images"):
            image=data[camera]
            if image.shape!=(len(states),256,256,3) or image.dtype!=np.uint8:
                raise ValueError("相机尺寸或观测数量不一致。")
    audit=load_physical(directory/"audit.npz")
    frames=len(states);handoff=record["handoff_control_step"]
    if states.shape!=(len(actions)+1,8) or actions.shape[1:]!=(7,) or frames!=record["observations"]:
        raise ValueError("动作／观测时间对齐失败。")
    if not np.isfinite(states).all() or not np.isfinite(actions).all() or (abs(actions)>1).any():
        raise ValueError("动作或状态非有限，或动作越界。")
    np.testing.assert_array_equal(states,audit["states"])
    np.testing.assert_array_equal(actions,audit["actions"])
    if len(actions)>300 or len(mask)!=len(actions) or mask.dtype!=bool:
        raise ValueError("原总上限或监督掩码不符合协议。")
    labels=causal_holding_labels(audit,record["geometry"])
    np.testing.assert_array_equal(labels["labels"],audit["holding_labels"])
    np.testing.assert_array_equal(labels["any_gripper_contact"],audit["any_gripper_contact"])
    if int(labels["labels"][handoff])!=0:
        raise ValueError("接管前必须有连续三帧明确空手证据。")
    prior=np.flatnonzero(labels["labels"][:handoff]==1)
    last=int(prior[-1]) if len(prior) else None
    closed=bool(np.all(actions[last:handoff,6]>0)) if last is not None else False
    failure_type=("held_lost_while_close_command" if closed else "held_reopened_then_empty") if last is not None else "no_prior_confirmed_hold"
    if failure_type!=record["failure_type"]:
        raise ValueError("失败类型不符合接管前的因果持物证据。")
    keys=audit["obj_keys"].tolist();bowl=audit["objects"][:,keys.index("akita_black_bowl_1_pos")]
    plate=audit["objects"][:,keys.index("plate_1_pos")]
    release=select_release_subgoals(states[:,:3],bowl,plate,audit["success"],
                                   abs(states[:,6]-states[:,7]),actions[:,6],CRITERIA)
    events=[x for x in release.events if x["open_action_index"]>=handoff and x["withdraw_frame"] is not None]
    held=np.flatnonzero((labels["labels"]==1)&(np.arange(frames)>handoff))
    empty_transport=[]
    if len(held) and record["teacher"]:
        source_open=record["teacher"]["final_open_action"]
        for frame in range(int(held[0])+1,frames):
            source=int(audit["action_source_index"][frame-1])
            if (labels["labels"][frame]==0 and 0<=source<source_open
                    and np.all(actions[max(handoff,frame-3):frame,6]>0)
                    and not audit["success"][frame]):
                empty_transport.append(frame)
    physical_accept=not record["error"] and len(held)>0 and bool(events) and not empty_transport
    if bool(physical_accept)!=record["accepted"]:
        raise ValueError("原始证据重算与整条样片验收不一致："+record["case_id"])
    actor=audit["action_actor"]
    expected=(actor=="teacher")&record["accepted"]
    np.testing.assert_array_equal(mask,expected)
    if mask[:handoff].any() or (actor[:handoff]!="historical_context").any() or (actor[handoff:]!="teacher").any():
        raise ValueError("旧失败动作被误当老师，或掩码越过接管边界。")
    if int(mask.sum())!=record["eligible_teacher_action_labels"]:
        raise ValueError("正确动作标签计数不一致。")
    row=dict(case_id=record["case_id"],accepted=record["accepted"],recorded=True,
             context_actions=handoff,teacher_actions=len(actions)-handoff,
             eligible_teacher_action_labels=int(mask.sum()),supervised_context_actions=int(mask[:handoff].sum()),
             holding_labels_recomputed=True,model_data_has_no_privileged_fields=True,
             action_observation_alignment=True,reused_pilot=record["reused_pilot"])
    if record["accepted"]:
        event=events[-1];withdraw=event["withdraw_frame"];opened=event["release_frame"]
        if frames-1-withdraw<3:
            raise ValueError("撤离确认后缺少原三帧尾段。")
        row.update(release_frame=opened,withdraw_frame=withdraw,
                   tail_observations=frames-1-withdraw,
                   bowl_drift_since_release_mm=float(np.linalg.norm(bowl[opened:]-bowl[opened],axis=1).max()*1000),
                   all_supported_after_release=bool(audit["success"][opened:].all()))
    else:
        row.update(error=record["error"],empty_transport_frames=empty_transport,
                   release_events=list(release.events))
    return row


def main():
    """合并固定两任务完整结果，核验所有通过和失败录制，再输出独立可追溯清单。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--audit",type=Path,required=True)
    args=parser.parse_args()
    children=[json.loads((args.run/f"task{task}/summary.json").read_text()) for task in (34,38)]
    protocols=[json.loads((args.run/f"task{task}/protocol.json").read_text()) for task in (34,38)]
    contexts=json.loads((args.audit/"contexts.json").read_text())
    records=[record for child in children for record in child["records"]]
    origins=read_rows(ORIGINS)
    by_file={row["file"]:row for row in origins}
    protected={task:{int(row["init"]) for row in origins if int(row["task"])==task
                     and row["split"] in ("val","test")}|CHALLENGE[task] for task in (34,38)}
    for record in records:
        source=by_file[record["case"]["failure_file"]]
        task=int(source["task"])
        if source["split"]!="train" or int(source["init"]) in protected[task]:
            raise ValueError("新增失败起点进入受保护分区。")
    expected={x["source"]["file"] for x in contexts if x["eligible"]}
    actual={x["case"]["failure_file"] for x in records}
    if actual!=expected or len(records)!=len(expected):
        raise ValueError("未完整处理全部合格现场，或重复处理同一分支。")
    for protocol in protocols:
        if file_digest(MANIFEST)!=protocol["formal_manifest_sha256"]:
            raise ValueError("原正式43／10示教清单被改写。")
    verification=[]
    for record in records:
        verification.append(verify_record(record))
        print(record["case_id"],"完整核验通过",flush=True)
    weights=verify_frozen_weights()
    accepted=[x for x in records if x["accepted"]]
    new=[x for x in accepted if not x["reused_pilot"]]
    result=dict(candidates_audited=73,eligible_contexts=len(expected),processed=len(records),
                accepted=len(accepted),rejected=len(records)-len(accepted),
                reused_pilots=sum(x["reused_pilot"] for x in records),newly_accepted=len(new),
                accepted_teacher_actions=sum(x["eligible_teacher_action_labels"] for x in accepted),
                new_teacher_actions=sum(x["eligible_teacher_action_labels"] for x in new),
                accepted_context_actions=sum(x["context_actions"] for x in accepted),
                by_type=dict(Counter(x["failure_type"] for x in accepted)),
                new_by_type=dict(Counter(x["failure_type"] for x in new)),
                by_task=dict(Counter(str(x["case"]["task"]) for x in accepted)),
                distinct_accepted_origins=len({(x["case"]["task"],x["origin"]["init"]) for x in accepted}),
                source_kinds=dict(Counter(x["source_kind"] for x in accepted)),
                new_teacher_attempts=sum(not x["reused_pilot"] for x in records),
                seconds_by_task={str(task):child["seconds"] for task,child in zip((34,38),children)},
                records=records,frozen_weights_unchanged=True,formal_training_manifest_unchanged=True,
                promoted_to_formal_training=False,training_started=False,shutdown_requested=False)
    protocol=dict(authorization="用户批准全部73候选核对，合格现场全部补充示教。",
                  merged_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                  children=[str(args.run/f"task{task}/protocol.json") for task in (34,38)],
                  audit=str(args.audit),audit_sha256=file_digest(args.audit/"contexts.json"),
                  frozen_weights_sha256=weights,verifier_sha256=file_digest(Path(__file__)),
                  training_started=False,shutdown_requested=False)
    write_json(args.run/"protocol.json",protocol);write_json(args.run/"summary.json",result)
    write_json(args.run/"verification.json",dict(records=verification,all_checks_passed=True,
               old_context_supervised_actions=sum(x.get("supervised_context_actions",0) for x in verification),
               frozen_weights_unchanged=True,formal_manifest_unchanged=True,training_started=False))
    write_manifest(args.run,manifest_rows(records))
    target=LEARNING/"data/manifests/route-one-recovery-20261127.csv"
    if target.exists() and target.read_bytes()!=(args.run/"candidate-training-manifest.csv").read_bytes():
        raise ValueError("同名补抓清单内容不同，不能覆盖。")
    target.write_bytes((args.run/"candidate-training-manifest.csv").read_bytes())
    print(json.dumps({key:value for key,value in result.items() if key!="records"},ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
