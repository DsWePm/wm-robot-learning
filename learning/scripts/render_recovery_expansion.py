"""把补抓扩充数据逐条导出Windows双视角录像和可筛选审阅页；可随采集增量导出，不运行仿真或训练。"""
import argparse
import html
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import imageio_ffmpeg
import sys
import time

import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw

from collect_holding_contacts import file_digest,write_json
from collect_recovery_expansion import PILOT,augment_summary
from render_recovery_teacher_pilot import COLORS,FPS,contact_sheet,fonts,frame_panel

TYPES={"no_prior_confirmed_hold":"此前未确认拿稳，后来确认空手",
       "held_lost_while_close_command":"先稳定拿住，持续合爪命令期间失去接触",
       "held_reopened_then_empty":"先拿住，重新开爪后空手"}
KINDS={"control":"原动作＋旧BC，无主动扰动","translate":"既有位移扰动",
       "gripper":"既有夹爪扰动","corr_noise":"既有相关噪声","bc":"旧BC替换","random":"旧随机动作"}


def available_records(run,audit):
    """合并已原子写完的录制；任务尚未结束时也能导出，最终以各任务汇总为准。"""
    contexts=json.loads((audit/"contexts.json").read_text())
    by_file={x["source"]["file"]:x for x in contexts if x["eligible"]}
    records={}
    for source in json.loads((PILOT/"summary.json").read_text())["cases"]:
        key=source["case"]["failure_file"]
        if key in by_file:
            row=augment_summary(source,by_file[key],PILOT/f"task{source['case']['task']}",reused=True)
            records[row["case_id"]]=row
    for task in (34,38):
        folder=run/f"task{task}"
        summary=folder/"summary.json"
        if summary.exists():
            for row in json.loads(summary.read_text())["records"]:
                records[row["case_id"]]=row
        elif folder.exists():
            for p in folder.glob("task*-ep*/summary.json"):
                source=json.loads(p.read_text());key=source["case"]["failure_file"]
                row=augment_summary(source,by_file[key],p.parent,reused=False)
                records[row["case_id"]]=row
            for p in folder.glob("task*-ep*/collection-error.json"):
                row=json.loads(p.read_text());records[row["case_id"]]=row
    return sorted(records.values(),key=lambda x:(x["case"]["task"],x["case_id"])),all(
        (run/f"task{task}/summary.json").exists() for task in (34,38))


def copy_atomic(source,target):
    """复制完再替换目标，网页或用户不会读到半段视频。"""
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_suffix(target.suffix+".tmp")
    shutil.copy2(source,temporary);temporary.replace(target)


def render_record(record,output,site,font_set):
    """导出一条全程双视角录像，拒绝样片仍显示未通过，保持错误动作标签为0。"""
    identifier=record["case_id"]
    ready=output/(identifier+"-ready.json")
    if record.get("collection_failed_before_complete_record"):
        write_json(output/(identifier+"-summary.json"),record)
        copy_atomic(output/(identifier+"-summary.json"),site/(identifier+"-summary.json"))
        return False
    signature={**record["files"],"accepted":record["accepted"]}
    if ready.exists() and json.loads(ready.read_text())==signature:
        return True
    video=output/(identifier+".mp4");overview=output/(identifier+"-overview.png")
    if record["reused_pilot"]:
        old=Path("/mnt/e/Research/Job/videos/2026-11-26_recovery_teacher_pilot")
        task=record["case"]["task"]
        copy_atomic(old/f"task{task}.mp4",video)
        copy_atomic(old/f"task{task}-overview.png",overview)
    else:
        directory=Path(record["data_directory"])
        with np.load(directory/"observations.npz",allow_pickle=False) as raw:
            images,wrist=raw["images"],raw["wrist_images"]
        with np.load(directory/"audit.npz",allow_pickle=False) as raw:
            audit={key:raw[key] for key in ("states","actions","success","holding_labels","action_phase")}
        partial=video.with_name(video.stem+"-partial.mp4")
        with imageio.get_writer(partial,fps=FPS,codec="libx264",quality=8,macro_block_size=16,
                                output_params=["-threads","2"]) as writer:
            for frame in range(len(images)):
                panel=Image.fromarray(frame_panel(images,wrist,audit,record,frame,font_set))
                draw=ImageDraw.Draw(panel)
                draw.rectangle((16,8,1140,50),fill=COLORS["background"])
                draw.text((24,15),f"补抓扩充  {identifier} / 起点{record['origin']['init']}",
                          font=font_set[0],fill=COLORS["text"])
                writer.append_data(np.asarray(panel))
        partial.replace(video)
        contact_sheet(images,wrist,audit,record,overview)
    write_json(output/(identifier+"-summary.json"),record)
    for path in (video,overview,output/(identifier+"-summary.json")):
        copy_atomic(path,site/path.name)
    write_json(ready,signature)
    print(identifier,"录像已导出",("通过" if record["accepted"] else "未通过：不作标签"),flush=True)
    return True


def escape(value):
    """把来源与错误文字安全写入本地HTML，避免JSON中的符号破坏页面。"""
    return html.escape(str(value),quote=True)


def review_picks(records):
    """优先给出新恢复、持物后失去接触及未通过各一例，完整列表仍全部保留。"""
    new=[row for row in records if not row["reused_pilot"]]
    groups=[
        ("先看完整的新补抓示教",[row for row in new if row["accepted"] and row["failure_type"]=="no_prior_confirmed_hold"]),
        ("再看先拿稳、后来失去接触的恢复",[row for row in new if row["failure_type"]=="held_lost_while_close_command" and row["accepted"]]
         +[row for row in new if row["failure_type"]=="held_lost_while_close_command" and not row["accepted"]]),
        ("也看已松爪、撤离尚未达标的记录",[row for row in new if not row["accepted"]
         and any(event["release_frame"] is not None for event in row.get("release_events",[]))]
         +[row for row in new if not row["accepted"]]),
    ]
    picks=[];seen=set()
    for label,group in groups:
        for row in group:
            if row["case_id"] not in seen:
                seen.add(row["case_id"]);picks.append((label,row));break
    return picks


def make_review_reel(records,output,site,picks=None):
    """无重编码拼接三条代表录像供用户优先审阅，不新增或替换任何示教数据。"""
    if picks is None:
        picks=review_picks(records)
    if len(picks)!=3:
        return
    sources=[output/(row["case_id"]+".mp4") for _,row in picks]
    if not all(path.exists() for path in sources):
        return
    target=output/"review-selection.mp4"
    temporary=output/"review-selection-partial.mp4"
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",prefix="job-recovery-review-",suffix=".txt") as plan:
        for path in sources:
            plan.write("file '"+str(path)+"'"+chr(10))
        plan.flush()
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-y","-v","error",
                        "-f","concat","-safe","0","-i",plan.name,"-c","copy",
                        "-movflags","+faststart",str(temporary)],check=True)
    temporary.replace(target)
    info=dict(purpose="人工优先审阅合辑；原始分条录像与数据保留，不计为新增示教",
              cases=[dict(label=label,case_id=row["case_id"],frames=row["observations"]) for label,row in picks],
              frames=sum(row["observations"] for _,row in picks),
              seconds=sum(row["observations"] for _,row in picks)/FPS,
              sha256=file_digest(target))
    write_json(output/"review-selection.json",info)
    copy_atomic(target,site/target.name)
    copy_atomic(output/"review-selection.json",site/"review-selection.json")


def write_index(records,output,site,*,done,rendered):
    """生成按任务、失败类型和验收状态筛选的审阅页；明确这是老师数据而不是模型评估。"""
    cards=[]
    for row in records:
        identifier=row["case_id"];task=row["case"]["task"]
        state="通过" if row["accepted"] else "未通过"
        reused=row["reused_pilot"];kind=row["failure_type"]
        marker="复用原样片" if reused else "本批新采"
        media=(f'<video controls preload="none" src="{escape(identifier)}.mp4" poster="{escape(identifier)}-overview.png"></video>'
               if identifier in rendered else '<p>录像正在导出或该现场没有形成完整录制。</p>')
        details=(f'<p>任务{task}；原训练起点{escape(row.get("origin",{}).get("init","未知"))}；{escape(TYPES.get(kind,kind))}。</p>'
                 f'<p>失败前段来源：{escape(KINDS.get(row["source_kind"],row["source_kind"]))}。'
                 f'旧错误／扰动动作不作正确标签；本条可用老师动作：{row.get("eligible_teacher_action_labels",0)}条。</p>')
        if row.get("error"):
            details+=f'<p class="error">未通过原因：{escape(row["error"])}</p>'
        cards.append(f'<details class="sample" id="{escape(identifier)}" data-task="{task}" data-kind="{escape(kind)}" data-status="{str(row["accepted"]).lower()}">'
                     f'<summary>{escape(identifier)}　{state}　{marker}</summary>{details}{media}'
                     f'<p><a href="{escape(identifier)}-overview.png">六个关键时刻</a> · '
                     f'<a href="{escape(identifier)}-summary.json">来源、动作与验收事件</a></p></details>')
    accepted=sum(x["accepted"] for x in records)
    newly=sum(x["accepted"] and not x["reused_pilot"] for x in records)
    title="采集与录像导出完成" if done else "正在采集／导出，数字仍会更新"
    body="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>失败后重新抓取：扩充示教审阅</title><style>
body{background:#f1f0eb;color:#28342f;font:17px/1.7 system-ui;margin:0}main{max-width:1140px;margin:36px auto;padding:0 22px}
h1{font-size:30px}.note{background:#e2e7df;padding:16px}details{border-top:1px solid #c8cdc4;padding:16px 0}
summary{cursor:pointer;font-weight:600}video{width:100%;background:#222;margin:10px 0}select{font:inherit;margin:5px 15px 12px 0}
a{color:#276c5c}.error{color:#a44136}p{margin:.6em 0}.filters{margin:24px 0}
</style><main><h1>失败后重新抓取：扩充示教审阅</h1>
""" + f'<p>{title}。已形成记录{len(records)}/27；通过{accepted}条，其中本批新增通过{newly}条、原有样片2条；已导出录像{len(rendered)}条。</p>'
    if (output/"review-selection.mp4").exists():
        body+='<h2>优先审阅合辑（约1分19秒，半速）</h2><video controls preload="metadata" src="review-selection.mp4"></video>'
        body+='<p>顺序：完整新补抓成功 → 先持物再失去接触，老师未重新拿稳 → 已松爪但撤离未达标。原27条完整录像都保留在下方。</p>'
    picks=review_picks(records)
    if picks:
        body+='<h2>建议先看这几条</h2><ol>'
        for label,row in picks:
            state="通过" if row["accepted"] else "未通过，全部老师动作标签为0"
            body+=f'<li><a href="#{escape(row["case_id"])}">{escape(label)}：{escape(row["case_id"])}</a>（{state}）</li>'
        body+='</ol><p>点击后展开对应的全程双视角录像。下面保留全部通过与未通过样片。</p>'
    body+="""<p class="note">这批是离线自动老师示教。它能读取物体真值来演示补救；物体真值不进模型输入。
原9000主模型没有因此学会补抓。本批没有训练，也不是模型的恢复成功率。
73个旧候选已核对，27个满足接管条件；其中2条复用原样片，25个新现场各执行一次老师。
未通过的老师动作标签全部为0。</p>
<p>“此前未确认拿稳”表示没有满足过原三帧稳定持物条件，不能据此断言从未碰到碗。
“持续合爪期间失去接触”要求此前确实有稳定持物证据，之后合爪命令持续、最终连续三帧全夹爪无接触。</p>
<div class="filters"><label>任务 <select id="task"><option value="">全部</option><option>34</option><option>38</option></select></label>
<label>失败类型 <select id="kind"><option value="">全部</option><option value="no_prior_confirmed_hold">此前未确认拿稳</option>
<option value="held_lost_while_close_command">拿稳后失去接触</option><option value="held_reopened_then_empty">重新开爪后空手</option></select></label>
<label>验收 <select id="status"><option value="">全部</option><option value="true">通过</option><option value="false">未通过</option></select></label></div>
"""+"".join(cards)+"""
<script>
/** 按审阅者选定的任务、失败类型和验收结果筛选，页面不启动仿真或训练。 */
function filterSamples(){document.querySelectorAll('.sample').forEach(function(card){
card.hidden=['task','kind','status'].some(function(key){const value=document.getElementById(key).value;return value&&card.dataset[key]!==value;});});}
['task','kind','status'].forEach(function(key){document.getElementById(key).addEventListener('change',filterSamples);});
/** 片段链接展开指定录像卡片，方便用户直接审阅代表样片。 */
function revealSample(){const key=decodeURIComponent(location.hash.slice(1));const card=document.getElementById(key);
if(card){['task','kind','status'].forEach(function(name){document.getElementById(name).value='';});filterSamples();card.open=true;card.scrollIntoView({block:'start'});}}
window.addEventListener('hashchange',revealSample);revealSample();

</script></main></html>"""
    (output/"index.html").write_text(body,encoding="utf-8")
    copy_atomic(output/"index.html",site/"index.html")


def main():
    """随数据完成逐条导出，两个采集任务全部结束且录像齐全后结束；不创建自动化任务。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--audit",type=Path,required=True)
    parser.add_argument("--windows-out",type=Path,required=True)
    parser.add_argument("--site-out",type=Path,required=True)
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    args.windows_out.mkdir(parents=True,exist_ok=True);args.site_out.mkdir(parents=True,exist_ok=True)
    font_set=fonts()
    while True:
        records,done=available_records(args.run,args.audit)
        rendered=set()
        for row in records:
            if render_record(row,args.windows_out,args.site_out,font_set):
                rendered.add(row["case_id"])
            write_index(records,args.windows_out,args.site_out,done=False,rendered=rendered)
        if done:
            make_review_reel(records,args.windows_out,args.site_out)
        write_index(records,args.windows_out,args.site_out,done=done,rendered=rendered)
        write_json(args.windows_out/"video-index.json",records)
        copy_atomic(args.windows_out/"video-index.json",args.site_out/"video-index.json")
        if done or not args.watch:break
        time.sleep(2)
    print(json.dumps(dict(windows=str(args.windows_out),records=len(records),videos=len(rendered),done=done),ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
