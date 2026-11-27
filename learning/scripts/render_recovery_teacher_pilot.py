"""把两条自动补抓老师样片导出为Windows双视角录像和中文审阅页；只读已采集结果，不运行仿真或训练。"""
import argparse
import html
import json
from pathlib import Path
import shutil

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/mnt/c/Windows/Fonts/msyh.ttc"
FPS = 10  # 原仿真20控制步/秒；逐观测一帧，因此视频为半速，便于核对。
COLORS = {"background": "#f1f0eb", "text": "#28342f", "good": "#276c5c",
          "history": "#85602e", "bad": "#a44136"}
LABELS = {1: "明确拿着：双指接触且相对稳定", 0: "明确空手：连续三帧无夹爪接触", -1: "证据不足或处于接触过渡"}


def fonts():
    """读取Windows现有中文字体，不安装依赖或从网络下载资源。"""
    return [ImageFont.truetype(FONT, size) for size in (26, 20, 17)]


def frame_panel(images, wrist, audit, summary, frame, font_set):
    """把同帧双视角、已执行命令和物理证据放在一起，明确旧历史不作监督。"""
    title, body, small = font_set
    canvas = Image.new("RGB", (1152, 816), COLORS["background"])
    draw = ImageDraw.Draw(canvas)
    task = summary["case"]["task"]
    history = frame <= summary["handoff_control_step"]
    actor = "旧失败现场：只作历史，不学这些动作" if history else "自动老师接管：验证正确补抓动作"
    color = COLORS["history"] if history else COLORS["good"]
    draw.text((24, 15), f"补抓老师样片  任务{task} / 起点{summary['origin']['init']}", font=title, fill=COLORS["text"])
    draw.text((24, 57), actor, font=body, fill=color)
    draw.text((24, 90), f"观测 {frame}/{len(images)-1}    仿真时间 {frame/20:.2f} 秒    录像半速",
              font=small, fill=COLORS["text"])
    canvas.paste(Image.fromarray(images[frame]).resize((512,512)), (24,150))
    canvas.paste(Image.fromarray(wrist[frame]).resize((512,512)), (616,150))
    draw.text((24, 122), "固定相机：主模型原观测", font=small, fill=COLORS["text"])
    draw.text((616, 122), "腕部相机：持物判断器原观测", font=small, fill=COLORS["text"])
    phase = "尚未执行动作" if frame == 0 else str(audit["action_phase"][frame-1])
    command = "无前动作" if frame == 0 else ("合爪" if audit["actions"][frame-1,6] > 0 else "张开夹爪")
    width = float(abs(audit["states"][frame,6] - audit["states"][frame,7]) * 100)
    held = int(audit["holding_labels"][frame])
    supported = "是" if audit["success"][frame] else "否"
    draw.text((24, 681), f"当前过程：{phase}；上一步命令：{command}；实际开距：{width:.2f}厘米",
              font=body, fill=COLORS["text"])
    draw.text((24, 716), f"物理核验：{LABELS[held]}；环境放盘条件：{supported}", font=body, fill=COLORS["text"])
    result = "通过完整验收" if summary["accepted"] else "未通过，不作正确动作标签"
    draw.text((24, 751), f"整条样片：{result}。物体真值仅供老师与离线核验，不进模型输入。", font=small,
              fill=COLORS["good"] if summary["accepted"] else COLORS["bad"])
    draw.text((24, 780), "即使环境先报成功，也继续录完实际松爪、撤手与稳定尾段。", font=small, fill=COLORS["text"])
    return np.asarray(canvas)


def actual_release_frame(summary):
    """独立读实际开爪事件，不因撤离未达标就错误地写成尚未松爪。"""
    events=[event for event in summary["release_events"]
            if event["open_action_index"] >= summary["handoff_control_step"]
            and event["release_frame"] is not None]
    return events[-1]["release_frame"] if events else None


def key_frames(summary):
    """选接管、重新拿起、放盘、实际开爪、撤离和末帧，缺失事件明确标出。"""
    last = summary["observations"] - 1
    return [("失败现场 / 老师接管前", summary["handoff_control_step"]),
            ("老师首次确认拿起", summary["first_teacher_held_frame"]),
            ("首次环境放盘", None),
            ("实际开爪确认", actual_release_frame(summary)),
            ("稳定撤离确认", summary["accepted_withdraw_frame"]),
            ("完整记录末帧", last)]


def contact_sheet(images, wrist, audit, summary, output):
    """生成六个关键时刻的并排画面，未达到的时刻留白而不是拿别帧冒充。"""
    title, body, small = fonts()
    points = key_frames(summary)
    successful = np.flatnonzero(audit["success"])
    points[2] = (points[2][0], int(successful[0]) if len(successful) else None)
    sheet = Image.new("RGB", (1296, 960), COLORS["background"])
    draw = ImageDraw.Draw(sheet)
    for index, (label, frame) in enumerate(points):
        x, y = (index % 3) * 432 + 12, (index // 3) * 480 + 10
        draw.text((x, y), label, font=body, fill=COLORS["text"])
        if frame is None:
            draw.text((x, y+180), "没有达到，不标完成", font=body, fill=COLORS["bad"])
            continue
        draw.text((x, y+32), f"真实控制步 {frame}", font=small, fill=COLORS["text"])
        sheet.paste(Image.fromarray(images[frame]).resize((320, 320)), (x, y+66))
        # 腕部图不覆盖固定图：两种视角分区排列，方便发现遮挡。
        sheet.paste(Image.fromarray(wrist[frame]).resize((80, 80)), (x+326, y+66))
        draw.text((x+326, y+154), "腕部", font=small, fill=COLORS["text"])
        held = int(audit["holding_labels"][frame])
        text = {1:"确认拿着",0:"确认空手",-1:"接触过渡 / 灰区"}[held]
        draw.text((x, y+400), text, font=small, fill=COLORS["text"])
        draw.text((x, y+433), "盘内："+("是" if audit["success"][frame] else "否"), font=small, fill=COLORS["text"])
    sheet.save(output)
    return points


def write_html(output, summaries):
    """生成仅查看录像和数字的本地中文页面，不提供训练或批量采集按钮。"""
    cards = []
    for summary in summaries:
        task = summary["case"]["task"]
        accepted = "通过" if summary["accepted"] else "未通过"
        detail = [
            f"老师接管前{summary['context_actions']}条动作：只作历史，正确动作标签为0条。",
            f"老师执行{summary['teacher_actions']}条动作，可用候选标签{summary['eligible_teacher_action_labels']}条。",
            f"重新拿起确认帧：{summary['first_teacher_held_frame']}；实际松爪帧：{actual_release_frame(summary)}；稳定撤离帧：{summary['accepted_withdraw_frame']}。",
            "物体真值只给离线老师与验收，未进入候选模型观测；本轮未训练。",
        ]
        if summary["error"]:
            detail.append("错误："+summary["error"])
        cards.append(f'<article><h2>任务{task}：{accepted}</h2><p>起点 {summary["origin"]["init"]}；固定相机与腕部相机同帧并排，录像半速。</p>'
                     f'<video controls preload="metadata" src="task{task}.mp4" poster="task{task}-overview.png"></video>'
                     + "".join("<p>"+html.escape(line)+"</p>" for line in detail)
                     + f'<p><a href="task{task}-overview.png">六个关键时刻</a> · <a href="task{task}-summary.json">完整证据与来源</a></p></article>')
    body = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>自动补抓老师：两条样片</title><style>
body{background:#f1f0eb;color:#28342f;font:17px/1.75 system-ui;margin:0}main{max-width:1120px;margin:40px auto;padding:0 22px}
h1{font-size:30px}h2{font-size:23px}article{border-top:1px solid #c9ccc4;padding:25px 0}video{width:100%;background:#222;border-radius:6px}
a{color:#276c5c}p{margin:.6em 0}.note{padding:16px;background:#e4e7df}
</style><main><h1>自动补抓老师：两个任务各一条样片</h1>
<p class="note">这是离线老师的能力验证，不是主模型补抓成功率。尚未批量采集、并入训练或重新训练。相机、机械臂与动作候选数据另存；物体坐标、接触和成功条件存放在审计文件。</p>
""" + "".join(cards) + "</main></html>"
    (output/"index.html").write_text(body,encoding="utf-8")


def main():
    """只读两个已完成样片，导出Windows和学习网站媒体副本，并核对复制摘要。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--windows-out",type=Path,required=True)
    parser.add_argument("--site-out",type=Path,required=True)
    args=parser.parse_args()
    result=json.loads((args.run/"summary.json").read_text())
    args.windows_out.mkdir(parents=True,exist_ok=True)
    args.site_out.mkdir(parents=True,exist_ok=True)
    font_set=fonts()
    for summary in result["cases"]:
        task=summary["case"]["task"]
        with np.load(args.run/f"task{task}/observations.npz",allow_pickle=False) as obs:
            images,wrist=obs["images"],obs["wrist_images"]
        with np.load(args.run/f"task{task}/audit.npz",allow_pickle=False) as raw:
            audit={key:raw[key] for key in ["states","actions","success","holding_labels","action_phase"]}
        video=args.windows_out/f"task{task}.mp4"
        with imageio.get_writer(video,fps=FPS,codec="libx264",quality=8,macro_block_size=16) as writer:
            for frame in range(len(images)):
                writer.append_data(frame_panel(images,wrist,audit,summary,frame,font_set))
        contact_sheet(images,wrist,audit,summary,args.windows_out/f"task{task}-overview.png")
        shutil.copy2(args.run/f"task{task}/summary.json",args.windows_out/f"task{task}-summary.json")
        print(f"已导出任务{task}双视角录像，{len(images)}帧，完整接管后尾段。",flush=True)
    for name in ("summary.json","protocol.json"):
        shutil.copy2(args.run/name,args.windows_out/name)
    write_html(args.windows_out,result["cases"])
    for path in args.windows_out.iterdir():
        if path.is_file():
            shutil.copy2(path,args.site_out/path.name)
            if path.read_bytes() != (args.site_out/path.name).read_bytes():
                raise IOError("网站与Windows副本不一致："+path.name)
    print(json.dumps(dict(windows=str(args.windows_out),site=str(args.site_out),
                          accepted=result["accepted"],samples=result["samples"]),ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
