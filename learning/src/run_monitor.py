"""记录训练与评估指标、运行状态和队列控制请求，供监视服务读取。

监视网页（learning/scripts/monitor_server.py）读这些文件画图、估计剩余时间。以后的训练、复训、闭环评估都用这一个接口。

用法：
    from run_monitor import RunLogger
    mon = RunLogger("wm-v1/mse_seed0", total=30000, unit="步", group="wm-v1",
                    meta={"variant": "mse", "seed": 0, "说明": "WM 第一版主模型"})
    for step in ...:
        ...
        mon.progress(step)                                     # 每步或每隔几步调用，开销很小（最多每 5 秒写一次文件）
        if step % 500 == 0:
            mon.log(step, {"train/img": 0.04, "val/img": 0.039, "lr": 3e-4}, note="验证损失变好")
    mon.finish("done", summary={"best_step": 8000})        # 或 "early_stopped" / "failed"

文件：
  meta.json      run_id、组、开始时间、总量 total 与单位、状态（running / done / early_stopped / failed）、当前进度、心跳时间、额外说明
  metrics.jsonl  每行一次记录：{"step": …, "time": 秒, "metrics": {名字: 数值}, "note": …}
指标命名约定（网页据此分图）：“分区/指标”，例如 train/img 与 val/img 画在同一张“img”图里；没有斜杠的（如 lr、success_rate）单独一张图。
队列：register_queue(名字, [run_id, …]) 写 queue_<名字>.json，网页据此显示“排队中 / 运行中 / 完成”。

暂停（网页上的按钮）：网页写 control_<队列>.json = {"pause": "now" | "after_current"}。
  - "now"：正在训练的脚本每隔几十步调用 pause_requested()，看到 "now" 就把续训需要的东西存盘、以退出码 75（PAUSE_EXIT）退出；
    评估脚本看到 "now" 直接以 75 退出（结果没写，恢复后重跑，评估只要几分钟）。
  - "after_current"：训练、评估都不管，队列脚本在开始下一个模型之前停。
  队列脚本由环境变量 RUN_MONITOR_QUEUE 告诉子进程自己属于哪个队列；不在队列里跑的脚本 pause_requested() 永远是 None。"""
import json
import os
import time
from pathlib import Path

MONITOR_DIR = Path(os.environ.get("RUN_MONITOR_DIR", "/home/denni/Job/wm-robot-lab/outputs/monitor"))
PAUSE_EXIT = 75                                                 # 约定的“已暂停”退出码（sysexits 里的 EX_TEMPFAIL：临时停下，可以再来）
PAUSE_MODES = ("now", "after_current")


def _write_json(path, obj):
    """先写临时 JSON 再替换目标文件，避免监视服务读到不完整状态。"""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)                                           # 先写临时文件再改名：网页读到的永远是完整文件


class RunLogger:
    def __init__(self, run_id, total, unit="步", group="", meta=None, root=MONITOR_DIR, resume=False, elapsed=0.0, current=0):
        """resume=True：接着上次暂停的运行写（保留旧曲线）；elapsed 是暂停前已经用掉的秒数，current 是暂停时的进度，
        这样“已用时间”、速度、剩余时间都不会因为暂停而错乱（暂停期间不计时）。"""
        self.dir = Path(root) / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path, self.metrics_path = self.dir / "meta.json", self.dir / "metrics.jsonl"
        if not resume and self.metrics_path.exists():
            self.metrics_path.unlink()                          # 同名重跑：清掉旧曲线
        now = time.time()
        self.meta = {"run_id": run_id, "group": group, "status": "running", "start_time": now - elapsed, "heartbeat": now,
                     "total": total, "unit": unit, "current": current, "pid": os.getpid(), "meta": meta or {}, "summary": {}}
        if resume:
            self.meta["resumed_at"] = now
        self._last_write = 0.0
        _write_json(self.meta_path, self.meta)

    def progress(self, current, force=False):
        """记录当前进度、总步数及可选的运行说明。"""
        self.meta["current"], self.meta["heartbeat"] = current, time.time()
        if force or self.meta["heartbeat"] - self._last_write > 5:
            _write_json(self.meta_path, self.meta)
            self._last_write = self.meta["heartbeat"]

    def log(self, step, metrics, note=""):
        """追加一条带时间和训练步数的指标记录，供网页绘制曲线。"""
        row = {"step": step, "time": time.time() - self.meta["start_time"],
               "metrics": {k: float(v) for k, v in metrics.items() if v is not None}, "note": note}
        with open(self.metrics_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.progress(step, force=True)

    def update_meta(self, **kv):
        """合并运行元信息并写回监视文件。"""
        self.meta["meta"].update(kv)
        _write_json(self.meta_path, self.meta)

    def finish(self, status="done", summary=None):
        """记录结束状态与结果字段，标明本次运行已结束。"""
        self.meta["status"], self.meta["end_time"] = status, time.time()
        self.meta["summary"] = summary or {}
        self.progress(self.meta["current"], force=True)


def register_queue(name, run_ids, root=MONITOR_DIR, note="", pid=None, cmd=None, cwd=None, log=None):
    """pid：队列脚本自己的进程号（网页据此判断队列还在不在跑）；cmd / cwd / log：网页“继续”按钮重新启动队列用的命令、目录、日志。"""
    Path(root).mkdir(parents=True, exist_ok=True)
    _write_json(Path(root) / f"queue_{name}.json", {"name": name, "runs": list(run_ids), "created": time.time(), "note": note,
                                                    "pid": pid, "cmd": cmd, "cwd": cwd, "log": log, "paused": False})


def update_queue(name, root=MONITOR_DIR, **kv):
    """更新指定训练队列的运行状态和附加字段。"""
    p = Path(root) / f"queue_{name}.json"
    q = json.loads(p.read_text(encoding="utf-8"))
    q.update(kv)
    _write_json(p, q)


def control_path(queue, root=MONITOR_DIR):
    """返回指定队列的控制请求文件位置。"""
    return Path(root) / f"control_{queue}.json"


def request_pause(queue, mode, root=MONITOR_DIR):
    """写入立即暂停或当前任务后暂停的请求，供训练进程轮询。"""
    assert mode in PAUSE_MODES, mode
    _write_json(control_path(queue, root), {"pause": mode, "time": time.time()})


def clear_pause(queue, root=MONITOR_DIR):
    """清除指定队列已有的暂停请求。"""
    control_path(queue, root).unlink(missing_ok=True)


def pause_requested(queue=None, root=MONITOR_DIR):
    """当前有没有暂停请求：返回 "now" / "after_current" / None。queue 不给就用环境变量 RUN_MONITOR_QUEUE。"""
    queue = queue or os.environ.get("RUN_MONITOR_QUEUE")
    if not queue:
        return None
    try:
        mode = json.loads(control_path(queue, root).read_text(encoding="utf-8")).get("pause")
    except (OSError, json.JSONDecodeError):
        return None
    return mode if mode in PAUSE_MODES else None


if __name__ == "__main__":
    # 命令行（给队列脚本用）：
    #   python run_monitor.py queue <名字> [--pid P --cmd 命令 --cwd 目录 --log 日志] <run_id> …   登记队列
    #   python run_monitor.py pause-mode <名字>                                                    打印 now / after_current / 空
    #   python run_monitor.py mark-paused <名字> <说明>                                            队列标为已暂停，并清掉暂停请求
    import argparse
    import shlex
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["queue", "pause-mode", "mark-paused"])
    ap.add_argument("name")
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--pid", type=int)
    ap.add_argument("--cmd")
    ap.add_argument("--cwd")
    ap.add_argument("--log")
    a = ap.parse_intermixed_args()                              # 选项夹在位置参数中间也能认（普通 parse_args 会把后面的 run_id 当成多余参数）
    if a.action == "queue":
        if a.pid:
            clear_pause(a.name)                                 # 队列重新启动：之前没生效的暂停请求作废
        register_queue(a.name, a.rest, pid=a.pid, cmd=shlex.split(a.cmd) if a.cmd else None, cwd=a.cwd, log=a.log)
        print(f"已登记队列 {a.name}：{len(a.rest)} 个任务")
    elif a.action == "pause-mode":
        print(pause_requested(a.name) or "")
    else:
        update_queue(a.name, paused=True, paused_at=time.time(), note=" ".join(a.rest), pid=None)
        clear_pause(a.name)
        print(f"队列 {a.name} 已暂停")
