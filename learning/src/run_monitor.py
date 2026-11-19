"""训练／评估的通用记录接口：任何脚本把进度和指标写到 wm-robot-lab/outputs/monitor/<run_id>/，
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
"""
import json
import os
import time
from pathlib import Path

MONITOR_DIR = Path(os.environ.get("RUN_MONITOR_DIR", "/home/denni/Job/wm-robot-lab/outputs/monitor"))


def _write_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)                                           # 先写临时文件再改名：网页读到的永远是完整文件


class RunLogger:
    def __init__(self, run_id, total, unit="步", group="", meta=None, root=MONITOR_DIR, resume=False):
        self.dir = Path(root) / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path, self.metrics_path = self.dir / "meta.json", self.dir / "metrics.jsonl"
        if not resume and self.metrics_path.exists():
            self.metrics_path.unlink()                          # 同名重跑：清掉旧曲线
        now = time.time()
        self.meta = {"run_id": run_id, "group": group, "status": "running", "start_time": now, "heartbeat": now,
                     "total": total, "unit": unit, "current": 0, "pid": os.getpid(), "meta": meta or {}, "summary": {}}
        self._last_write = 0.0
        _write_json(self.meta_path, self.meta)

    def progress(self, current, force=False):
        self.meta["current"], self.meta["heartbeat"] = current, time.time()
        if force or self.meta["heartbeat"] - self._last_write > 5:
            _write_json(self.meta_path, self.meta)
            self._last_write = self.meta["heartbeat"]

    def log(self, step, metrics, note=""):
        row = {"step": step, "time": time.time() - self.meta["start_time"],
               "metrics": {k: float(v) for k, v in metrics.items() if v is not None}, "note": note}
        with open(self.metrics_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.progress(step, force=True)

    def update_meta(self, **kv):
        self.meta["meta"].update(kv)
        _write_json(self.meta_path, self.meta)

    def finish(self, status="done", summary=None):
        self.meta["status"], self.meta["end_time"] = status, time.time()
        self.meta["summary"] = summary or {}
        self.progress(self.meta["current"], force=True)


def register_queue(name, run_ids, root=MONITOR_DIR, note=""):
    Path(root).mkdir(parents=True, exist_ok=True)
    _write_json(Path(root) / f"queue_{name}.json", {"name": name, "runs": list(run_ids), "created": time.time(), "note": note})


if __name__ == "__main__":
    # 命令行登记队列：python run_monitor.py queue <名字> <run_id> …
    import sys
    if len(sys.argv) >= 3 and sys.argv[1] == "queue":
        register_queue(sys.argv[2], sys.argv[3:])
        print(f"已登记队列 {sys.argv[2]}：{len(sys.argv) - 3} 个任务")
