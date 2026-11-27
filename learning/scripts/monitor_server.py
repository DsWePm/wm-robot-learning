"""提供本机训练监视接口，读取指标、检查进程并处理已有的暂停与恢复控制。

cd ~/Job/wm-robot-lab
    nohup bash scripts/run.sh python ~/Job/learning/scripts/monitor_server.py > outputs/monitor/server.log 2>&1 &
    # 然后在 Windows 的浏览器里打开 http://localhost:8765

    # 把旧格式的 train_wm 日志（接入记录器之前跑的）导入成监视数据：
    bash scripts/run.sh python ~/Job/learning/scripts/monitor_server.py --import-wm-log outputs/wm-v1/train_mse_seed0.log wm-v1/mse_seed0

接口：
  GET  /                     网页（monitor_page.html）
  GET  /api/state            全部运行的状态（进度、心跳、进程是否还在、最新一条指标）、队列（含是否在跑、暂停请求）、显卡占用
  GET  /api/metrics?run=ID   某个运行的全部指标记录
  POST /api/control          队列控制，JSON {"queue": 名字, "action": 下面之一}：
        pause_now      立即暂停（训练存好进度后停；评估直接停、恢复后重跑）
        pause_after    当前模型跑完（训练 + 评估）再暂停
        cancel_pause   撤回还没生效的暂停请求
        resume         继续：队列脚本不在跑就按登记的命令重新启动它（已完成的会跳过，暂停的训练从暂停处接着训）
只监听本机（127.0.0.1）；WSL2 会把端口转发到 Windows 的 localhost。
控制接口能启动进程，所以多两道防护：只接受 Host 是 localhost / 127.0.0.1 的请求（防 DNS 重绑定），
并且要带服务启动时随机生成、嵌在网页里的口令（别的网站的页面拿不到，也就没法替你点按钮）。"""
import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, "/home/denni/Job/learning/src")
from run_monitor import MONITOR_DIR, RunLogger, clear_pause, pause_requested, request_pause, update_queue

PAGE = Path(__file__).with_name("monitor_page.html")
TOKEN = secrets.token_hex(16)
PORT = [8765]
CHILDREN = []                                                   # 由网页“继续”启动的队列进程（要 poll 回收，否则退出后成僵尸、看起来还活着）
LOCK = threading.Lock()
QNAME = re.compile(r"^[\w.-]+$")


def pid_alive(pid):
    """回收已结束子进程，并检查给定进程编号是否仍存在。"""
    for p in CHILDREN[:]:
        if p.poll() is not None:                                # 回收已经退出的子进程
            CHILDREN.remove(p)
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def read_metrics(run_dir):
    """读取某次运行的 JSONL 曲线，忽略尚未写完整的记录。"""
    p = run_dir / "metrics.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass                                                # 正在写的最后一行
    return rows


def gpu_info():
    """读取显卡名称、利用率和显存信息，失败时返回可展示的缺省状态。"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip()
        name, util, used, total, temp = [x.strip() for x in out.split(",")]
        return {"name": name, "util": float(util), "mem_used": float(used), "mem_total": float(total), "temp": float(temp)}
    except Exception:
        return None


def state():
    """汇总现有运行、队列、进程和 GPU 信息为监视页面的数据响应。"""
    runs = []
    for meta_path in sorted(MONITOR_DIR.glob("**/meta.json")):
        try:
            m = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        rows = read_metrics(meta_path.parent)
        m["n_records"] = len(rows)
        m["last"] = rows[-1] if rows else None
        m["alive"] = m["status"] == "running" and pid_alive(m.get("pid"))
        if m["status"] == "running" and not m["alive"]:
            m["status"] = "interrupted"                        # 进程不在了却没写结束状态：被杀或崩溃
        runs.append(m)
    queues = []
    for qp in sorted(MONITOR_DIR.glob("queue_*.json")):
        try:
            q = json.loads(qp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        q["alive"] = bool(q.get("pid")) and pid_alive(q["pid"])
        q["pause_request"] = pause_requested(q["name"])
        q["can_resume"] = bool(q.get("cmd"))
        queues.append(q)
    return {"now": time.time(), "runs": runs, "queues": queues, "gpu": gpu_info()}


def control(name, action):
    """返回 (HTTP 状态码, 给网页看的说明)。"""
    if not QNAME.match(name or ""):
        return 400, "队列名不对"
    qp = MONITOR_DIR / f"queue_{name}.json"
    if not qp.exists():
        return 404, "没有这个队列"
    with LOCK:
        q = json.loads(qp.read_text(encoding="utf-8"))
        alive = bool(q.get("pid")) and pid_alive(q["pid"])
        if action in ("pause_now", "pause_after"):
            if not alive:
                return 409, "队列没在跑，不用暂停"
            request_pause(name, "now" if action == "pause_now" else "after_current")
            return 200, ("已发出立即暂停：正在训练的约 1 秒内存好进度后停，正在评估的几秒内停（恢复后重跑这一项）" if action == "pause_now"
                         else "已发出暂停请求：当前模型训练和评估完后、开始下一个之前停")
        if action == "cancel_pause":
            clear_pause(name)
            return 200, "已撤回暂停请求"
        if action == "resume":
            clear_pause(name)
            if alive:
                return 200, "队列本来就在跑（已撤回暂停请求）"
            cmd, cwd, log = q.get("cmd"), q.get("cwd"), q.get("log")
            if not cmd or not cwd or not log:
                return 409, "这个队列没有登记重新启动的命令，只能在终端里手动启动"
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(f"=== {time.strftime('%Y-%m-%d %H:%M')} 在监视网页上按了“继续”\n")
            fh = open(log, "a", encoding="utf-8")
            p = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                                 start_new_session=True)       # 新会话：监视服务关掉也不影响队列
            fh.close()
            CHILDREN.append(p)
            update_queue(name, paused=False, pid=p.pid, note="")
            return 200, f"已重新启动队列（进程 {p.pid}）"
    return 400, "不认识的操作"


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, ctype, code=200):
        """编码并发送指定状态码与内容类型的监视服务响应。"""
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _host_ok(self):
        """限制训练控制服务只接受本机主机名或回环地址。"""
        host = (self.headers.get("Host") or "").lower()
        return host in (f"localhost:{PORT[0]}", f"127.0.0.1:{PORT[0]}", "localhost", "127.0.0.1")

    def do_POST(self):
        """校验本机控制请求及令牌，执行既有暂停或恢复操作。"""
        u = urlparse(self.path)
        if u.path != "/api/control":
            self._send("not found", "text/plain", 404)
            return
        if not self._host_ok() or not secrets.compare_digest(self.headers.get("X-Monitor-Token", ""), TOKEN):
            self._send(json.dumps({"ok": False, "msg": "拒绝：只接受本机监视网页发来、带正确口令的请求（服务重启过的话，刷新一下网页再试）"},
                                  ensure_ascii=False), "application/json; charset=utf-8", 403)
            return
        try:
            n = min(int(self.headers.get("Content-Length", 0)), 10000)
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            code, msg = control(body.get("queue"), body.get("action"))
        except Exception as e:                                  # 不让一个坏请求弄崩服务
            code, msg = 500, f"出错：{e}"
        self._send(json.dumps({"ok": code == 200, "msg": msg}, ensure_ascii=False), "application/json; charset=utf-8", code)

    def do_GET(self):
        """提供监视页面、运行状态和单次运行曲线。"""
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            self._send(PAGE.read_text(encoding="utf-8").replace("__MONITOR_TOKEN__", TOKEN), "text/html; charset=utf-8")
        elif u.path == "/api/token":
            # 网页在服务重启后取新口令。别的网站的网页能发这个请求但读不到回应（浏览器的同源限制），
            # 再加上只认本机 Host（防 DNS 重绑定），所以口令不会泄漏出去
            if not self._host_ok():
                self._send("forbidden", "text/plain", 403)
                return
            self._send(json.dumps({"token": TOKEN}), "application/json")
        elif u.path == "/api/state":
            self._send(json.dumps(state(), ensure_ascii=False), "application/json; charset=utf-8")
        elif u.path == "/api/metrics":
            run = parse_qs(u.query).get("run", [""])[0]
            d = (MONITOR_DIR / run).resolve()
            if MONITOR_DIR.resolve() not in d.parents:          # 不许读监视目录以外的文件
                self._send('{"error": "bad run"}', "application/json", 400)
                return
            self._send(json.dumps(read_metrics(d), ensure_ascii=False), "application/json; charset=utf-8")
        else:
            self._send("not found", "text/plain", 404)

    def log_message(self, *args):
        """抑制高频轮询产生的默认 HTTP 访问日志。"""
        pass                                                    # 不刷屏


LINE = re.compile(r"步 (\d+)：训练 ([\d.]+)（画面 ([\d.]+) 状态 ([\d.]+) 意图 ([\d.]+)） 验证 ([\d.]+)（([\d.]+) / ([\d.]+) / ([\d.]+)）(\*?)\s+([\d.]+) 分")


def import_wm_log(log_path, run_id, total=30000, copy_img=None):
    """把 train_wm.py 接入记录器之前的文本日志转成监视数据（一次性）。"""
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    mon = RunLogger(run_id, total=total, unit="步", group=run_id.split("/")[0], meta={"imported_from": str(log_path)})
    t_end = Path(log_path).stat().st_mtime
    rows = [m.groups() for m in LINE.finditer(text)]
    mins = [float(r[10]) for r in rows]
    mon.meta["start_time"] = t_end - (mins[-1] * 60 if mins else 0)
    best, last_t, last_s = float("inf"), 0.0, 0
    for g in rows:
        step = int(g[0])
        dyn = float(g[6]) + float(g[7])
        best = min(best, dyn)
        t = float(g[10]) * 60
        metrics = {"train/total": g[1], "train/img": g[2], "train/state": g[3], "train/intent": g[4],
                   "val/total": g[5], "val/img": g[6], "val/state": g[7], "val/intent": g[8], "val/dyn": dyn,
                   "steps_per_sec": (step - last_s) / max(t - last_t, 1e-6)}
        if copy_img:
            metrics["copy/img"] = copy_img
        row = {"step": step, "time": t, "metrics": {k: float(v) for k, v in metrics.items()}, "note": "动力学验证损失创新低" if g[9] else ""}
        with open(mon.metrics_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        last_t, last_s = t, step
    done = "早停" in text or '"best_val_dyn"' in text
    mon.meta["current"] = int(rows[-1][0]) if rows else 0
    mon.meta["pid"] = None
    if done:
        mon.finish("early_stopped" if "早停" in text else "done", summary={"best_val_dyn": round(best, 5)})
    else:
        mon.finish("interrupted")
    print(f"导入 {len(rows)} 条记录 → {mon.dir}")


def main():
    """组织本文件执行流程：提供本机训练监视接口，读取指标、检查进程并处理已有的暂停与恢复控制。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--import-wm-log", nargs=2, metavar=("LOG", "RUN_ID"))
    ap.add_argument("--copy-img", type=float, default=None)
    a = ap.parse_args()
    if a.import_wm_log:
        import_wm_log(*a.import_wm_log, copy_img=a.copy_img)
        return
    MONITOR_DIR.mkdir(parents=True, exist_ok=True)
    PORT[0] = a.port
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"监视网页：http://localhost:{a.port}（数据目录 {MONITOR_DIR}）", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
