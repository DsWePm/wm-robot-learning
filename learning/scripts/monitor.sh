#!/bin/bash
# 启动训练监视网页（已经在跑就不重复启动），然后在 Windows 的浏览器里打开 http://localhost:8765
#   bash ~/Job/learning/scripts/monitor.sh          # 启动
#   bash ~/Job/learning/scripts/monitor.sh stop     # 停止（由网页“继续”启动的训练队列不受影响）
#   bash ~/Job/learning/scripts/monitor.sh restart  # 改了服务或网页代码后重启
# 数据来自 wm-robot-lab/outputs/monitor/（训练、评估脚本通过 learning/src/run_monitor.py 的 RunLogger 写入）。
cd ~/Job/wm-robot-lab
mkdir -p outputs/monitor
if [ "${1:-}" = stop ] || [ "${1:-}" = restart ]; then
  pkill -f '[m]onitor_server.py' && echo "已停止" || echo "没有在运行"
  [ "${1:-}" = stop ] && exit 0
  sleep 1
fi
if pgrep -f '[m]onitor_server.py' >/dev/null; then
  echo "已经在运行：http://localhost:8765"
else
  nohup bash scripts/run.sh python ~/Job/learning/scripts/monitor_server.py > outputs/monitor/server.log 2>&1 &
  sleep 3
  cat outputs/monitor/server.log
fi
