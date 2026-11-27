#!/bin/bash
# 历史 WM v1 训练队列，仅供复现旧实验；当前路线一使用 train_route_one.py。
# WM 第一版的训练队列（进度可在监视网页 http://localhost:8765 查看）：一次只训一个（实测两个并行合计 17.4 步/秒，
# 单独一个 20.8 步/秒，并行反而慢），每个训完立刻评估（评估不与训练同时跑，避免显存溢出拖慢）；最后评估 3 个种子的集成（W9）。
#   cd ~/Job/wm-robot-lab && nohup bash ~/Job/learning/scripts/run_wm_queue.sh >> outputs/wm-v1/queue.log 2>&1 &
# 已有 ckpt / 评估结果的会跳过，所以中断后重新运行即可续上（也可以在监视网页上按“继续”）。
# 暂停（监视网页上的按钮，见 learning/src/run_monitor.py）：
#   立即暂停：训练存好续训文件后以退出码 75 退出、评估直接以 75 退出，队列随即标为“已暂停”并退出；
#   当前模型跑完再暂停：在开始下一个模型之前停。
set -u
cd ~/Job/wm-robot-lab
OUT=outputs/wm-v1
REP=$HOME/Job/learning/reports/wm-v1
QNAME=wm-v1
export RUN_MONITOR_QUEUE=$QNAME                               # 训练 / 评估脚本据此读本队列的暂停请求
MON="python3 $HOME/Job/learning/src/run_monitor.py"          # 只用标准库，系统的 python3 就够
PAUSED=75
JOBS=("mse 1" "mse 2" "demo_only 0" "demo_only 1" "demo_only 2" "diffusion 0" "diffusion 1" "diffusion 2" "delta 0" "delta 1" "delta 2")
EV="bash scripts/run.sh python $HOME/Job/learning/scripts/eval_wm.py"

# 将历史 WM v1 队列标为暂停后结束队列进程，不终止其他独立任务。
stop_paused() {                                               # 标为已暂停并退出
  echo "$(date +%H:%M) 已暂停：$1"
  $MON mark-paused $QNAME "$1"
  exit 0
}
# 在已约定的任务边界检查暂停请求，并按请求模式结束队列。
pause_point() {                                               # $1 = all：两种暂停请求都在这里停；now：只有“立即暂停”在这里停
  local mode
  mode=$($MON pause-mode $QNAME)
  if [ "$mode" = now ] || { [ "$1" = all ] && [ "$mode" = after_current ]; }; then
    stop_paused "$2"
  fi
}
# 跳过已有评估产物，或执行指定历史模型的离线评估并处理暂停退出码。
evaluate() {                                                  # $1 = 结果名，其余参数原样交给 eval_wm.py
  if [ -f "$REP/eval_$1.json" ]; then echo "跳过评估 $1（已有）"; return; fi
  pause_point now "评估 $1 之前（还没评估）"
  echo "$(date +%H:%M) 评估 $1"
  $EV "${@:2}" >> "$OUT/eval.log" 2>&1
  local rc=$?
  [ $rc = $PAUSED ] && stop_paused "评估 $1 进行中收到立即暂停（这项评估恢复后重跑）"
  [ $rc != 0 ] && echo "$(date +%H:%M) 评估 $1 失败（退出码 $rc），见 $OUT/eval.log"
}

IDS=("wm-v1/mse_seed0")
for j in "${JOBS[@]}"; do set -- $j; IDS+=("wm-v1/$1_seed$2"); done
REG=(--cmd "bash $HOME/Job/learning/scripts/run_wm_queue.sh" --cwd "$PWD" --log "$PWD/$OUT/queue.log")   # 网页“继续”按钮用
$MON queue $QNAME --pid $$ "${REG[@]}" "${IDS[@]}"
evaluate mse_seed0 --ckpt mse_seed0
for j in "${JOBS[@]}"; do
  set -- $j
  if [ ! -f "$OUT/ckpt/$1_seed$2.pt" ]; then
    pause_point all "开始 $1 种子 $2 之前"
    if [ -f "$OUT/resume/$1_seed$2.pt" ]; then echo "$(date +%H:%M) 接着训 $1 种子 $2（从暂停处）"; else echo "$(date +%H:%M) 开始 $1 种子 $2"; fi
    bash scripts/run.sh python ~/Job/learning/scripts/train_wm.py --variant "$1" --seed "$2" >> "$OUT/train_$1_seed$2.log" 2>&1
    rc=$?
    [ $rc = $PAUSED ] && stop_paused "$1 种子 $2 训练中（$(grep -o '已暂停：第 [0-9]* 步' "$OUT/train_$1_seed$2.log" | tail -1 | sed 's/已暂停：//')，进度已保存）"
    if [ $rc != 0 ]; then echo "$(date +%H:%M) $1 种子 $2 训练失败（退出码 $rc），跳过，见 $OUT/train_$1_seed$2.log"; continue; fi
    echo "$(date +%H:%M) 结束 $1 种子 $2：$(tail -1 "$OUT/train_$1_seed$2.log")"
  fi
  evaluate "$1_seed$2" --ckpt "$1_seed$2"
  if [ "$1" = mse ] && [ "$2" = 2 ]; then
    for s in 0 1 2; do evaluate "mse_seed${s}_intentbest" --ckpt "mse_seed${s}_intentbest"; done
    evaluate "ensemble_mse_seed0+mse_seed1+mse_seed2" --ensemble mse_seed0,mse_seed1,mse_seed2
  fi
done
$MON queue $QNAME "${REG[@]}" "${IDS[@]}" > /dev/null         # 跑完：清掉进程号（有训练失败的话，网页上还能按“继续”重试）
echo "$(date +%H:%M) 全部结束"
