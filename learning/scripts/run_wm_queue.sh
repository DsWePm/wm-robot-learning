#!/bin/bash
# WM 第一版的训练队列（进度可在监视网页 http://localhost:8765 查看）：一次只训一个（实测两个并行合计 17.4 步/秒，
# 单独一个 20.8 步/秒，并行反而慢），每个训完立刻评估（评估不与训练同时跑，避免显存溢出拖慢）；最后评估 3 个种子的集成（W9）。
#   cd ~/Job/wm-robot-lab && nohup bash ~/Job/learning/scripts/run_wm_queue.sh > outputs/wm-v1/queue.log 2>&1 &
# 已有 ckpt / 评估结果的会跳过，所以中断后重新运行即可续上。
set -u
cd ~/Job/wm-robot-lab
OUT=outputs/wm-v1
REP=$HOME/Job/learning/reports/wm-v1
JOBS=("mse 1" "mse 2" "demo_only 0" "demo_only 1" "demo_only 2" "diffusion 0" "diffusion 1" "diffusion 2" "delta 0" "delta 1" "delta 2")
EV="bash scripts/run.sh python $HOME/Job/learning/scripts/eval_wm.py"
evaluate() {
  if [ -f "$REP/eval_$1.json" ]; then echo "跳过评估 $1（已有）"; return; fi
  echo "$(date +%H:%M) 评估 $1"
  $EV --ckpt "$1" >> "$OUT/eval.log" 2>&1
}
IDS=("wm-v1/mse_seed0")
for j in "${JOBS[@]}"; do set -- $j; IDS+=("wm-v1/$1_seed$2"); done
bash scripts/run.sh python ~/Job/learning/src/run_monitor.py queue wm-v1 "${IDS[@]}"     # 监视网页据此显示队列
evaluate mse_seed0
for j in "${JOBS[@]}"; do
  set -- $j
  if [ ! -f "$OUT/ckpt/$1_seed$2.pt" ]; then
    echo "$(date +%H:%M) 开始 $1 种子 $2"
    bash scripts/run.sh python ~/Job/learning/scripts/train_wm.py --variant "$1" --seed "$2" > "$OUT/train_$1_seed$2.log" 2>&1
    echo "$(date +%H:%M) 结束 $1 种子 $2：$(tail -1 "$OUT/train_$1_seed$2.log")"
  fi
  evaluate "$1_seed$2"
  if [ "$1" = mse ] && [ "$2" = 2 ]; then
    for s in 0 1 2; do evaluate "mse_seed${s}_intentbest"; done
    if [ ! -f "$REP/eval_ensemble_mse_seed0+mse_seed1+mse_seed2.json" ]; then
      echo "$(date +%H:%M) 评估集成"
      $EV --ensemble mse_seed0,mse_seed1,mse_seed2 >> "$OUT/eval.log" 2>&1
    fi
  fi
done
echo "$(date +%H:%M) 全部结束"
