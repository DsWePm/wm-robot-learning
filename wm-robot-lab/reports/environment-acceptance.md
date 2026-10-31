# 训练环境验收

安装与验证：2026-10-12；记录复核：2026-10-13。

项目：`/home/denni/Job/wm-robot-lab`（验收时在 `E:\Research\Job\wm-robot-lab`，2026-10-31 迁到 WSL 本地盘）；WSL2 发行版：`Ubuntu-24.04`。
独立 Python 环境：`/home/denni/.venvs/job-wm-robot-lab`；依赖锁：`uv.lock`。

| 项目 | 实测结果 |
| --- | --- |
| Python / uv | 3.12.15 / 0.13.0 |
| PyTorch / torchvision | 2.10.0+cu128 / 0.25.0+cu128 |
| LeRobot / TorchCodec | 0.6.1 / 0.10.0 |
| 显卡 / CUDA runtime | NVIDIA GeForce RTX 2080 / 12.8 |
| CUDA FP16 反向传播 | 有限梯度，通过 |
| 原生 BF16 | 不支持 |
| 精简 ACT 安装检查 | 随机合成数据10次优化，有限loss/梯度，输出 `[1,7]` |
| checkpoint | safetensors保存及重新加载，相同输入输出一致 |
| 训练 / 评测 CLI | help命令成功，输出已保存 |
| 依赖兼容性 | `uv pip check` 通过，154 packages |

证据：`outputs/smoke/training_check.json`、`act_synthetic_checkpoint/`、`lerobot-train-help.txt`、`lerobot-eval-help.txt`。
检查实现：`scripts/check_training.py`。

进入环境（在 WSL 终端）：

```bash
cd ~/Job/wm-robot-lab
bash scripts/run.sh
```

进入后按 `scripts/job-env.sh` 中的环境变量执行 `uv run --frozen ...`。
需要完整复核时运行 `bash scripts/run.sh bash scripts/verify.sh`。

这是安装验收，未完成真实示教数据训练，也没有验证策略任务成功率。报告中的255.4MiB为精简合成ACT检查的torch峰值分配，不能代表默认ACT完整训练显存。真实数据200-step ACT另列为D5任务。现有Isaac Lab环境未修改。
