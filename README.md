# 具身智能学习工作区

整个项目放在 WSL 本地磁盘 `/home/denni/Job`（2026-10-31 起，此前在 E 盘）。训练工具链与 LIBERO 仿真共用一个独立的 **WSL2 Ubuntu-24.04** 环境。
Windows 资源管理器里的入口：`\\wsl.localhost\Ubuntu-24.04\home\denni\Job`。

**当前进度**（联合生成与 RL 策略回填）：[learning/progress.md](learning/progress.md)。每天的记录与决策：[learning/logbook.md](learning/logbook.md)。知识点与经验总结：[learning/exercises/notes/knowledge-summary.md](learning/exercises/notes/knowledge-summary.md)。

**学习网站**：[本机打开](http://127.0.0.1:8767) · [启动与维护](learning/site/readme.md)。交互节点图展示联合生成和 RL 策略回填，也可查阅历史实验、训练监视与学习笔记。

代码用途与依赖见学习网站侧栏「代码导览」，也可直接看 [代码目录总览](learning/site/code/overview.md) 和 [本轮删除与保留](learning/site/code/cleanup.md)。

## 进入环境

用 VS Code 的 WSL 模式打开项目（在 WSL 终端运行 `code ~/Job`，窗口左下角应显示"WSL: Ubuntu-24.04"），在它的终端里运行：

```bash
cd ~/Job/wm-robot-lab
bash scripts/run.sh
```

这会进入项目目录并激活 Linux 虚拟环境，`exit` 退出。之后可直接运行：

```bash
uv run --frozen python scripts/check_training.py
uv run --frozen python scripts/check_libero.py
uv run --frozen lerobot-train --help
uv run --frozen lerobot-eval --help
```

也可以不进入交互环境，直接执行一个命令：

```bash
bash scripts/run.sh python scripts/check_training.py
bash scripts/run.sh python scripts/check_libero.py
bash scripts/run.sh lerobot-train --help
bash scripts/run.sh bash scripts/verify.sh
```

从 Windows PowerShell 调用同样可行，`start-wm-lab.ps1` 只是把命令转交给 WSL（2026-10-31 实测通过）：

```powershell
& "\\wsl.localhost\Ubuntu-24.04\home\denni\Job\start-wm-lab.ps1" python scripts/check_libero.py
```

训练和仿真命令请在此 Linux 环境运行。

## 已验证结果（2026-10-12）

| 检查 | 结果 |
| --- | --- |
| 依赖兼容性与训练／评测 CLI | 通过 |
| RTX 2080 CUDA 12.8 与 FP16 反向传播 | 通过 |
| 精简 ACT 10 次优化、7 维动作输出 | 通过 |
| ACT 本地 checkpoint 保存／加载，输出一致 | 通过 |
| LIBERO-Spatial 重置、30 步动作与双相机图像 | 通过 |
| LeRobot 的 Gymnasium 接口与官方初始状态 | 通过 |
| MP4 编码、TorchCodec 解码 30 帧 | 通过 |

**训练和 LIBERO 渲染现在都使用 GPU。** 2026-10-30 起，`scripts/job-env.sh` 默认设置 `GALLIUM_DRIVER=d3d12`，EGL 经 Mesa 的 d3d12 驱动用 NVIDIA GPU 渲染（实测渲染器为 `D3D12 (NVIDIA GeForce RTX 2080)`）。此前（2026-10-12 验证时）是 CPU 渲染，渲染器为 `llvmpipe (LLVM 20.1.2, 256 bits)`；需要退回 CPU 时运行 `GALLIUM_DRIVER=llvmpipe bash scripts/run.sh ...`。起步使用单个环境、128×128 图像；增加分辨率或并行环境数量前再测吞吐。

RTX 2080 实测不支持原生 BF16。后续混合精度实验使用 FP16，并检查梯度是否有限；也可以使用 FP32。

完整记录：`wm-robot-lab/outputs/smoke/training_check.json`、`libero_check.json`。图像为 `libero_agentview.png` 和 `libero_wrist.png`，预览视频为 `libero_preview.mp4`。

## Git 同步与本地产物

当前源码仓库是 WSL 中的 `/home/denni/Job`，远端为 [wm-robot-learning](https://github.com/DsWePm/wm-robot-learning)。每次完成一项工作后，检查改动、提交，再推送到 `origin`；本地提交与远端同步是两个步骤，完成后需要核对远端分支。

代码、配置、学习网站、研究记录、报告图表和数据清单纳入版本管理。模型权重、原始训练数据、特征缓存、运行日志和新生成录像保留本机；从 Git 重新检出源码不会自动得到这些实验资产。已有历史文件不因新增忽略规则被删除。

`E:/Research/Job` 保留旧源码及 Windows 审阅产物，不作为当前源码入口。用户手写的 `learning/ros2_ws/src` 可以原样备份到 Git；其中未完成的草稿不属于已验证的训练代码，不由 agent 代写。ROS2 的 build、install、log 目录不提交。

## 目录和版本

| 内容 | 位置／版本 |
| --- | --- |
| 代码、依赖声明、锁文件 | `/home/denni/Job/wm-robot-lab` |
| Python 虚拟环境 | Ubuntu-24.04 的 `/home/denni/.venvs/job-wm-robot-lab` |
| Python | 3.12.15，由 uv 0.13.0 管理 |
| LeRobot | 0.6.1，包含 training / libero / evaluation extras |
| PyTorch / torchvision | 2.10.0 / 0.25.0，CUDA 12.8 wheel |
| TorchCodec | 0.10.0 |
| LIBERO | hf-libero 0.1.4 |
| robosuite / MuJoCo | 1.4.0 / 3.8.1 |
| NumPy | 2.2.6 |
| 场景资源 | `wm-robot-lab/data/libero_assets` |
| 示教数据预留目录 | `wm-robot-lab/data/libero_demonstrations` |
| Hugging Face 缓存 | `wm-robot-lab/.cache/huggingface` |
| LIBERO 配置和资源版本 | `wm-robot-lab/.cache/libero` |
| 验证报告、图像、视频、合成 checkpoint | `wm-robot-lab/outputs/smoke` |

`uv.lock` 固定实际依赖组合。项目启动脚本设置 `UV_PROJECT_ENVIRONMENT`、`HF_HOME`、`LIBERO_CONFIG_PATH`、渲染后端及离线 W&B 模式。下载公开资源无需 Hugging Face 登录；后续使用受限模型时另行配置。

## 验证范围

`check_training.py` 检查 GPU FP16 反向传播、精简 ACT 的 10 次优化、7 维动作推理、safetensors checkpoint 保存和重新加载。输入为随机合成数据，用于确认工具链可用。

`check_libero.py` 检查一个 LIBERO-Spatial 任务的重置、7 维连续动作、30 步运动、主视角和腕部相机、MP4 编码和 TorchCodec 解码，并验证 LeRobot 的 Gymnasium 接口与官方初始状态加载。输出实际 OpenGL 渲染器和耗时。

这些验证不代表真实示教训练、任务成功率或完整评测。示教数据将在确定训练任务及划分后按需下载，安装阶段只下载仿真必需的场景资源。

## 从 WSL 直接使用或重建

```bash
cd ~/Job/wm-robot-lab
source scripts/job-env.sh
uv run --frozen python scripts/check_training.py
```

在同一 Ubuntu 发行版中重建 Python 依赖和仿真资源：

```bash
bash scripts/setup.sh
bash scripts/run.sh python scripts/prepare_libero.py
```

系统已安装 FFmpeg、Mesa EGL、OSMesa、GLFW 等仿真与视频依赖。后续升级包时先修改 `pyproject.toml`，再在 WSL 中执行 `uv sync` 并重新验证。

官方参考：[LeRobot 安装](https://huggingface.co/docs/lerobot/installation)、[LIBERO 接入](https://huggingface.co/docs/lerobot/libero)、[仿真资源](https://huggingface.co/datasets/lerobot/libero-assets)、[TorchCodec](https://github.com/pytorch/torchcodec)。
