# 启动与环境维护

[返回代码导览](overview.md)

这些入口负责选择 WSL、加载项目环境、准备依赖或启动服务。当前项目的 ROS 2 接入由用户手写，本次整理没有创建 ROS 节点或改动 ROS 环境。

## monitor.sh

位置：`learning/scripts/monitor.sh`。

启动训练监视网页（已经在跑就不重复启动），然后在 Windows 的浏览器里打开 http://localhost:8765

[查看代码原文](../../scripts/monitor.sh)

## run_wm_queue.sh

位置：`learning/scripts/run_wm_queue.sh`。

历史 WM v1 训练队列，仅供复现旧实验；当前路线一使用 train_route_one.py。

[查看代码原文](../../scripts/run_wm_queue.sh)

## start-wm-lab.ps1

位置：`start-wm-lab.ps1`。

从 Windows 把命令转交给 Ubuntu-24.04 中的项目启动脚本，并传回退出码。

[查看代码原文](../../../start-wm-lab.ps1)

## check_libero.py

位置：`wm-robot-lab/scripts/check_libero.py`。

检查 LIBERO 重置、动作控制、双相机渲染和视频解码，确认仿真工具链可用。

[查看代码原文](../../../wm-robot-lab/scripts/check_libero.py)

函数入口：

- `main`：组织本文件执行流程：检查 LIBERO 重置、动作控制、双相机渲染和视频解码，确认仿真工具链可用。

## check_training.py

位置：`wm-robot-lab/scripts/check_training.py`。

检查 CUDA、ACT 小规模优化、动作推理与本地权重保存加载，确认训练工具链可用。

[查看代码原文](../../../wm-robot-lab/scripts/check_training.py)

函数入口：

- `main`：组织本文件执行流程：检查 CUDA、ACT 小规模优化、动作推理与本地权重保存加载，确认训练工具链可用。

## job-env.sh

位置：`wm-robot-lab/scripts/job-env.sh`。

设置项目虚拟环境、缓存和渲染后端，并切换到仿真与训练目录。

[查看代码原文](../../../wm-robot-lab/scripts/job-env.sh)

## prepare_libero.py

位置：`wm-robot-lab/scripts/prepare_libero.py`。

准备项目本地的 LIBERO 配置和官方仿真资源，并建立依赖所需的资源链接。

[查看代码原文](../../../wm-robot-lab/scripts/prepare_libero.py)

函数入口：

- `main`：组织本文件执行流程：准备项目本地的 LIBERO 配置和官方仿真资源，并建立依赖所需的资源链接。

## run.sh

位置：`wm-robot-lab/scripts/run.sh`。

加载项目环境后运行指定命令；无参数时进入已激活虚拟环境的交互终端。

[查看代码原文](../../../wm-robot-lab/scripts/run.sh)

## setup.sh

位置：`wm-robot-lab/scripts/setup.sh`。

按锁定版本建立 Python 环境，检查依赖与 CUDA 可用性；重建环境时手动运行。

[查看代码原文](../../../wm-robot-lab/scripts/setup.sh)

## verify.sh

位置：`wm-robot-lab/scripts/verify.sh`。

依次检查依赖、训练命令和 LIBERO 仿真工具链，把结果保存到 smoke 输出目录。

[查看代码原文](../../../wm-robot-lab/scripts/verify.sh)
