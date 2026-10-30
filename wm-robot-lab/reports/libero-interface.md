# LIBERO 仿真安装验收

验证日期：2026-10-12；复核日期：2026-10-13。

版本：hf-libero 0.1.4、robosuite 1.4.0、MuJoCo 3.8.1。
资产：`data/libero_assets`，586个文件；来源与固定revision记录在 `.cache/libero/assets_revision.json`。

检查任务：LIBERO-Spatial 的 `pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate`。
验证脚本：`scripts/check_libero.py`，seed=7。

- `OffScreenRenderEnv.reset()` 返回观测字典；`step(action)` 返回 `(obs, reward, done, info)`。
- action为7维，验证脚本检查环境action_spec并确保动作在有效范围；未把动作当成关节角或SI单位。
- 主相机 `agentview_image` 与腕部相机 `robot0_eye_in_hand_image`：`[128,128,3]`，图像非全黑。
- 30步有限状态及动作；机械臂末端最大位移实测约0.00778m。
- 当前渲染后端EGL，实际渲染器 `llvmpipe (LLVM 20.1.2, 256 bits)`，属于CPU离屏渲染；训练使用GPU。
- MP4编码及TorchCodec解码通过，30帧，不是10秒视频。
- LeRobot `LiberoEnv` 使用Gymnasium接口：reset返回 `(obs, info)`，step返回5元组；官方初始状态加载与观测space检查通过。

记录：`outputs/smoke/libero_check.json`。图像：`libero_agentview.png`、`libero_wrist.png`；视频：`libero_preview.mp4`，均在同目录。
报告总耗时35.1秒，包括初始化、两种接口检查、渲染和视频处理，不能据此估算稳态控制频率或每步时延。脚本使用的环境默认control_freq为20Hz，这是仿真配置而非实际墙钟吞吐。

机器人state字段、实际数据的动作坐标系/缩放、时间戳和反归一化将在D2示教审计中确定；安装阶段的合成ACT state维度不能代替真实数据契约。
示教数据尚未批量下载，闭环策略成功率未验证。若需要复核，使用现有 `scripts/run.sh` / PowerShell启动入口，不另装WSL NVIDIA驱动。

更新（2026-10-30）：`scripts/job-env.sh` 现默认 `GALLIUM_DRIVER=d3d12`，渲染改用GPU（`D3D12 (NVIDIA GeForce RTX 2080)`），重新运行 `verify.sh` 通过，总耗时22.36秒（此前CPU渲染为35.1秒）；`outputs/smoke/libero_check.json` 已被这次运行覆盖。上文的 llvmpipe/CPU 渲染与35.1秒是2026-10-12的验证记录。注意：原始图像需旋转180°（上下、左右都翻）才与示教数据方向一致，`check_libero.py` 只做了上下翻转，其保存的图片左右镜像。
