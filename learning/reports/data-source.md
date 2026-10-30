# 数据来源（d1-h6）

读取日期：2026-10-19。**仅读取了 Hugging Face 的元数据，没有下载任何数据文件。**

## 选定来源

| 项 | 内容 |
|---|---|
| 仓库 | [lerobot/libero](https://huggingface.co/datasets/lerobot/libero)（LeRobot 官方文档推荐用于训练） |
| 不可变 revision | `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`（最后修改 2026-06-08） |
| 格式 | LeRobot dataset v3.0：parquet（状态、动作等）+ mp4（相机视频） |
| 许可 | apache-2.0 |
| 规模 | 1693 个 episode、273465 帧、40 个任务（四个套件合计）；只有一个 `train: 0:1693` 切分 |
| 下载估算 | 约 1.94 GB（文件共 457 个：377 个 parquet、两路相机各 37 个 mp4，以及 meta） |
| 帧率 | 10 fps |
| 字段 | `observation.state`（8 维 float32）、`action`（7 维 float32）、`observation.images.image` 与 `observation.images.image2`（均 256×256×3 视频）、`timestamp`、`frame_index`、`episode_index`、`index`、`task_index` |

来源依据：[LeRobot 的 LIBERO 文档](https://huggingface.co/docs/lerobot/libero)、该仓库的 `meta/info.json` 与 Hub API。文档同时给出另一个版本 [HuggingFaceVLA/libero](https://huggingface.co/datasets/HuggingFaceVLA/libero)，内容相同但图像以 PNG 存在 parquet 中，约 69.9 GB，所以不选。

## 存放位置（计划）

- 数据：`wm-robot-lab/data/libero_demonstrations`（目录已预留，尚未下载）
- Hugging Face 缓存：`wm-robot-lab/.cache/huggingface`
- 这两处都被 `.gitignore` 排除，不会上传 GitHub。

## 与我们环境之间的不一致（需在 D2 核对，不要默认能直接用）

- **图像尺寸**：数据集 256×256，我们的仿真按路线图用 128×128，需要决定缩放方式。
- **帧率**：数据集 10 fps；d1-h4 报告里仿真默认控制频率 20Hz。WM 预测"下一个数据步"，训练数据与闭环仿真的步间隔必须一致。
- **动作含义**：文档说是"6 维末端增量 + 1 维夹爪"，且仿真有 `relative`（默认）与 `absolute` 两种控制模式，必须与数据一致。
- **状态各维顺序**：文档说是末端位置、轴角朝向、夹爪位置共 8 维，具体排列待读真实数据确认。
- **泄漏风险**：示教 episode 是否从官方 init 状态出发待核对，避免测试 init 与训练示教重合。
- **整个仓库包含四个套件共 40 个任务**，我们只用 `libero_spatial` 的两个任务，需要靠 `task_index` 和 `meta/tasks.parquet` 筛选，这一步还没验证。

## 回退

- 下载 20 分钟无进展：停止大下载，只审计官方样例与元数据，记录"真实数据未就绪"。
- 下载或适配预计超时：只取 1 个 episode（v3.0 把多个 episode 打包进同一个分片，所以需要取该 episode 所在的 parquet 与 mp4 分片）。
- 禁止随意拼接多个来源。

## 已验证：一条 episode 能读到什么（2026-10-21）

只下载了 `meta/`（0.1 MB）和 `data/` parquet（20 MB，不含图像）；视频未下载。脚本：`learning/scripts/fetch_meta.py`。

- 两个目标任务的编号：`task_index` = 34（碗在盘子与小碟之间）、38（碗在桌子中央）。
- 示教 episode 数：任务 34 有 45 条（长度 75–168 帧，平均 99.7），任务 38 有 46 条（长度 93–143 帧，平均 116.2）。官方 init 有 50 个，示教没有覆盖满 50 个。
- 每个 episode 只对应一个任务；时间戳间隔固定 0.1 秒，与 10 fps 一致。
- 示例 episode_index=1272（任务 34，84 帧，时间 0–8.3 秒）：
  - 每帧一行：`observation.state`（8 维）、`action`（7 维）、`timestamp`、`frame_index`、`episode_index`、`index`、`task_index`；
  - 状态取值范围与文档描述吻合：前 3 维像位置（约 -0.2、0、1.18），中间 3 维像轴角朝向（约 3.14 附近），最后 2 维像两指夹爪位置（约 ±0.04）；各维顺序是按取值范围与文档推断，仍需 D2 核对；
  - 动作最后一维为 ±1（夹爪开合），前 6 维是连续值；
  - 该 episode 的图像在 `videos/observation.images.image/chunk-000/file-027.mp4` 与 `image2` 同名文件中，对应时间 607.9–616.3 秒。
- 视频读取已验证（2026-10-22）：下载了示例 episode 所在的两个 mp4（agentview 27.1 MB、wrist 26.2 MB，共约 53 MB），用 TorchCodec 按时间范围 607.9–616.3 秒解码得到 **84 帧，与 episode 长度一致**，每帧 256×256×3；每个 mp4 含 6740 帧（约 80 个 episode 拼在一起），fps 10。预览图在 `wm-robot-lab/outputs/d1h6/`（被 `.gitignore` 排除）。脚本：`learning/scripts/verify_episode_video.py`。
- 动作与状态的对齐（2026-10-22，两个目标任务共 91 条 episode，初步，D2 正式审计时复核）：动作前 3 维与末端位置变化的相关，在 `a_t` 配 `s_{t+1}-s_t` 时为 0.946，配再下一步的变化 `s_{t+2}-s_{t+1}` 时最高（0.963），再往后下降；说明动作的效果有约一步的滞后，不是严格在一步内完成。夹爪指令从 -1 翻到 +1 后，开度（0.078）要经过约 8 帧才降到 0.034，仍在继续闭合。因此"`a_t` 对应 `s_t → s_{t+1}`"只是索引约定，建模时要考虑滞后（短历史或速度）。
- 平均 episode 约 100–116 帧（10 fps 下约 10–12 秒），远小于路线图的最大步数 300，不会被截断。

## 待补

- 以上"不一致"各项的结论（图像 256 vs 128、帧率 10 vs 20Hz、动作模式、是否从官方 init 出发）
