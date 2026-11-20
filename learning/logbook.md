# Logbook

> 规矩：有独立报告的任务只放链接和梗概；没有独立报告的任务在这里写清楚。
> 日期按对话时间整理。每条的结果都标明"已验证"还是"推断"。
> **当前进度、已定和等用户决定的事见 [progress.md](progress.md)（持续更新）；知识点与经验总结见 [knowledge-summary.md](exercises/notes/knowledge-summary.md)。**

## 速查：WSL 日常流程——启动／运行与训练／VS Code 改代码／调试／关闭（2026-10-31 整理，无独立报告，详述）

项目在 WSL 的 `Ubuntu-24.04` 里，路径 `/home/denni/Job`。`E:\Research\Job` 只是旧备份，不要再改。标"已验证"的命令都在本机跑过；标"未验证"的是照文档和已知配置写的，第一次用时要留意。

### 先记住几个坑

1. **默认发行版是 `Ubuntu`（26.04，用户 `dennis`），项目在 `Ubuntu-24.04`（用户 `denni`）。** 直接敲 `wsl` 会进错。永远写 `wsl -d Ubuntu-24.04`；提示符是 `dennis@` 就说明进错了，`exit` 重来。
2. 在 PowerShell 里把带引号的复杂命令传给 `wsl.exe -- bash -c '...'` 会被拆坏。要么先进 WSL 再敲，要么把命令写成脚本文件，再 `wsl.exe -d Ubuntu-24.04 -- bash 脚本路径`。
3. 任何 `wsl ...` 命令都会把已关闭的 WSL 重新拉起来；所以"确认已关闭"查完就别再碰它。
4. **`/mnt/e/Research/Job` 是 E 盘的旧备份，不是第二个项目**（已验证）。`/mnt/e` 是 WSL 看到的 Windows E 盘；它是独立的 git 仓库，HEAD 停在 `2a284fd`，和 `/home/denni/Job` 不是同一个目录（设备号、inode 都不同）。VS Code 的"最近打开"里可能出现两个 `Job`，认准 `/home/denni/Job`；别在备份里改文件、提交或推送。
5. **WSL 里运行 Windows 程序报 `Exec format error`（interop 失效，2026-11-01 遇到）。**
   - 现象（已验证）：`cmd.exe`、`code`、git 的 Windows 凭据管理器都跑不起来，WSL 里 `git push` 报 `could not read Username`。判断：`ls /proc/sys/fs/binfmt_misc/` 里只有 `register` 和 `status`，没有 `WSLInterop`。
   - 时间线（已验证）：WSL 23:53 启动；00:08:19–00:08:22 系统包被升级（`linux-libc-dev` 等，谁触发的不知道）；`binfmt_misc/register` 的修改时间 00:08:32、目录 00:09:01。**因果没有证实**，只是时间吻合；当时 Docker Desktop 没有在运行。
   - 当场修复（需要在你自己的 WSL 终端里输入 sudo 密码，我没有执行；登记项的写法是常见做法，未在本机试过）：
     ```bash
     sudo sh -c 'echo :WSLInterop:M::MZ::/init:PF > /proc/sys/fs/binfmt_misc/register'
     ```
     然后 `cmd.exe /c echo ok` 能打印 `ok` 就恢复了。**结果（已验证，用户执行后）**：`binfmt_misc` 里 `WSLInterop` 回来了（`interpreter /init`、`flags: PF`）；`cmd.exe` 打出 `ok`，凭据管理器 2.7.3 和 `code` 1.144.0 都能运行；WSL 里 `git ls-remote` 返回的 `main` 是 `52d207c`，`git push --dry-run` 显示 `Everything up-to-date`，即 WSL 里推送恢复。这条命令只改运行中的登记，WSL 重启后由系统自己登记（此前每次启动后都正常，属推断）；若中途又被清掉，再运行一次。备用办法：关掉 VS Code 的 WSL 窗口，再 `wsl --shutdown` 重启（重启会重新登记，但同样的事可能再发生）。
   - 临时绕过（已验证）：从 PowerShell 用 Windows 的 git 经 UNC 路径一次性推送，`-c safe.directory` 只对这一条命令有效，不改配置：
     ```powershell
     git -c safe.directory='*' -C '\\wsl.localhost\Ubuntu-24.04\home\denni\Job' push origin main
     ```
     推送后会多出一行关于凭据助手路径的报错，不影响结果。

### 1. 启动

1. **用 VS Code 的 WSL 模式打开项目**（步骤见第 3 节）。
2. 在 VS Code 的终端里进入项目目录并进环境（已验证）：
   ```bash
   cd ~/Job/wm-robot-lab
   bash scripts/run.sh
   ```
   提示符变成 `bash-5.2$` 就进了环境。`exit` 退出，回到普通提示符。
3. 确认进对了：`which python` 应是 `/home/denni/.venvs/job-wm-robot-lab/bin/python`（已验证）。
4. **不想进交互环境，直接跑一条命令**（已验证）：
   ```bash
   bash scripts/run.sh python scripts/check_libero.py
   ```
   带参数时，`run.sh` 等于 `uv run --frozen <参数>`。
5. 从 Windows PowerShell 调用（已验证）：
   ```powershell
   & "\\wsl.localhost\Ubuntu-24.04\home\denni\Job\start-wm-lab.ps1" python scripts/check_libero.py
   ```

`run.sh` 先加载 `scripts/job-env.sh`，设置：`UV_PROJECT_ENVIRONMENT`（虚拟环境在 `~/.venvs/job-wm-robot-lab`）、`HF_HOME` 和 `LIBERO_CONFIG_PATH`（都在 `wm-robot-lab/.cache/` 下）、`WANDB_MODE=offline`、`MUJOCO_GL=egl`、`GALLIUM_DRIVER=d3d12`（用 NVIDIA GPU 渲染），然后进入 `wm-robot-lab`。**直接用环境里的 python 而不经过 `run.sh`，这些变量都不会有。**

### 2. 运行与训练

- **工具链自检**（已验证）：`bash scripts/run.sh python scripts/check_training.py`（随机合成数据，检查 GPU 半精度反向传播、精简 ACT 的 10 次优化、checkpoint 保存和重载）；`check_libero.py` 检查仿真。它们不代表真实训练或成功率。
- **d2-h5 特征缓存**（已完成，见 2026-11-06 条目）：检查器和提取命令如下：
  ```bash
  bash scripts/run.sh python ~/Job/learning/scripts/check_features.py
  ```
  ```bash
  bash scripts/run.sh python ~/Job/learning/src/encode_features.py --help
  ```
  参数以 `--help` 为准。不带参数只缓存初始小子集；加 `--all` 缓存全部 182 个（实测约 1 分钟）。已存在的文件不会覆盖，重复运行是安全的。
- **d2-h5 配套练习**（题号可省略，省略就检查全部）：
  ```bash
  bash scripts/run.sh python ~/Job/learning/exercises/check_torch_basics.py 3 5
  ```
- **真实训练：还没有做过。** `lerobot-train --help` 能打开（已验证），但具体训练命令要等 d2-h6 之后再定，这里不预先写。
- **看 GPU**：`nvidia-smi` 在普通 WSL 终端里直接能用（已验证，RTX 2080，总显存 8192 MiB；当时空闲，已被占用 1905 MiB——Windows 桌面也在用显卡，所以可用显存不到 8GB）。在 `run.sh` 环境里没单独验证，不行就用完整路径 `/usr/lib/wsl/lib/nvidia-smi`。
- **渲染退回 CPU**（排查渲染问题时）：`GALLIUM_DRIVER=llvmpipe bash scripts/run.sh ...`。
- **停止**：运行中按 `Ctrl+C`。跑长任务时不要关 VS Code 窗口，更不要 `wsl --shutdown`（它会立刻结束所有进程）。关窗口是否会杀掉后台任务，未验证。

### 3. 用 VS Code 改代码

**打开（三选一）：**

- 终端法（推荐）：
  ```powershell
  wsl -d Ubuntu-24.04
  ```
  进去后：
  ```bash
  cd ~/Job
  ```
  ```bash
  code .
  ```
  第一次会安装"VS Code Server"，要等一会儿，不要关也不要重复运行。
- 界面法：VS Code 里 `Ctrl+Shift+P` → `WSL: Connect to WSL in Distro...` → 选 **Ubuntu-24.04**（不要选没有 "in Distro" 的那条，它连默认的 26.04）→ `Ctrl+O` 打开 `/home/denni/Job`。
- PowerShell 一行（未验证）：`code --remote wsl+Ubuntu-24.04 /home/denni/Job`。

前提已核对：Windows 的 VS Code 1.144.0，`ms-vscode-remote.remote-wsl` 已装，Ubuntu-24.04 里 `code` 命令存在。**弹窗打开本身没有实测。**

**确认进对了：** 窗口左下角写 `WSL: Ubuntu-24.04`；资源管理器顶部是 `JOB [WSL: UBUNTU-24.04]`；终端里 `pwd` 输出 `/home/denni/Job`。左下角没有 WSL 字样、路径是 `E:\...`，说明开的是旧备份，关掉重开。

**改代码：** 在资源管理器点文件、`Ctrl+S` 保存，然后在终端里直接运行，不用复制。项目的 `.vscode/settings.json` 已设置：解释器 `/home/denni/.venvs/job-wm-robot-lab/bin/python`、补全搜索路径 `learning/src`、换行用 `\n`。`.vscode/` 在 `.gitignore` 里，不会进仓库。

**扩展不会自动跟过来（已验证）：** WSL 窗口是"远程窗口"。本地装了约 70 个扩展，WSL 这一侧只有中文语言包一个，**没有 Python 扩展**。官方文档写明设置同步不会把扩展同步到远程窗口，WSL 文档里也没有"默认自动安装扩展"的设置。主题这类纯界面扩展留在本地也能用；跑代码的扩展（Python、补全、调试等）要在 WSL 里再装一份：

- 扩展面板里，"本地 - 已安装"下被调暗的扩展点"安装"；或点该栏标题右边的云朵图标，勾选后批量装进 WSL。
- 或在 WSL 终端里用 `code --install-extension ms-python.python` 这样的命令（已验证：2026-11-01 用它装了下面 4 个，都装进了 WSL 一侧；在 WSL 终端里 `code --list-extensions` 列出的就是 WSL 一侧）。
- 只装用得到的。Java、C++、Unreal、Docker 等与本项目无关，全装会占内存。
- **已装进 WSL（2026-11-01，已验证）：** `ms-python.python` 2026.10.0（连带装上 `ms-python.debugpy` 2026.6.0、`ms-python.vscode-pylance` 2026.4.1、`ms-python.vscode-python-envs` 1.40.0）、`yzhang.markdown-all-in-one` 3.6.3、`usernamehw.errorlens` 3.30.0、`mhutchie.git-graph` 1.30.0。装完 WSL 一侧共 8 个（含中文语言包）。已打开的 WSL 窗口若没出现新扩展，`Ctrl+Shift+P` → `Developer: Reload Window`。

**VS Code 本体的更新（已验证）：** 本体是 Windows 上的程序（用户级安装，1.144.0），WSL 窗口只是它的一个窗口。向官方更新接口询问，当前提交 `2c33b50b…` 返回 204，即已是最新。WSL 里的 server 目录 `~/.vscode-server/bin/2c33b50b…` 与本体提交号一致。本体更新后下次连接会换成匹配的 server（常规行为，官方文档该页未写，未实测）。

**提交：** 在 WSL 终端里用 git，凭据借用 Windows 的凭据管理器（见后面 2026-10-31 的搬迁条目；若 `cmd.exe /c echo ok` 打不出 `ok`，说明 interop 失效，见本节开头第 5 条）；该仓库已设 `core.autocrlf=input`，CRLF 文件提交时自动转 LF（见 2026-11-01 条目）。只在说"同步"时提交推送，提交前先搜禁用词，不加归属行。

### 4. 调试（由易到难）

1. **看报错和退出码**（已验证）：Python 的 traceback 从最下面一行往上读。`echo $?` 看退出码；**139 是段错误**——`view_live.py` 就遇到过：结果已经出来，退出时崩溃，用 `os._exit(0)` 收尾解决。
2. **`breakpoint()` + pdb**（已验证）：在要看的位置插一行 `breakpoint()`，在 VS Code 终端里正常运行脚本，程序停在那行，出现 `(Pdb)` 提示符。实测用管道喂入 `p x*2` 和 `c`：打印出 10，脚本继续跑完，退出码 0。交互时同理。常用命令：

   | 命令 | 作用 |
   | --- | --- |
   | `p 变量` | 打印变量的值 |
   | `n` | 执行下一行（不进入函数） |
   | `s` | 进入当前行调用的函数 |
   | `c` | 继续运行到下一个断点或结束 |
   | `l` | 显示当前位置附近的代码 |
   | `w` | 显示调用栈 |
   | `q` | 退出调试（会终止程序） |

   调完记得删掉 `breakpoint()`。
3. **VS Code 图形断点**（未验证）：装好 Python 扩展后，在行号左边点红点，按 `F5` 选"Python 文件"。**两个注意点：**
   - 项目环境里没有 `debugpy`（实测 `ModuleNotFoundError`）。Python 扩展已连带装上自带的调试器 `ms-python.debugpy`（已验证已安装），所以不必往项目环境里装；`F5` 能否真的停在断点上，仍未实测。
   - `F5` 不经过 `run.sh`，`job-env.sh` 里的变量不会有。涉及仿真、渲染或 HF 缓存的脚本，需要在 `.vscode/launch.json` 的 `env` 里补上，否则可能找不到 LIBERO 配置或改用别的渲染器（推断）。草稿如下，同样未验证：
     ```json
     {
       "version": "0.2.0",
       "configurations": [
         {
           "name": "当前文件（项目环境）",
           "type": "debugpy",
           "request": "launch",
           "program": "${file}",
           "console": "integratedTerminal",
           "cwd": "${workspaceFolder}/wm-robot-lab",
           "env": {
             "HF_HOME": "/home/denni/Job/wm-robot-lab/.cache/huggingface",
             "LIBERO_CONFIG_PATH": "/home/denni/Job/wm-robot-lab/.cache/libero",
             "MUJOCO_GL": "egl",
             "PYOPENGL_PLATFORM": "egl",
             "GALLIUM_DRIVER": "d3d12",
             "WANDB_MODE": "offline"
           }
         }
       ]
     }
     ```

### 5. 关闭

1. 停掉正在跑的程序（`Ctrl+C`）。
2. 在终端里 `exit`，退出 `run.sh` 的交互环境。
3. 关掉 VS Code 的 WSL 窗口（直接关窗口，或 文件 → 关闭远程连接）。
4. 等待自动退出，或手动关：
   ```powershell
   wsl -t Ubuntu-24.04
   ```
   只关我们的发行版。要连 Docker 用的 `docker-desktop` 一起关：
   ```powershell
   wsl --shutdown
   ```

**确认彻底关闭（已验证，三层）：**

| 层 | 命令 | 关好的样子 |
| --- | --- | --- |
| 发行版状态 | `wsl -l -v` | 三个发行版（Ubuntu、docker-desktop、Ubuntu-24.04）都是 `Stopped` |
| 有无运行中的 | `wsl --list --running` | 提示没有运行的分发，返回码 255（正常，不是出错） |
| 虚拟机进程 | `Get-Process vmmemWSL -ErrorAction SilentlyContinue` | **没有任何输出**，才算内存已释放 |

**`Stopped` 不等于内存已释放。** 实测：三个发行版都 `Stopped` 时，`vmmemWSL`（约 1GB）还在，约 42 秒后才消失。`.wslconfig` 里只设了 `networkingMode=mirrored`，没改空闲时间，所以用默认值（文档写约 60 秒；我没有从最后一个发行版停下的时刻精确计时）。常驻的 `wslservice`（约 35MB）是 Windows 的管理服务，不用管。

**关不掉的常见原因**：VS Code 还开着 WSL 窗口；某个终端停在 `wsl` 或 `run.sh` 里没 `exit`；后台还有进程（`view_live.py` 窗口、没结束的下载）；Docker Desktop 在运行。先用 `wsl --list --running` 看是哪个发行版还在跑，再找对应的窗口。

### 本节里尚未验证的点

- VS Code 窗口真正弹出并连上 WSL；`code --remote ...` 一行写法。
- 图形断点调试和上面的 `launch.json` 草稿；Python 扩展装进 WSL 后解释器是否自动选中项目环境。
- 长任务运行时关闭 VS Code 窗口会不会中断它。
- `run.sh` 环境内 `nvidia-smi` 是否在 `PATH`。
- 真实训练的命令和显存、耗时（还没训练过）。

## 2026-10-15　建立学习目录与研究问题

- **d1-h5 研究问题**：[research-question.md](reports/research-question.md)。假设、四组对照（A 无 WM / B 动作条件 WM+V / C 无动作 WM+V / D 无动态 Q）、指标、否证条件、范围与止损都已填。笔记见 [d1-tips.md](notes/d1-tips.md)。
- **Git 仓库（无独立报告，详述）**
  - 做法：在 `E:\Research\Job` 初始化 git，加 `.gitattributes`（`*.sh`、`*.py` 用 LF 换行，防止 WSL 里脚本出错），建私有 GitHub 仓库 `DsWePm/wm-robot-learning` 并推送。
  - 结果：首次提交 18 个文件、约 508KB。`wm-robot-lab` 里原有的 `.gitignore` 已排除 `data/`、`outputs/`、`.cache/`（约 450MB），没有上传。
  - 注意：提交者显示为本机 git 配置的 Yuhan Yan / DennisWhiteP@outlook.com；仓库保持私有，因为邮箱会出现在提交里。

## 2026-10-19　d1-h6 评测协议草案与数据来源

- 报告：[data-source.md](reports/data-source.md)、[protocol.yaml](configs/protocol.yaml)。选定 `lerobot/libero`，固定 revision `a1aaacb7…`，约 1.94GB，10 fps；每个任务 50 个官方 init，拟测试池 0–9、验证池 10–19（均为提议）。
- **路线图原文核对（无独立报告，详述）**
  - 起因：我把"cap160"先理解成"闭环 episode 总上限 160"，随后在对话中"纠正"成"每局最多 160 步"，又回头读路线图原文。
  - 原文依据：d15-h2 写"所有 D15–19 新增闭环总 cap160、总后台 rollout ≤16h"，预算文件为 `core80, H10, K10, OOD20, language20, seed10, reserve10`（合计 160）。**所以第一次理解是对的，"纠正"是错的**，已改回。
  - 每局最大步数另有规定：`min(冻结任务协议 300 步, 任务本来上限)`，成功即早停，每局 10 分钟超时。
  - 同时发现路线图主配置是 K=4、H=5，而我之前写的 K=8、H=8，已改。V、Q 两种评分器的标签规格也据 d10-h5 写入研究问题（仍标"待验证"）。
  - 教训：路线图里的缩写要回到原文核对，不凭印象。

## 2026-10-21　拉取元数据与示教长度

- 报告：[data-source.md](reports/data-source.md)；脚本 [fetch_meta.py](scripts/fetch_meta.py)。只下载 `meta/`（0.1MB）和 `data/` 表格（20MB，不含图像）。
- 结果（已验证）：两个目标任务的编号 `task_index` 为 34 和 38；示教分别有 45、46 条，平均长度 99.7、116.2 帧，远小于最大步数 300；示例 episode 1272（84 帧）。

## 2026-10-22　视频读取验证、教学演示与对齐分析

- **视频读取验证**：下载示例 episode 的两个 mp4（约 53MB），TorchCodec 解码得 84 帧，与 episode 长度一致。详见 [data-source.md](reports/data-source.md)；脚本 [verify_episode_video.py](scripts/verify_episode_video.py)。
- **教学演示**：[d2_teaching_demo.py](scripts/d2_teaching_demo.py) 用真实数据演示读取、划分、窗口、标准化、基线和冻结编码器，结果整理在 [d2-tips.md](notes/d2-tips.md)。
- **动作-状态滞后与自主变化分析（临时脚本，无独立报告，详述）**
  - 方法：对两个任务全部 91 条 episode，把动作前 3 维 `a_t` 与不同滞后 k 的位置变化 `s_{t+k+1}-s_{t+k}` 求相关（k 取 -3 到 +3）；另统计"动作几乎为零"的步中的位移，以及夹爪指令翻转后开度随帧的变化。
  - 结果（已验证）：相关在 k=+1 最高（0.963），k=0 为 0.946；动作前 6 维范数 < 0.1 的 366 步里，位移均值 0.00093，约为所有步（0.00811）的 11%；夹爪指令 -1→+1 后（98 次），开度 0.078 → 约 8 帧后 0.034，仍在闭合。
  - 解释（推断，未验证）：控制器动态与惯性导致约一步的滞后。
  - 影响：不能假设动作效果一步内完成，建模考虑短历史或速度；已写进 [d2-tips.md](notes/d2-tips.md) 的 Tip 5、6。

## 2026-10-23　整理 D2 预习笔记

- [d2-tips.md](notes/d2-tips.md)：10 个 Tip（协议、episode 内容、数据读取、对齐、自主变化、划分防泄漏、冻结编码器、基线、待确认）。

## 2026-10-30　提交历史清理

- **规矩**：用户规定，仓库的所有提交（消息、内容、历史）不得出现该 AI 助手的名称（下称"禁用词"）。
- **提交历史清理（无独立报告，详述）**
  1. 扫描：3 个旧提交的信息末尾都带 `Co-Authored-By` 归属行；`d1-tips.md` 里有一句自称，也出现在历史里。
  2. 本地改写：先提交当时未提交的改动，再用 `git filter-branch`（提交信息过滤删除归属行，内容过滤删掉那句自称）重写全部历史；删除备份引用、过期 reflog、`git gc --prune=now`。重写后逐项搜索提交信息、历史内容、对象库中的全部提交，均为 0 处。
  3. 远端：已同步为清理后的历史。核对结果：远端 4 个提交，提交信息和作者里禁用词为 0，远端所有文件内容里禁用词为 0，仓库保持私有。
  - 后续做法：提交前搜索禁用词，不加归属行（已记入助手的长期记忆）。

## 2026-10-30　d2-h2 示教数据审计

- 报告：[data-audit.md](reports/data-audit.md)；脚本 [audit_episode.py](scripts/audit_episode.py)。
- 梗概：episode 1272 的 19 项检查全部通过；两个任务共 91 条 episode 的合法性扫描也全部合格。发现：动作是增量控制、效果约滞后一步、`a0` 与 `a2` 在 ±0.9375 处有统一上限（原因未验证）。
- 未确认：旋转动作的坐标系与缩放、状态各维顺序、滞后与饱和的原因。

## 2026-10-30　看得见的任务：仿真初始状态与示教视频（无独立报告，详述）

- **做了什么**：写 [view_tasks.py](scripts/view_tasks.py)。（A）在仿真里对两个目标任务各取 4 个官方 init（编号 0、4 属测试池，10 属验证池，30 属备用），空动作稳定 10 步后截 agentview 与 wrist 图，拼成 [任务 34](reports/task-views/task34_between_plate_and_ramekin_inits.png)、[任务 38](reports/task-views/task38_table_center_inits.png) 两张图；（B）把示教 episode 1272 的两路相机拼成视频 [demo_task34…ep1272.mp4](reports/task-views/demo_task34_between_plate_and_ramekin_ep1272.mp4)（10 fps）。
- **结果（已验证）**：不同 init 之间物体位置只有几厘米的差别，肉眼看几乎一样；脚本运行约 1 分钟（CPU 渲染）。任务 38 的示教视频还没下载（episode 1283，需要 `file-028.mp4` 两路，约 50MB），所以没有对应的演示视频。
- **发现：图像朝向**
  - 现象：第一次出图时，仿真里柜子在画面左边，数据集示教里柜子在右边，左右镜像。
  - 原因：LIBERO 的原始图像需要旋转 180°（上下、左右都翻）才与数据集一致；之前的安装验证脚本 `check_libero.py` 只做了上下翻转，所以它保存的 `libero_agentview.png` 是左右镜像的。
  - 处理：`view_tasks.py` 改为旋转 180° 后，与数据集的 agentview、wrist 画面方向一致（已目视核对）。
  - 影响：以后在仿真里喂给策略的图像必须做同样的旋转，否则策略看到的是镜像画面；`check_libero.py` 本身未改动（它只是安装验证）。
- **运行方法**：见 [d2-tips.md](notes/d2-tips.md) 之后的补充教学；命令 `.\start-wm-lab.ps1 python /mnt/e/Research/Job/learning/scripts/view_tasks.py`。

## 2026-10-30　渲染后端探测：能否开窗口、能否用 GPU 渲染（无独立报告，详述）

- **起因**：用户问为什么环境是离屏渲染、能否像 Isaac Lab 那样实时开窗口。
- **方法**：探测 WSL 的图形支持；写 [gl_probe.py](scripts/gl_probe.py)，在一个只有球和地面的小场景里打印实际渲染器并粗测 100 帧 256×256 的耗时；另用 GLFW 创建一个隐藏窗口检查能否取得 OpenGL 上下文。
- **结果（已验证）**
  - WSL 里有 WSLg（`DISPLAY=:0`、`wayland-0`、`/mnt/wslg`）、`/dev/dxg`、Mesa 的 d3d12 驱动，说明可以在 Windows 桌面上显示 Linux 图形窗口。
  - GLFW 隐藏窗口创建成功，渲染器为 `llvmpipe`（CPU 软件渲染）。
  - 默认（`GALLIUM_DRIVER` 未设）：渲染器 `llvmpipe (LLVM 20.1.2)`，100 帧耗时 1.25–1.32 秒。
  - 设 `GALLIUM_DRIVER=d3d12`：渲染器 `D3D12 (NVIDIA GeForce RTX 2080)`，100 帧耗时 0.40 秒，约快 3 倍。
- **结论与限制**
  - "离屏"是 LIBERO 脚本的默认用法（`OffScreenRenderEnv`、`MUJOCO_GL=egl`），不是环境做不到开窗口。
  - GPU 渲染可以通过环境变量打开，但这只测了一个极简场景，没有测 LIBERO 的真实场景；也没有端到端测试过 LIBERO 的实时窗口。
  - 没有切换项目的渲染后端：切换会改变图像的渲染细节，与示教数据和已有验证不一致，需要用户决定。
  - 运行结束时会打印一段 EGL 清理阶段的报错，已通过显式 `renderer.close()` 避免。

## 2026-10-30　LIBERO 真实场景下 CPU 与 GPU 渲染的单步耗时（无独立报告，详述）

- **起因**：用户认为 CPU 渲染不适合这类工作，问别人通常用 GPU 还是 CPU。
- **方法**：[bench_render.py](scripts/bench_render.py)：LIBERO-Spatial 任务 0（任务 34），两路相机，分辨率 128 与 256；每个设置先重置并载入官方 init 0，空跑 20 步预热，再用固定动作计时 100 步。分别在默认设置和 `GALLIUM_DRIVER=d3d12` 下各跑一次。
- **结果（已验证，每个设置只跑了一次，没有重复，波动未知）**

  | 设置 | 128×128 每步 | 256×256 每步 |
  |---|---|---|
  | CPU（llvmpipe） | 217.8 毫秒（约 5 步/秒） | 209.0 毫秒（约 5 步/秒） |
  | GPU（d3d12，RTX 2080） | 131.4 毫秒（约 8 步/秒） | 129.7 毫秒（约 8 步/秒） |

- **发现**
  - 分辨率从 128 升到 256，耗时几乎不变，说明渲染不是单步耗时的主要部分；GPU 渲染每步省约 80 毫秒（约 40%），剩下约 130 毫秒来自物理仿真、控制器和 Python 开销。
  - 估算（粗略）：若 160 局、每局约 120 步（示教平均长度，成功即早停），约 19200 步，CPU 约 1.1 小时，GPU 约 0.7 小时，远低于路线图的 16 小时后台预算；此估算不含策略和 WM 推理耗时。
  - 训练使用示教数据，不开仿真，所以渲染器只影响评估阶段。
- **结论**：CPU 渲染更慢，但不是评估阶段的主要瓶颈；是否改用 GPU 渲染，等 D12 实测含推理的稳态延迟后再定。

## 2026-10-30　渲染改用 GPU，并试开实时窗口（无独立报告，详述）

- **决定**：用户要求此后所有渲染交给 GPU，并试开实时窗口。
- **改动**
  1. `wm-robot-lab/scripts/job-env.sh` 增加 `export GALLIUM_DRIVER="${GALLIUM_DRIVER:-d3d12}"`，默认走 GPU；要退回 CPU 时命令前加 `GALLIUM_DRIVER=llvmpipe`。
  2. 同步更新了 `README.md` 与 `wm-robot-lab/reports/libero-interface.md` 里关于渲染器的说明（保留 2026-10-12 的旧验证记录，并加了更新说明）。
- **验证（已验证）**
  - `gl_probe.py` 不加任何前缀：渲染器 `D3D12 (NVIDIA GeForce RTX 2080)`，100 帧 0.41 秒。
  - `verify.sh`（安装验证）退出码 0，全部通过，总耗时 22.36 秒（此前 CPU 渲染 35.1 秒）。该脚本重写了 `outputs/smoke/libero_check.json`（该文件被 `.gitignore` 排除）。
- **实时窗口**：[view_live.py](scripts/view_live.py) 用 `mujoco.viewer.launch_passive` 在 WSLg 里弹出窗口，并回放示教 episode 1272 的动作。
  - 结果：脚本运行通过，窗口在整个回放期间保持打开（`is_running()` 一直为真）；我没有亲眼看到窗口，需要用户确认画面。
  - 问题与处理：第一次运行退出码为 139（段错误），原因推断为同一进程里同时有离屏 EGL 上下文和 GLFW 窗口，清理阶段崩溃；结果打印后直接 `os._exit(0)`，之后退出码为 0。
  - 探索性发现（单次回放，非受控实验）：把示教动作逐条一对一地喂给仿真（官方 init 0，每条动作一步），环境判定任务成功。这提示示教的"每帧一条动作"可能与仿真的"一步一条动作"对应，数据标注的 10 fps 与仿真控制频率 20Hz 的差别可能只是时间标签，不影响逐步语义；但示教是否从这个 init 出发没有核对，只做了一次，不能当作结论，D2 需要正式核对。

## 2026-10-30　CPU 渲染、GPU 渲染与示教画面的对比（无独立报告，详述）

- **做了什么**：[compare_render.py](scripts/compare_render.py)：同一个仿真状态（任务 34、官方 init 0、空动作稳定 10 步、256×256、旋转 180°）分别用 CPU（`GALLIUM_DRIVER=llvmpipe`）和 GPU（`d3d12`）渲染，再与示教 episode 1272 的第 0 帧对比（[对比图](reports/task-views/render_compare.png)，每行依次是 CPU、GPU、示教第 0 帧、CPU 与 GPU 的差异放大 5 倍）。
- **结果（已验证；只对比了一个状态一帧，示教第 0 帧与"稳定 10 步后"的时刻不一定严格相同）**

  | 对比 | agentview 平均绝对差 | wrist 平均绝对差 | 差>10 的像素占比（agent / wrist） |
  |---|---|---|---|
  | CPU 渲染 vs GPU 渲染 | 0.83 / 255 | 0.74 / 255 | 0.0% / 0.0% |
  | GPU 渲染 vs 示教第 0 帧 | 7.31 / 255 | 12.05 / 255 | 14.1% / 21.6% |
  | CPU 渲染 vs 示教第 0 帧 | 7.80 / 255 | 12.24 / 255 | 14.3% / 22.3% |

- **结论**：CPU 与 GPU 渲染的差别不到 1 个灰度级，远小于仿真与示教画面的差别（7–12）；所以换 GPU 渲染不是图像分布变化的主要来源。仿真与示教画面的差别推断主要来自示教视频是有损压缩（画面更软，物体边缘模糊），对比图里能看到；物体摆放肉眼看与示教第 0 帧一致，提示 episode 1272 可能从 init 0 出发，但未严格验证。
- **后续**：按 `view_live.py` 的做法，窗口可以在评估循环中常驻；脚本现已默认隐藏查看器两侧的面板。

## 2026-10-30　实时窗口里机械臂显示为绿色、夹爪为蓝色（无独立报告，详述）

- **现象**：用户截图里机械臂是绿色（带白色斑块），夹爪是蓝色，颜色覆盖不均匀。
- **排查（已验证）**：读取模型中的 geom 分组：共 270 个，group 0 有 188 个、group 1 有 82 个。机器人的 group 0 几何（7 个）颜色为 (0, 0.5, 0) 绿色，夹爪的 group 0 几何（5 个）为 (0, 0, 0.5) 蓝色，group 0 里 188 个中有 186 个参与碰撞；机器人与夹爪的 group 1 几何是灰/白色的外观网格；物体的 group 0 几何是半透明灰色。
- **结论**：group 0 是碰撞几何，group 1 是外观。MuJoCo 查看器默认两组一起画，碰撞几何与外观网格表面重叠，产生闪烁的斑块；仿真相机只渲染 group 1，所以相机图像里机械臂是正常的白/灰色。这是预期行为，不是渲染错误，也不影响相机观测。
- **处理**：`view_live.py` 默认只显示 group 1；命令行第 3 个参数写 `collision` 可同时显示碰撞几何。改后脚本运行通过（退出码 0）；画面效果待用户确认。

## 2026-10-30　d2-h3 任务卡

- 报告：[task-cards.md](reports/task-cards.md)；映射文件 [tasks.yaml](configs/tasks.yaml)；脚本 [build_task_manifest.py](scripts/build_task_manifest.py)。
- 梗概：两个任务（数据集编号 34、38）的物体和目标相同，仅两个碗的初始位置（及语言）不同，所以仅凭图像就能区分任务，**不能宣称语言控制**；示教各 45、46 条，全部使用；示教起点与官方 init 的机械臂位置比较没有发现一一对应，但物体位置未比较，泄漏风险未排除。

## 2026-10-30　d2-h4 按 episode 划分、窗口索引与训练统计（无独立报告，详述）

- **产物**：[splits.json](data/manifests/splits.json)（分区 ID）、[train_stats.json](data/manifests/train_stats.json)（训练统计）、[data_windows.py](src/data_windows.py)（读数据、划分、窗口、统计）、[make_splits.py](scripts/make_splits.py)（生成）、[check_splits.py](scripts/check_splits.py)（断言）。
- **划分规则**：两个任务各自按 episode 划分（任务分层）：episode 编号排序后用 `numpy.random.default_rng(7)` 打乱，先取测试、再取验证，其余为训练；验证、测试各取 `max(1, round(0.15·n))` 个。结果：

  | 任务 | 训练 | 验证 | 测试 | 训练 / 验证 / 测试帧数 |
  |---|---|---|---|---|
  | 34（共 45） | 31 | 7 | 7 | 3053 / 746 / 688 |
  | 38（共 46） | 32 | 7 | 7 | 3705 / 825 / 813 |

- **窗口约定**：起点第 t 行，状态取 `s_t..s_{t+H}`（H+1 个），动作取 `a_t..a_{t+H-1}`（H 个）；一个长度为 L 的 episode 有 `L-H` 个窗口，起点 0 到 `L-1-H`；每个 episode 的最后 H 行不当起点，最后一行的动作没有下一个状态，不参与。H=1 为单步转移。数量：H=1 的训练、验证、测试分别 6695 / 1557 / 1487；H=5 为 6443 / 1501 / 1431。
- **统计量**：只用训练分区（63 个 episode、6758 帧、6695 个转移）计算 state、action、`delta_state`（`s_{t+1}-s_t`，供一步预测基线）的均值和标准差，两个任务合并；没有零方差维度；最小标准差 state 0.0169、action 0.0372、delta 0.00152。标准化统一为 `(x-均值)/(标准差+1e-6)`。action 第 7 维是 ±1 的夹爪开关，可以不标准化。
- **断言（已验证）**：`check_splits.py` 共 27 项全部通过：
  - 分区两两无交集、合起来恰好是全部 91 个 episode、每任务至少 1 个验证和 1 个测试、同一个种子能复现；
  - 窗口数等于 `Σ(L-H)` 且与暴力枚举一致、起点终点都在本分区同一 episode 内、帧号差恰为 H、不越界；
  - 用训练分区重算统计与文件完全一致、episode 摘要一致、标准化后三个分区全部有限；
  - 4 项反向测试（故意制造错误：验证 episode 混入训练、丢掉测试 episode、取越界窗口、把验证集算进统计），断言都能抓住。
- **要注意的局限**
  - "同一个种子可复现"检查的是确定性，不能证明划分本身合理；
  - 示教 episode 的测试分区只用于最终报告示教层面的指标，不等同于闭环仿真的测试 init 池（见 [task-cards.md](reports/task-cards.md)）；
  - 划分和统计量已写入文件并冻结，之后不要为了让验证或测试结果更好看而重新划分。
- **审计过程中修正的一处**：第一版 `check_splits.py` 里有一项"零方差维度"检查写成了恒为真（`... or True`），发现后改为"登记的零方差维度与重新计算一致"。

## 2026-10-30　d2-h5 下载与特征提取脚手架（无独立报告，详述）

- **下载（已验证）**：[download_assets.py](scripts/download_assets.py)，清单见 [assets.yaml](configs/assets.yaml)。
  - 示教视频：两个任务全部 91 个 episode 涉及 20 个 mp4（两路相机各 10 个），合计约 418MB（含此前已下的元数据和表格），逐个校验大小与 Hub 一致；任务 38 的示教视频也已下载。
  - ResNet18：torchvision `IMAGENET1K_V1`，46.8MB，sha256 前缀 `f37072fd` 与官方文件名一致。
  - 文本编码器：`sentence-transformers/all-MiniLM-L6-v2`，固定版本 `1110a243…`，92MB，384 维；用 transformers 5.5.4 加载并编码了两条任务指令，得 (2, 384)，两条指令的余弦相似度 0.806。加载时有一条 `position_ids UNEXPECTED` 提示，是该库已知的无害提示。
  - 全部放在被 `.gitignore` 排除的目录里，没有进仓库。
- **脚手架**：[encode_features.py](src/encode_features.py)：三个 ★ 函数（`build_visual_encoder`、`preprocess`、`encode_frames`）留给用户写，其余（读视频、缓存、元数据、文本缓存）已写好；[check_features.py](scripts/check_features.py) 检查用户写的函数。
- **检查器自身的验证**：我用自己写的参考解答通过全部 22 项；又故意制造 8 种错误版本（不调用 eval、不冻结、不关梯度、不除以 255、均值写成一个数、不加载预训练权重、拼接顺序错、没换掉全连接层），每一种都被检查器抓住。
- **过程中发现并修正的问题**：检查器第一版有两处自身错误——没设置 `TORCH_HOME` 导致找不到权重文件；缓存函数在临时目录下算相对路径报错。另外"不关梯度"在参数已冻结时不改变结果，只靠看输出发现不了，改为用前向钩子记录前向时的梯度开关。
- **待办**：用户完成三个 ★ 函数后运行检查器，再运行 `encode_features.py` 缓存初始小子集（2 条训练 + 1 条验证）。

## 2026-10-31　腾出 C 盘空间，并把项目搬进 WSL 本地盘（无独立报告，详述）

- **起因**：10-30 讨论过，项目放在 E 盘时 Python 经 `/mnt/e` 读文件要跨文件系统，VS Code 也弹出了"文件存储"提示；当时没搬，是因为 WSL 的虚拟磁盘文件在 C 盘，C 盘只剩 25.9GB。
- **腾空间（已验证）**：C 盘的 Windows 侧 uv 缓存 `AppData\Local\uv\cache` 占 64.8GB（其中 `archive-v0` 62.4GB），与 WSL 里的项目环境互相独立。`uv cache prune` 等锁等了 300 秒超时，原因是 Blender 的 MCP 扩展常驻着两个 `uv run blender-mcp` 进程握着缓存锁；改用 `uv cache clean --force`（用户自己执行）。清之前抽查确认扩展的虚拟环境文件与缓存是硬链接，删缓存不影响它；清后缓存剩 0GB，扩展环境文件仍在，C 盘剩余 **25.9GB → 89.4GB**。NVIDIA 着色器缓存（35.5GB）和 `Temp\wsl-crashes`（6.7GB）还没清，等用户决定。
- **搬迁**：目标位置 `/home/denni/Job`。
  - 做法：`rsync -a` 把 `E:\Research\Job` 整个复制过去（3157 个文件、7 个符号链接，约 1.06GB，用时 39 秒）；E 盘原目录**没有删**，作为备份。复制后按文件内容校验和对比，两边逐字节一致；7 个模型缓存符号链接全部有效。
  - 仓库：`.git` 随目录一起复制，复制后 `git status`（9 项改动）与原仓库完全一致，`git fsck` 无报错；取消了 E 盘上为绕开权限位设的 `core.filemode=false`，用 Linux 默认值。
  - 改路径：先检查虚拟环境里没有写死项目路径；然后把 `learning/scripts`、`learning/src`、`start-wm-lab.ps1` 里的 `/mnt/e/Research/Job` 换成 `/home/denni/Job`（共 20 个文件），并把脚本用法注释里的 `.\start-wm-lab.ps1` 改成 `bash scripts/run.sh`。**必须改的一处**是 LIBERO 配置 `wm-robot-lab/.cache/libero/config.yaml` 的 `datasets` 和 `assets`，原来指向 `/mnt/e/...`。
  - 改文档：`README.md`（"进入环境"整段按 WSL 终端流程重写）、`wm-robot-lab/reports/environment-acceptance.md`、`notes/d1-tips.md` 的 Tip 15。
- **验证（已验证，每项只跑了一次）**
  - `check_splits.py`：旧位置 27/27 通过、7.2 秒；新位置 27/27 通过、1.9 秒（读小文件快约 3.8 倍，与 10-30 的实测 6.9 秒对 1.7 秒一致）。
  - `check_libero.py`：经 PowerShell 启动桥 `& "\\wsl.localhost\Ubuntu-24.04\home\denni\Job\start-wm-lab.ps1" python scripts/check_libero.py` 运行，状态 passed，渲染器 `D3D12 (NVIDIA GeForce RTX 2080)`，30 步，22.76 秒。
  - `check_features.py`：能找到模块和数据，三个 ★ 函数仍是"尚未实现"，与复制前一致。
- **没有验证的**：没有做"让旧路径完全不可访问"的隔离测试，只靠"新副本里代码和配置无 `/mnt/e` 残留"和上面的耗时变化来判断读的是新位置。
- **git 推送凭据（已验证）**：WSL 的 git 原本没有 GitHub 登录信息（报 `could not read Username`）。经用户同意，在 WSL 的全局 git 配置里加了一项 `credential.helper`，指向 Windows 的 Git Credential Manager（`/mnt/c/Program Files/Git/mingw64/bin/git-credential-manager.exe`），借用 Windows 上已保存的登录，没有改动配置里的其他项。验证：`git ls-remote --heads origin` 返回 `main` 的提交 `2a284fd`，与本地 HEAD 一致；`git push --dry-run origin main` 显示 Everything up-to-date，即连通性和写权限都通过，但没有上传任何内容，真正的推送留到下次同步。
- **此前条目里的路径是搬迁前的**：读到 `/mnt/e/Research/Job` 请换成 `/home/denni/Job`，`.\start-wm-lab.ps1` 换成 `bash scripts/run.sh`（PowerShell 里仍可用上面那种写法）。

## 2026-11-01　同步到 GitHub：换行符问题与 WSL interop 失效（无独立报告，详述）

- **提交（已验证）**：`52d207c`，23 个文件，+742／−54，信息里没有归属行。提交者沿用此前所有提交的 Yuhan Yan；WSL 里没有设置 `user.name`／`user.email`，这次用一次性 `-c` 参数提供，没有改任何 git 配置。提交前扫描禁用词：待提交内容、文件名、提交信息均为 0；提交后对全部 7 个提交（信息、作者、文件内容）再扫，0。
- **换行符问题**
  - 现象：`git status` 把 `world-model-roadmap.html` 报成改了近 5000 行（2444 行全变）。检查（已验证）：忽略行尾后差异为 0；仓库里存的是 LF（0 个 CR），工作区那份是 CRLF（2444／2444 行含 CR）。`README.md`、`logbook.md`、`libero-interface.md`、`check_features.py`、`encode_features.py` 也是整份 CRLF，来自 Windows 一侧的工具。
  - 风险：WSL 的 git 设了 `core.autocrlf=false`，不会像 Windows 的 git 那样在提交时把 CRLF 转回 LF，直接提交会把这些文件整份改成 CRLF，历史里出现几千行假改动。
  - 做法：暂存时用 `git -c core.autocrlf=input add -A`（只对这一条命令有效）；暂存后用 `git ls-files --eol` 确认暂存区 crlf 文件数为 0、mixed 为 0。路线图 html 和 `libero-interface.md` 内容没变，归一化后与 HEAD 相同，所以没进这次提交。提交后把这 4 个文档的工作区也改成 LF（`sed 's/\r$//'`，内容不变，与提交逐字节一致）。
  - 一个小坑（已验证）：改成 LF 后 `git status` 仍把它们列为已修改。哈希对比证明内容相同；原因是索引里记着提交那一刻工作区文件的大小，换行符一改大小就变了。重新 `git add` 这几个文件刷新记录即可（不产生新内容）。
  - 没查清的：暂存后 `git diff --cached --numstat` 仍显示 `README.md` "105 增 98 删"，而加 `-w` 和提交对象的统计（`git show --stat`）都是 37 行。提交内容经逐字节对比无误，只是这个显示数字的原因没弄清。
  - **已设置（用户同意）**：`git config --local core.autocrlf input`，只写进这个仓库的 `.git/config`，全局配置里的 `false` 没动。验证（已验证）：用 `git hash-object --stdin --path=demo.md` 分别对 CRLF 和 LF 的同一段内容算哈希，两者相同，即以后 `git add` 时 CRLF 会自动转成 LF，不必再手动加参数；设置后 `git status` 没有变化。它只在 `git add` 时转换，不会改动工作区文件，也不影响 E 盘备份仓库。以后添加 CRLF 文件时会看到 `CRLF will be replaced by LF` 的提示，是正常的。
- **推送**：WSL 里的 `git push` 因 interop 失效（见速查第 5 条）失败；改用 Windows 的 git 一次性推送成功：`2a284fd..52d207c  main -> main`。核对（已验证）：远端 `main` = `52d207c` = 本地 HEAD；本地与 `origin/main` 无领先落后；未登录访问仓库接口返回 404，仍为私有。
- **WSL 里 "Research 下的 Job"**：就是 E 盘旧备份（速查第 4 条）。

## 2026-11-06　d2-h5 完成：特征缓存、解码错位一帧的问题、配套练习（无独立报告，详述）

- **三个 ★ 函数**：`build_visual_encoder`、`preprocess`、`encode_frames` 已写好并通过检查器。它们没有由用户亲手写：用户中途决定改为直接写好，再把需要掌握的知识点做成练习题（见下）。写法对应各函数说明里的步骤：造 `resnet18` 并装上预训练权重、`fc` 换成 `Identity`、`eval()` 并冻结；除以 255、缩放、逐通道归一化；分批、`no_grad`、拼回。
  - 检查器 `check_features.py`：**23/23 通过**（原 22 项加本次新增 1 项回归检查，见下）。
- **发现并修正：按时间区间解码会错位一帧（已验证）**
  - 现象：缓存第二个训练 episode（1283）时，`decode_episode` 里的断言报错：解码出 136 帧，元数据长度是 135。
  - 原因：元数据里的 `from_timestamp` 有浮点误差，1283 的起点是 `49.99999999999999`（应为 50.0）。按时间区间取帧时，上一个 episode 的最后一帧（时间 49.9）被一起取进来：**多 1 帧，而且整段帧都往前错位 1 帧**。
  - 范围（脚本实测，每个 episode 都解码了一次）：91 个 episode 中 **55 个**受影响（任务 34：30／45；任务 38：25／46），多出的帧数全是 1，两路相机受影响的 episode 完全相同。
  - 修法：改按帧号取：`first = round(from_timestamp × fps)`，取 `[first, first + length)`，并断言第一帧的时间戳与 `from_timestamp` 相差不到半帧。按帧号取在全部 91×2 个视频上帧数都等于元数据长度。检查器新增一项回归检查：episode 1283 必须解出 135 帧，且第 0 帧不能等于上一个 episode（1282）的最后一帧。
  - 对旧结果的影响（看了代码和涉及的 episode，没有重跑旧脚本）：`audit_episode.py`、`verify_episode_video.py`、`compare_render.py` 都只用 episode 1272，它的起点 `607.9` 没有浮点误差，84 帧与元数据一致，所以之前的结论不受影响。`view_tasks.py` 给任务 38 取的是 episode 1283，会受影响，已同样改为按帧号取；任务 38 的示教视频此前没有生成过，所以没有已产出的结果被污染，改后的 `view_tasks.py` 还没有重跑。
  - 教训：是"解码帧数必须等于元数据长度"这条断言拦住了它。没有这条断言，55 个 episode 的特征会悄悄错位一帧后存进缓存。
- **特征缓存（已验证）**
  - 先跑初始小子集（训练 1273、1283，验证 1300，两路相机），再全量：91 个 episode × 2 路相机 = 182 个 npz，外加文本特征。全量用时约 56 秒（含模型加载和视频解码）。
  - 逐文件核对：182 个文件全部存在；每个 `features` 的形状是 (该 episode 帧数, 512)、float32、无 NaN／inf；`frame_index` 是 0 到 L−1；记录的 `image_size`＝128、episode 编号和相机名都对；两路相机的特征不相同。帧数合计 19660（训练 13516、验证 3142、测试 3002，两路相机合计），特征文件共 40.7MB。
  - 设置：输入尺寸 128（与仿真评测一致）、批大小 64；视觉 512 维（冻结的 ResNet18）、文本 384 维（`all-MiniLM-L6-v2`，只有 2 条唯一指令）。元数据写在 [encoder.yaml](configs/encoder.yaml)。
  - 耗时和显存：只算编码，中位数 1.19 毫秒／帧（最小 0.90；第一个 episode 是 8.77，含 GPU 预热）。峰值显存 333MB，这是 `torch.cuda.max_memory_allocated` 的值（批 64、尺寸 128），只是 PyTorch 分配器的数，不含 CUDA 上下文，不等于 `nvidia-smi` 看到的占用。视频解码的时间没有计入。
  - 特征目录在被 `.gitignore` 排除的 `data/` 下，没有进仓库。
- **没有验证的、还没决定的**：这些特征对下游任务有没有用，还没评估（要等 d2-h6 的基线）；输入尺寸 128 还是 224 没做对比，目前只是沿用默认值，要换的话删掉特征目录重跑即可（约 1 分钟）。
- **配套练习（检查器已验证）**：[exercises/](exercises/) 把这条流程里需要掌握的知识点拆成 19 道小题，每题只练一个点。题目 [torch_basics.py](exercises/torch_basics.py)，检查器 [check_torch_basics.py](exercises/check_torch_basics.py)，参考答案 [torch_basics_answers.py](exercises/torch_basics_answers.py)（先自己做，再对照）。
  - 内容：E01–E03 调用函数与函数本身的区别、给网络换最后一层；E04–E07 `eval`、冻结、`no_grad`、BatchNorm 为什么依赖批；E08–E12 数据类型、维度顺序、广播（E12 是选择题）、缩放；E13–E14 分批处理再拼回；E15 帧号与浮点数（上面那个真实问题）；E16–E19 余弦相似度、张量转 numpy、存取 npz。
  - 用法：`bash scripts/run.sh python ~/Job/learning/exercises/check_torch_basics.py`，后面可加题号，只检查那几题；没做的题显示"尚未做"，不影响其他题。
  - 检查器自身的验证：参考答案 19／19 通过；原样的题目文件全部显示"尚未做"，退出码 1；另外人为造了 34 个典型错误版本（返回函数本身、没 `eval`、没 `no_grad`、均值没变形成 (1,3,1,1)、用 `int()` 截断帧号、丢最后一批、直接 `.numpy()` 等），全部被抓住。
  - 没验证的：题目的难度顺序只是估计，还没有人实际做过一遍。
  - 知识点说明（含易错点和面试问答）后来补在 [d2-h5-features.md](exercises/notes/d2-h5-features.md)，见下面 2026-11-06 的“学习资料”条目。
- **其他**：这次编辑过的几个 Python 文件一度变成 CRLF 换行，已转回 LF，`git ls-files --eol` 显示工作区为 LF。

## 2026-11-06　d2-h6 一步预测基线：复制与线性残差回归（无独立报告，详述）

- **产物**：[prediction_baselines.py](src/prediction_baselines.py)（数据、两个基线、评估）、[run_baselines.py](scripts/run_baselines.py)（运行并写表）、[check_baselines.py](scripts/check_baselines.py)（核对）、误差表 [one-step-baselines.csv](reports/one-step-baselines.csv) 和明细 [one-step-baselines.json](reports/one-step-baselines.json)。代码是我直接写的，不是用户亲手写的（用户说“直接开始”）。
- **做了什么**：已知 `(z_t, s_t, a_t)`，预测 `(z_{t+1}, s_{t+1})`。z 是 d2-h5 缓存的 512 维视觉特征，s 是 8 维状态，a 是 7 维动作；转移沿用 d2-h4 的单步窗口索引。
  - **复制**：预测下一步 = 这一步。
  - **线性残差回归**：用标准化后的 `[z, s, a]`（527 维）线性预测标准化后的变化量 `Δz`、`Δs`，再加回当前值。岭回归闭式解，截距不惩罚；`Δz` 和 `Δs` 各拟合一个，λ 各选各的。另外多拟合一个**不用动作**的版本当对照。
  - **λ 的选法**：只在训练分区内部做 5 折交叉验证，按 episode 分组（候选 0.01–10⁵，15 个对数等距值），**没有用验证集挑**。选出 λ(latent)=1000，λ(state)=100（不用动作时都是 1000），都不在网格边缘。
  - **统一规矩**：两个基线在同一批 1557 个验证转移（14 个验证 episode）上比；误差除以训练分区里该量自己的标准差再平方取均值，所以 latent 与 state 各自可比；均值和标准差只用训练分区（与 `train_stats.json` 逐项一致）；测试分区没有加载。
  - **训练预算**：6695 个训练转移，输入 527 维，参数 274560 个；numpy float64 在 CPU 上闭式求解，含交叉验证约 4–12 秒（几次运行有波动）。没有遇到高维求逆超时，所以不需要退到降维或 SGD。
  - **事先定的**：主表用第三人称相机 `image`（agentview）；腕部相机 `image2` 作为补充一起报告，主表相机在看结果之前就定了，没有按验证结果挑。
- **结果（已验证）**，验证集全体 1557 个转移，主表相机 agentview，括号里是对验证 episode 整条有放回重抽样 2000 次的 95% 区间：

  | 方法 | latent 误差 | 比复制 | state 误差 | 比复制 |
  |---|---|---|---|---|
  | 复制 | 0.1981 | 1 | 0.00473 | 1 |
  | 线性，不用动作 | 0.1662 | 0.839（0.813–0.868） | 0.00280 | 0.591（0.511–0.661） |
  | 线性，用动作 | 0.1658 | 0.837（0.811–0.866） | 0.00112 | 0.236（0.205–0.267） |

  - 腕部相机：latent 复制 0.2162，线性 0.1860（比复制 0.861），用动作 0.1857（0.859）；state 数值基本相同（比复制 0.547／0.239）。
  - 分任务（agentview，用动作）：任务 34 state 0.00587→0.00146（0.248）、latent 比复制 0.853；任务 38 state 0.00371→0.00081（0.219）、latent 0.823。每个任务只有 7 个验证 episode，区间更宽（见 CSV）。
  - **线性在两个目标上都优于复制**，没有出现“不优于复制”的情况；agentview 的 512 维 latent 里没有任何一维比复制差，腕部相机有 2 维略差（最大 1.056）。
  - **动作对 state 的贡献很大，对 latent 几乎没有**：用动作比不用动作，state 误差为 0.400（0.364–0.435），latent 为 0.998（0.996–0.999）。latent 这个区间虽然不含 1，但实际只差 0.2%。
  - state 各维（agentview，用动作，误差占复制的比例，维度从 0 数起）：第 0、1、2、4 维约 0.03–0.06；第 3、5 维约 0.25；第 6、7 维约 0.38。按此前推断的维度顺序（0–2 位置、3–5 轴角朝向、6–7 夹爪），位置几乎被解释完，朝向三维里有一维（第 4 维）也几乎解释完、另两维还剩约四分之一，夹爪两维剩得最多；这与此前观察到的“夹爪指令发出后约 8 帧才闭合完”相符。（维度含义和这个因果解释都是推断，没验证。）
  - 复制的 state 误差 0.00473 与预习演示一致（那次 0.00473，线性 0.00114；本次线性 0.00112，输入多了 z，λ 由训练内交叉验证选）。
- **解读（推断，没验证）**
  - 视觉特征相邻帧的变化相对其整体波动很大（Δz 标准差／z 标准差的中位数 0.41，而相邻帧状态变化只有全体标准差的 2.6%–6.2%），所以 latent 的复制误差本来就大，线性只把它降低了约 16%。
  - “动作在 latent 上几乎没有额外贡献”只说明**线性模型 + 单帧特征**抓不到；不能推出动作对视觉变化没有用，非线性模型、短历史都可能不同。视频压缩带来的帧间抖动也可能占去一部分 latent 变化，这点没有量化。
  - 对后续的意义：一个世界模型要在 state 上显出价值，得明显低于 0.00112；在 latent 上，要明显低于 0.1658。
- **核对（已验证）**：`check_baselines.py` **31／31 通过**。
  - 目标确实是 t+1（用 t+2 作目标，复制的 state 误差会大 3.9 倍：0.00473 → 0.01855）；
  - 手算两条验证转移（任务 34 的 1300 号第 7→8 步、任务 38 的 1287 号第 20→21 步），直接读 parquet 和 npz，复制基线的 state、latent 误差都与库函数一致；
  - 训练统计与 d2-h4 的 `train_stats.json` 一致，测试分区的特征行仍为 NaN（没被加载）；
  - 零动作、50 个完全相同的转移、动作维零方差：预测都有限；
  - 岭回归与“数据增广 + lstsq”的独立实现一致（最大差 3.8×10⁻¹⁴）；λ 极大时预测精确等于“当前 + 训练平均变化量”；
  - 把训练集的动作打乱后，state 误差从 0.00112 变成 0.00296，与不用动作的 0.00297 一样——说明动作的作用是真实的，不是代码把答案漏进去了。
  - **核对脚本自身的验证**：8 个故意写错的版本（z 目标错成 t+2、s 目标错成 s_t、统计混进验证集、预测忘了加当前值、截距被惩罚、复制基线偷看答案、标准化去掉 eps、变化量没还原均值）都被抓住；其中“t+2”第一版是靠下标越界崩溃，不算检查项抓住，换成不越界的写法后被 10 项检查抓住。
  - **核对脚本自己写错了两处，已改**：重复状态的测试漏了把动作也复制，输入并不相同；λ→∞ 的预期我先写成“误差与复制相差 5% 以内”，实测 state 差了 6%（0.940），原因是训练平均变化量不为 0，应当检验的是精确等式，改后通过。
- **没有验证、局限**
  - 验证集只有 14 个 episode，区间只量化“换一批验证 episode 会晃多少”，不含训练随机性；划分只用了种子 7 这一次。
  - 只用当前一帧；没有历史，也没有处理动作与状态约一步的滞后（见 [d2-tips.md](notes/d2-tips.md) 的 Tip 5）。
  - 这是示教数据上的一步预测，不是闭环结果；测试分区这一步完全没有碰，所以这些数字还没有在测试分区上复现过。
  - 输入尺寸 128 与 224 没有比较；z 里有 2 维训练标准差小于 0.01，标准化会放大它们，影响未查。
- **配套学习材料**：知识点笔记（含易错点和面试问答）[d2-h6-baselines.md](exercises/notes/d2-h6-baselines.md)，练习 B01–B14 见 [baselines_basics.py](exercises/baselines_basics.py)，总入口 [exercises/README.md](exercises/README.md)（详见下面“学习资料”条目）。

## 2026-11-06　学习资料：知识点笔记 + 实操题（无独立报告，详述）

- **起因**：用户要求以后“活我来干、你负责学习以应对面试”，每个完成的任务都要有“知识点说明 + 实操题”放在一起，重点是容易出问题的地方、实现思路和具体操作；之前那套题也要补知识点说明。
- **位置**：[exercises/](exercises/)。总入口是学习地图 [exercises/README.md](exercises/README.md)（登记每个任务的笔记、题目、检查命令、学习顺序和可信度说明）。
- **新增**
  - 笔记 [d2-h5-features.md](exercises/notes/d2-h5-features.md)（补写）：为什么冻结并缓存特征、ResNet18 与去掉最后一层、`eval`／`requires_grad_(False)`／`no_grad` 的区别、BatchNorm、预处理与广播陷阱、分批、视频帧号与浮点误差（55／91 个 episode 的错位）、缓存设计、文本特征；16 条易错点表、12 个面试问答、题号对照与自检清单。
  - 笔记 [d2-h6-baselines.md](exercises/notes/d2-h6-baselines.md)：基线与残差目标、只用训练集的标准化、岭回归与截距不惩罚、按 episode 分组的交叉验证、σ 单位的评估口径、按 episode 的 bootstrap、五种对照实验；15 条易错点表、12 个面试问答、结果“可以说／不能说”、命令与自检清单。
  - 练习 [baselines_basics.py](exercises/baselines_basics.py)：B01–B14（转移行号、只用训练集标准化与还原、按 episode 分组 K 折、变化量目标、σ 单位 MSE 与均值之比、岭回归闭式解与预测、训练内选 λ、按 episode 的区间、迷你完整流程）加一组 10 道选择题（B13，正确选项分布在 A–D，检查器里只存哈希，答对才给解释）；检查器 [check_baselines_basics.py](exercises/check_baselines_basics.py)；参考答案 [baselines_basics_answers.py](exercises/baselines_basics_answers.py)。
- **检查器的验证（已验证）**：参考答案 14／14 通过；题目原样 0／14、全部显示“尚未做”；另造了 29 个典型错误版本（含 episode 末行、用验证集统计量、漏 eps、按行分折、截距被惩罚、忘了还原、区间按行抽样、5%／95% 分位数等），**抓住 28 个**。漏掉的一个是“变化量的标准化统计量改用验证集”：岭回归对目标列的缩放平移不变，预测与正确版本一致，属于数学上等价的版本，不是检查器的漏洞；这点已写进笔记与 B14 的说明。题目设计里有两个专门的陷阱数据：B09 用带大偏移的 X、Y 抓“没居中／截距被惩罚”，B11 用“每个 episode 有独特指纹”的数据抓“按行分折导致泄漏”。
- **没验证的**：题目的难度顺序只是估计，没有人实际做过一遍；笔记里“面试问答”是口头回答模板，没有经过真实面试检验；d2-h5 笔记里“换输入尺寸”的命令没有实际运行过。
- **之后的约定**：d2-h7 起，每完成一个任务就新增 `notes/<任务>.md` 和一套题，并登记到 [exercises/README.md](exercises/README.md)。
- **补写 d2-h2、d2-h4**（同日，用户要求）
  - 笔记 [d2-h2-data-audit.md](exercises/notes/d2-h2-data-audit.md)：数据集结构、审计的 8 类检查、float32 时间戳与 NaN 陷阱、增量还是绝对的判别及局限、滞后对齐与措辞、饱和与自主变化、结论分级；13 条易错点、10 个面试问答。
  - 笔记 [d2-h4-splits-windows.md](exercises/notes/d2-h4-splits-windows.md)：为什么按 episode、任务分层与 round 细节、可复现不等于合理、窗口数 L−H、统计量泄漏与零方差的浮点陷阱、示教测试分区与闭环测试池的区别、反向测试；15 条易错点、9 个面试问答。
  - 练习 [data_audit_basics.py](exercises/data_audit_basics.py)（A01–A08）、[splits_basics.py](exercises/splits_basics.py)（S01–S08），各配检查器和参考答案。S01、S03、S04 会拿你的函数去复现项目里真实冻结的 `splits.json`、窗口数 6695／6443、`train_stats.json`。
  - **检查器验证（已验证）**：两套参考答案各 8／8 通过，原样题目各 0／8、全部“尚未做”；造了 24 个错误版本，**抓住 23 个**（d2-h2 的 12 个中抓住 11 个，d2-h4 的 12 个全抓住）。漏掉的一个是“A07 里水平相关配错了一行（用下一时刻位置）”：在我造的增量／绝对两类合成数据上，两种配法的结论相同，这是测试数据区分力的局限，没有修。
  - **发现并记录的一处已知局限**：`audit_episode.py` 仍按时间区间解码视频，只对 episode 1272 验证过（起点 607.9 没有浮点误差）；换别的 episode 前要改成按帧号取（见 d2-h5 的解码问题）。该脚本里有“解码帧数 = episode 帧数”的检查，遇到错位会明确报错，不会悄悄出错。这次没有改动脚本。
  - 没验证：难度顺序只是估计；面试问答是回答模板，没有经过真实面试检验。

## 2026-11-06　d3-h2 行为克隆策略与训练接口（无独立报告，详述）

- **产物**：[bc_policy.py](src/bc_policy.py)（模型、标准化器、分项损失、推理）、[train_bc.py](src/train_bc.py)（数据读取、训练一步、评估、训练循环、checkpoint、真实单 batch 验收 `--smoke`）、[bc.yaml](configs/bc.yaml)（维度、hidden、优化器、种子、归一化路径）、核对脚本 [check_bc.py](scripts/check_bc.py)。代码是我写的，不是用户亲手写的。
- **设计**：观测 = 拼接 `[z_t（第三人称相机 `image` 的 512 维冻结特征）, s_t（8 维状态）]`，共 520 维，按训练集统计量标准化；网络 `520→256→256→7`（两个隐藏层、ReLU、输出层无激活），20 万参数，没有编码器；输出是 7 维标准化后的单步动作——前 6 维按训练统计标准化，第 7 维夹爪是 ±1 开关，原样（均值 0、尺度 1）；损失 = 连续 6 维 MSE + 1.0 × 夹爪 MSE，分项记录；AdamW（lr 3e-4、weight decay 1e-4）、梯度裁剪 1.0、batch 256、种子 7。样本是分区里的每一帧 `(z_t, s_t) → a_t`（训练 6758 帧、验证 1571 帧），测试分区不加载。
- **真实单 batch 验收（已验证）**
  - 一个真实训练 batch：输入 (256, 520) → 输出 (256, 7)；参数 200967 个；一次更新：loss 2.098（连续 1.062、夹爪 1.036，初始值约为 1+1，与标准化后的标签方差约 1 相符），梯度范数（裁剪前）1.934，6／6 组参数张量发生变化；峰值显存 23.5MB（`torch.cuda.max_memory_allocated`，PyTorch 分配器口径，RTX 2080，不含 CUDA 上下文）。
  - 保存再重载：同样输入加载前后预测最大差 0。
  - 路线图三条检查全部满足：batch 输出 [B,7]、损失与梯度有限、动作统计只来自训练分区且编码器不在模型里；checkpoint 含权重、优化器、step、配置、标准化参数和统计索引（训练 episode 摘要、`train_stats.json` 文件哈希）；加载前后预测一致。
- **核对脚本 [check_bc.py](scripts/check_bc.py)：42／42 通过**（已验证）。除路线图要求外还查了：手算 3 个训练样本，观测与标签来自同一行，且标签不是 a_{t+1}；反标准化(标准化(a)) ≈ a；训练统计与 d2-h4 的文件一致、z 的统计独立重算一致；训练若干步后缓存的特征文件逐字节不变；**续训一步等价性**（重载后继续一步与不中断的参数完全一致，说明优化器状态也恢复了）；缺字段的 checkpoint 被拒绝；固定种子下两次初始化的权重、数据顺序、第一次更新的损失与梯度范数相同（CPU）；同一批上训练 30 步损失 2.098 → 0.712（只说明训练循环有效，不代表策略有用）；评估函数与整个验证集一次算一致。
- **核对脚本自身的验证（已验证）**：造了 13 个错误版本（夹爪被标准化、z 统计混进验证集、标签用了下一帧、观测排布颠倒、checkpoint 不存优化器、重载不恢复优化器、夹爪损失用错维、评估不加权、评估不切 eval、DataLoader 不固定种子、推理不裁剪、模型里混进卷积层、训练步骤改写特征文件），**抓住 12 个**。漏掉的一个是我写的错误版本其实没改变文件内容：numpy 写 npz 时压缩包里的时间戳固定，写回相同数据得到逐字节相同的文件，所以检查通过是对的；换成真的改动数据的版本后被抓住（那一次会写真实缓存文件，我先备份、跑完恢复并核对了哈希相同）。
- **过程中发现并修正的两处**：① `float(loss)` 对带计算图的张量会触发警告，改为 `float(loss.detach())`；② 保存 checkpoint 时直接存 `torch.__version__`，用 `weights_only=True` 重载报 `Unsupported global: ...TorchVersion`（它是 str 的子类），改存 `str(torch.__version__)`，并写进了练习题（C07、q6）。
- **决定与理由（可改）**：把“两层 MLP”理解为两个隐藏层（d3-h5 的世界模型也写作“两层 hidden256”）；只用第三人称相机（与 d2-h6 基线主表一致），腕部相机留作配置；夹爪先用 MSE（按路线图的“MSE／夹爪分项 loss”），是否改成分类损失没有比较；优化器与学习率都是初始值，没有调过。
- **没验证／局限**：**没有做真实训练**，没有任何闭环成功率；GPU 上的可复现性没有验证，CPU 上验证了；单次更新在 GPU 上做过，没有与 CPU 逐位比较；多相机输入没有测试；验证集标准化后偶有较大值（|x| 最大 31.8，超过 10 的占 0.0092%，训练集最大 27.7），原因推断是少数几维训练标准差很小，影响没有评估。
- **学习材料**：笔记 [d3-h2-bc-policy.md](exercises/notes/d3-h2-bc-policy.md)（BC 的局限、网络与参数公式、夹爪原样、分项损失、训练一步的顺序、评估、checkpoint 与续训等价性、`weights_only` 陷阱、可复现；16 条易错点、11 个面试问答）；练习 [bc_basics.py](exercises/bc_basics.py)（C01–C10，含 10 道选择题）、检查器 [check_bc_basics.py](exercises/check_bc_basics.py)、参考答案 [bc_basics_answers.py](exercises/bc_basics_answers.py)。检查器验证：参考答案 10／10，原样题目 0／10（全部“尚未做”），25 个错误版本全部抓住；难度顺序仍只是估计。

## 2026-11-07　d3-h3 BC 过拟合小实验

完整报告：[bc-overfit.md](reports/bc-overfit.md)（含两张图和对照实验）。脚本 [run_bc_overfit.py](scripts/run_bc_overfit.py)，核对 [check_bc_overfit.py](scripts/check_bc_overfit.py)。

- **梗概（已验证）**：只用训练 episode 1273（任务 34，85 帧）和 1283（任务 38，135 帧），固定顺序、无增广、整批一个 batch、CPU，200 次更新：损失 2.149 → 0.0031，梯度范数 2.508 → 0.009，全程有限且逐步下降，重跑完全一致；原始单位下连续 6 维的平均绝对误差是各维真实标准差的 3%–5%，相关 ≥ 0.997，夹爪符号准确率 100%；反标准化最大差 6×10⁻⁸；裁剪只在夹爪一维上有改动（48.6% 的帧略超 ±1，最大 1.0459，最大改动 0.0459）。只加载训练分区，没有用验证集。
- **对照实验（重要）**：标签错位一帧同样降到 0.0036，标签随机打乱 200 步内也降到 0.065（比正确标签慢约 20 倍）。所以**“能过拟合”抓不到标签错位**，标签对齐要靠独立核对（d3-h2 手算样本）。
- **核对脚本 29／29 通过**；对它做了 8 个篡改测试（改损失、换样本、删图、扰动 checkpoint、改成用验证集、删报告关键句、缺对照记录、两份 loss.csv 不一致），全部被抓住。
- **没验证／没做**：成功率未测量（没有闭环），训练拟合不登记为任务成功；200 步时损失仍在下降，没有训练到收敛；学习率没调过；只在 CPU 上做，GPU 没验证；夹爪最终怎么变成开／合还没决定；数据在 ±0.9375 有饱和平台，裁剪范围是 ±1，环境如何处理大于 0.9375 的值没有查证。
- **学习材料**：笔记 [d3-h3-overfit-test.md](exercises/notes/d3-h3-overfit-test.md)（过拟合测试能抓什么、抓不到什么、夹爪与裁剪、训练拟合与闭环的区别；16 条易错点、11 个面试问答）；练习 [overfit_basics.py](exercises/overfit_basics.py)（O01–O09，含 8 道选择题）、检查器 [check_overfit_basics.py](exercises/check_overfit_basics.py)、参考答案 [overfit_basics_answers.py](exercises/overfit_basics_answers.py)。检查器验证：参考答案 9／9，原样题目 0／9，19 个错误版本全部抓住；难度顺序仍只是估计。

## 2026-11-07　d3-h4 BC 短训练基线

完整报告：[bc-baseline.md](reports/bc-baseline.md)（含损失表、原始单位表、曲线图）。脚本 [run_bc_baseline.py](scripts/run_bc_baseline.py)，核对 [check_bc_baseline.py](scripts/check_bc_baseline.py)，资源日志 [resource-log.csv](reports/resource-log.csv)，实际配置 [resolved-config.yaml](reports/bc-baseline/resolved-config.yaml)。

- **梗概（已验证）**：全部训练数据（63 个 episode、6758 帧）上训练 500 次更新（约 19 个 epoch），每 50 次在验证集（14 个 episode、1571 帧）上评估，**只按验证损失选 best**（第 450 步，0.8118），另存 last（第 500 步，0.8239）；初始化时 2.071，“永远预测训练均值”的参照 2.0235，best 低约 60%。训练 2.35 秒（4.70 毫秒／次、约 5.4 万样本／秒），峰值显存 25.6MB（分配器口径），远低于 20 分钟与 6GB 的上限，没有降 batch。重载 best 对验证集前 256 帧输出动作，有限且在 [-1,1] 内。测试分区没有加载。
- **需要如实记住的两点**：① 训练损失降到 0.27 而验证损失从第 150 步起基本走平（0.81–0.85），泛化差距明显；② best 的选择有噪声（第 300、400、450、500 步差别不到 0.012），不能说 450 步本质上最好。原始单位下平移维度相关约 0.82、旋转维度约 0.5，夹爪符号准确率 93%；a3 上 BC 的平均绝对误差÷标准差（0.664）比常数预测（0.611）更差，原因没有分析。
- **核对脚本 33／33 通过**（已验证）：训练与验证分开、best 的依据、两个 checkpoint 重载一致且重算的验证损失与记录相同、动作输出与表里真实动作对得上、资源记录、报告限定语；篡改测试 10 个全部被抓住（其中一个最初的篡改本身没生效，改正后抓住）。
- **没验证／没做**：没有闭环，成功率未测量；学习率没调、只用一个种子、验证集只有 14 个 episode 没给区间；泛化差距“主要是记忆”是推断；“后台预算的瓶颈更可能是仿真评估”是推断；人工耗时没有计时，资源日志里留空；GPU 的可复现性只看到同一命令连跑两次各步验证损失一致到小数点后 4 位。
- **学习材料**：笔记 [d3-h4-bc-baseline.md](exercises/notes/d3-h4-bc-baseline.md)（16 条易错点、11 个面试问答）；练习 [training_basics.py](exercises/training_basics.py)（T01–T09）、检查器 [check_training_basics.py](exercises/check_training_basics.py)、参考答案 [training_basics_answers.py](exercises/training_basics_answers.py)；检查器验证：参考答案 9／9，原样 0／9，18 个错误版本抓住 17 个（漏掉的是 NaN 比较本来就恒为假的等价写法）。

## 2026-11-08　概念笔记：编码器／解码器／隐状态，WM 与策略的配合方式（无独立报告，详述）

- **起因**：用户在讨论世界模型架构时问“编解码器的功能就是把观测变成隐状态吗”“把 WM 的未来输出作为策略观测，和在 WM 预测的未来里训练策略有什么不同”，并要求把编解码器的知识点放进学习材料。
- **新增**：笔记 [concept-encoder-decoder-latent.md](exercises/notes/concept-encoder-decoder-latent.md)（编码器与解码器的方向、重建损失与表征坍塌、重建的代价、后验与先验与 KL、(h, z) 隐状态、坍塌检查、冻结与端到端的取舍；我们的实测：agentview 视觉特征各维标准差最小 5.6e-3，无小于 1e-6 的维度）、[concept-wm-policy-coupling.md](exercises/notes/concept-wm-policy-coupling.md)（三种配合方式的对比表、想象里训练的流程、λ-回报、model exploitation、奖励从哪来）；练习 [latent_basics.py](exercises/latent_basics.py)（L01–L06：重建 MSE、死维度占比、类别 KL、想象轨迹、λ-回报、10 道选择题）、检查器 [check_latent_basics.py](exercises/check_latent_basics.py)、参考答案 [latent_basics_answers.py](exercises/latent_basics_answers.py)。
- **检查器验证（已验证）**：参考答案 6／6，原样题目 0／6，15 个错误版本全部抓住。
- **同日补充的两份概念笔记**（用户要求：以后问到的不会的知识点自动整理进学习资料）：[concept-policy-scorer-language.md](exercises/notes/concept-policy-scorer-language.md)（策略、评分头 V／Q、语言条件、WM 的定位）、[concept-sim-observations-and-design.md](exercises/notes/concept-sim-observations-and-design.md)（仿真的 32 个观测字段与特权信息、示教与仿真的四处不一致、硬件条件到设计选择、估计与实测的差距）。这两份只有笔记（自检清单与面试问答），没有配代码题。
- **再补一份**：[concept-wm-in-robotics-landscape.md](exercises/notes/concept-wm-in-robotics-landscape.md)（用户问“方式 2、方式 3 是不是大家都在用的”）：四类用法与代表工作（规划：DINO-WM、V-JEPA 2-AC；想象里训练：Dreamer 系列、DayDreamer、Dreamer 4；预测与动作联合：GR-1、UniPi、VPP；合成数据与策略评估：DreamGen、WorldEval），结论是没有统一标准、没有统计数据能说哪种占多数；依据是 2026-11-08 的搜索摘要，多为二手整理，**没有逐条对照原论文**，数字未核实。
- **说明**：笔记里 Dreamer 的内容是一般性说法，依据是搜索到的摘要（Dreamer 4 的 arXiv 摘要、PyTorch RL 的 DreamerV3 文档），没有逐条对照原论文；没有在本项目里验证。
- **用户的方向（记录，已更正）**：倾向 A（循环记忆加随机隐变量），不做 B（端到端的 Transformer，机器吃不下），沿用冻结的视觉特征。**关键澄清（用户原话）**：想做的是方式 2——动作预测器（策略）拿到 WM 的隐状态，加上实际的观测数据，联合预测未来的动作；WM 的作用是提供未来的前瞻（foresight）。**更正**：我之前一度把它记成方式 3（想象里训练策略），那是错的。方式 2 不需要奖励（可只用示教模仿训练），但有两个坑：前瞻泄漏（训练时若喂真实未来或用真实动作生成的预测，策略会学成逆动力学）和动作条件 WM 的循环依赖（预测未来要先有动作）；已写入 [concept-wm-policy-coupling.md](exercises/notes/concept-wm-policy-coupling.md) 的“方式 2 的细化”，并给 latent_basics 增加了 q11–q14 四道选择题（检查器验证：参考答案通过，原样仍显示尚未做）。待用户确认：前瞻的具体形式（隐状态本身、无动作 WM 的预测、动作条件迭代、一体模型）、WM 是否仍是动作条件的、“联合预测”是一个网络还是两阶段、前瞻视野、新的对照设计。

## 2026-11-08　前瞻泄漏的实测与两份概念笔记

完整报告：[foresight-leak-demo.md](reports/foresight-leak-demo.md)（教学性诊断，单种子，不是研究结论）。脚本 [run_foresight_leak_demo.py](scripts/run_foresight_leak_demo.py)，数据 [foresight-leak-demo.json](reports/foresight-leak-demo.json)、[foresight-leak-demo.csv](reports/foresight-leak-demo.csv)。

- **起因**：用户问“前瞻泄漏的后果居然不是泛化性？是数据泄露让策略提前拿到参考动作吗？还是 WM 带来的收益？”，并问 F1–F4、联合还是分开训练、固定还是自适应视野。
- **实测（已验证，同一命令重跑数字一致）**：同一个 BC 动作预测器喂不同来源的前瞻。基线验证损失 0.8391；**用真实动作生成的“WM 前瞻”在留出验证集上 0.6673（好 20%），换成部署时拿得到的诚实前瞻后 0.8410（持平）**；诚实的线性无动作 WM 前瞻没有增益（0.8426）；打乱的前瞻更差（0.8849）。真实未来的**表示形式**决定泄漏强度：绝对状态 s_{t+1}、s_{t+2} 只降 8%、14%，**差值** s_{t+1}−s_t、s_{t+2}−s_t 降 59%、66%（验证损失 0.8142 → 0.3319、0.2797）。
- **更正我之前的说法**：我曾说泄漏会让“训练损失变得很低”，不准确。泄漏的表现是留出验证集的损失也变好，问题只在部署（拿不到泄漏信息）时暴露——它是数据（目标）泄漏和训练—部署不一致，不是过拟合或泛化差距，也不是 WM 的真实收益。我还曾推测泄漏会很强，实测里绝对值形式其实很温和（−8%），差值形式才很强（−59%）。
- **关键认识**：诚实前瞻是当前输入的函数，没有带来新信息，所以线性 WM 没有增益；WM 的前瞻要带来真实收益，需要策略自己学不到的东西（额外数据、表征约束、更强的建模）。这条解释是**推断**。
- **文献部分（二手摘要，未对照原论文）**：联合与分开训练两种设计都有人用（World4RL 冻结 WM、Mask World Model 两阶段、Co-Evolving LAM 联合与两阶段对比、ReWAM 停止梯度等），没找到隔离这一因素的对照；按不确定性调整视野的办法多来自模型型强化学习（STEVE、MBPO、AdaMVE、DMVE）。
- **没验证／局限**：单种子、500 次更新、线性 WM、只看提前 1–2 步；训练样本上的前瞻是样本内预测；没有跑闭环；用户的“先冻结再训练”直觉是合理的稳妥起点，但没有证据说它一定更好。
- **学习材料**：[concept-foresight-leakage.md](exercises/notes/concept-foresight-leakage.md)、[concept-foresight-design-choices.md](exercises/notes/concept-foresight-design-choices.md)；latent_basics 的选择题增加到 18 道（q15–q18：泄漏与泛化差距的区别、怎么检测、诚实前瞻为什么可能没增益、联合还是分开训练）。

## 2026-11-08　物体位置探针与文献深读

完整报告：[object-probe.md](reports/object-probe.md)。脚本 [probe_object_position.py](scripts/probe_object_position.py)，数据 [metrics.json](reports/object-probe/metrics.json)。

- **起因**：用户问“物体位置不是隐含在隐状态里吗”，并提出 YOLO 加相机投影的显式方案（决定等探针结果再说）。
- **梗概（已验证）**：1500 个随机摆放的碗、保留平放的 1097 个；冻结 ResNet18 池化特征的线性探针平面中位误差 1.54 cm、82% 在 3 cm 内；池化前的空间特征 1.14 cm、92%；永远猜平均的 RMSE 约 7 cm。结论：位置信息在池化特征里，空间特征更好但差距不大。局限：只动目标碗、机械臂无遮挡、单种子、线性探针。
- **过程中的修正**：试运行时碗悬空或倾斜（初始状态里的高度是悬空的、只落 3 步）→ 放到桌面静止高度、落 8 步、按高度筛选；全量运行报“在已结束的回合里执行动作” → 每个样本清零回合步数与结束标志。
- **文献深读（读了原文页面，后半部分为工具摘要，未对照 PDF）**：[concept-paper-deep-read-object-replan.md](exercises/notes/concept-paper-deep-read-object-replan.md)。最值得借鉴的是不需要训练的偏差触发重新预测（AdaReP）；DINO-WM 的 patch 特征明显好于全局向量，且数据量少时 WM 很弱（Push-T 200 条轨迹成功率 0.08）——对我们 91 条示教是一个警示（推断）。更正了旧笔记里 FFDC-WAM 的真机数字（核实后是 65.83% → 75.00%）。
- **学习材料**：[concept-encoder-decoder-latent.md](exercises/notes/concept-encoder-decoder-latent.md) 新增“ResNet18 编码器算不算隐状态、连着编码器一起训练会怎样”一节（坍塌、过拟合、成本与三档建议）。

## 2026-11-08　空间特征 vs 池化特征（BC 验证损失）

完整报告：[spatial-bc.md](reports/spatial-bc.md)。脚本 [run_spatial_bc.py](scripts/run_spatial_bc.py)，数据 [metrics.json](reports/spatial-bc/metrics.json)。

- **起因**：探针显示空间特征读位置更准，用户说“下一步可以试试空间特征”。
- **梗概（已验证，3 个种子）**：同一 BC 设置下，空间特征经 1×1 卷积压到 32 通道再接 MLP，best 验证损失 0.7596±0.0115，池化基线 0.7993±0.0164（好约 5%，三个种子都更好，参数量几乎一样）；直接展平 8192 维反而更差（0.8877，过拟合）。一致性核对：空间特征取平均与池化缓存相对差 1.7e-4。
- **踩坑**：空间特征按每一维标准化时，174 维在训练集恒为 0，验证损失爆到 1540–52550；改为按通道标准化解决，原版本保留为反面对照。
- **没验证**：只看离线验证损失，没有闭环；超参没为空间变体调。
- **学习材料**：[concept-probe-collapse-own-encoder.md](exercises/notes/concept-probe-collapse-own-encoder.md)（探针怎么做、坍塌、显存估算、自己写编码器）、[concept-embedding-finetune-modular-training.md](exercises/notes/concept-embedding-finetune-modular-training.md)（embedding 的形态、微调 ResNet18、模块能不能分开训练）。

## 2026-11-08　微调 ResNet18 的 layer4 vs 冻结

完整报告：[finetune-layer4.md](reports/finetune-layer4.md)。脚本 [run_finetune_layer4.py](scripts/run_finetune_layer4.py)，数据 [metrics.json](reports/finetune-layer4/metrics.json)。

- **起因**：用户问“如果做 ResNet18 的微调呢”，选择先做这个对比。
- **梗概（已验证，3 个种子）**：缓存 layer3 输出、只训练 layer4 + 空间头（峰值显存 834 MB）。冻结 best 0.7557±0.0087；微调（主干十分之一学习率）0.8113；同学习率 0.7582；加特征图平移 0.7674。微调变体 150–300 步后过拟合（平台 0.88–0.93），冻结稳定在 0.78；平移增强减轻过拟合但没超过冻结。位置探针：小学习率微调后几乎不变（1.20 → 1.11 cm），同学习率变差（1.39 cm，单种子）。结论：当前数据量下保持冻结 + 空间头。
- **顺带发现**：① 微调变体重跑结果有波动（GPU 反向传播不确定），冻结版完全一致；② 探针按每一维标准化也会被 float16 的微小差值放大，改为按通道后空间特征探针为中位 1.20 cm、94% 在 3 cm 内、R² 0.97／0.98，已在 object-probe 报告补注；`probe_object_position.probe` 增加了 `per_dim_scale` 参数（默认行为不变）。
- **没验证**：没有闭环；没试全部微调和图像层面增强；ft_lowlr 比 ft_samelr 的 best 更差，原因未解释。
- **学习材料**：练习 [encoder_probe_basics.py](exercises/encoder_probe_basics.py)（P01–P08：岭回归探针、平面误差、按通道统计、数近似常数的维度、1×1 卷积、显存估算、分层学习率分组、12 道选择题，覆盖探针、空间特征、微调、坍塌、模块化训练这几轮）、检查器 [check_encoder_probe_basics.py](exercises/check_encoder_probe_basics.py)、参考答案 [encoder_probe_basics_answers.py](exercises/encoder_probe_basics_answers.py)；检查器验证：参考答案 8／8，原样 0／8（全部“尚未做”），21 个错误版本全部抓住（第一版里有一个“错误版本”其实与正确答案数学等价，换成了真正的错误）。

## 2026-11-09　示教里动作的影响与可预测性（为 WM 候选回路提供数字，无独立报告）

- **起因**：用户提出 WM 与策略互相交换信息的设计（WM 以策略给出的可行动作为条件预测，策略再读 WM 的预测；另一条路是 WM 只吃历史给预测），并问意图动作对未来影响有多大。（我第一次把它误解成“多候选打分、给策略加示教偏好”，用户纠正后已改正笔记和设计草案。）
- **实测（已验证，训练 + 验证 77 个 episode）**：末端每步移动中位数 0.92 cm、8 步 7.1 cm、16 步 12.6 cm，整条路径中位数 85 cm（episode 长度中位数 109 步）；夹爪每个 episode 中位数切换 2 次。用上一步动作线性预测当前动作，验证 R² 0.91–0.98；只用当前状态 0.18–0.68。
- **含义（推断）**：示教动作极其平滑，只用示教训练的动作条件 WM 可能忽略动作输入，“以策略动作为条件的预测”会悄悄退化成示教习惯的预测；需要反事实测试和带动作扰动的仿真数据（MimicGen 不能解决这一点）。
- **产物**：脚本 [analyze_action_effect.py](scripts/analyze_action_effect.py)，结果 [action-effect.json](reports/action-effect.json)；笔记 [concept-candidate-rollout-rl-choice-waypoints.md](exercises/notes/concept-candidate-rollout-rl-choice-waypoints.md)；设计草案 [wm-design-draft.md](reports/wm-design-draft.md) 加了 1.1 节。

## 2026-11-11　D1：示教与仿真的对齐审计

完整报告：[replay-alignment.md](reports/replay-alignment.md)。脚本 [audit_replay_alignment.py](scripts/audit_replay_alignment.py)、[audit_init_match_determinism.py](scripts/audit_init_match_determinism.py)，数据 [replay-alignment.json](reports/replay-alignment.json)、[init-match-determinism.json](reports/init-match-determinism.json)。

- **起因**：WM 设计的待决定项 D1（时间对齐）；扰动数据排在 WM 训练之前，需要先知道一帧对应几步、能否回到示教状态、仿真是否确定。
- **梗概（已验证，每任务 10 条）**：一帧 = 一个控制步（H1 末端误差中位数 1.6 cm、H2 16.7 cm、H2 零成功）。画面特征分不出示教从哪个官方初始状态出发（最近 ÷ 第二近约 0.98）；按机械臂起始位置匹配，最近也差约 0.5 cm——示教起点与官方初始状态相近但不同（推断）；按此重放 80% 成功。只调用 `set_init_state` 时重放不完全确定（最大差 0.1–3.2 cm），先 `env.reset()` 再设状态则三次重放差 0.0。仿真每秒 12.4 步（含 256 渲染）。
- **对扰动数据的影响**：每条分支 reset → 设初始状态 → 重放前缀 → 执行扰动块；估算每任务 500 条约 45 分钟。
- **没验证**：不确定性来自哪个内部部件；物体初始位置没比；每任务只重放 10 条。
- **学习材料**：笔记 [d1-replay-alignment.md](exercises/notes/d1-replay-alignment.md)；练习 [alignment_basics.py](exercises/alignment_basics.py)（R01–R07）、检查器 [check_alignment_basics.py](exercises/check_alignment_basics.py)、参考答案 [alignment_basics_answers.py](exercises/alignment_basics_answers.py)；检查器验证：参考答案 7／7，原样 0／7（全部尚未做），16 个错误版本全部抓住（第一版漏了 2 个，补了“仿真轨迹更长”和“最大差在不相邻两次之间”两个测试）。

## 2026-11-11　E1：BC 基线的闭环评估

完整报告：[closed-loop-bc.md](reports/closed-loop-bc.md)。代码 [closed_loop.py](src/closed_loop.py)（通用回合模块，策略只需 `reset()`、`act(obs)`）、[eval_bc_closed_loop.py](scripts/eval_bc_closed_loop.py)、[analyze_closed_loop.py](scripts/analyze_closed_loop.py)、[diagnose_closed_loop_failures.py](scripts/diagnose_closed_loop_failures.py)；数据 [closed-loop-bc/](reports/closed-loop-bc/)（固定摆放，主结果）、[closed-loop-bc-randlayout/](reports/closed-loop-bc-randlayout/)（第一次，摆放不固定）。

- **起因**：用户说“先搭闭环评估”；E1 协议（每任务 50 个官方初始状态 × 3 个种子）已于当天同意。
- **梗概（已验证）**：固定摆放下 pooled 23.7%（19.2–28.8%）、conv1x1 33.7%（28.6–39.2%），示教开环重放是 80%。配对比较 conv1x1 多赢 30 个（p = 0.005），全部来自任务 38；种子层面 +15／−12／+27 个百分点，方法层面证据不足。离线验证损失与成功率 Spearman −0.75（p = 0.08，n = 6）。失败的 2/3 是没抓起来，放偏其次，抓错碗 3/600。
- **评估中查出的两个问题**：① LIBERO 的柜子、炉子每次 reset 用全局随机数重新摆放（1–2 cm），不在官方初始状态里，官方评估也如此 → 加摆放种子，逐帧可复现；换摆放 22–27% 的回合翻转。② WSL 的 GPU 渲染（d3d12 转译）约 1.6% 的帧差几个像素，物理不受影响，闭环下放大成 2% 的回合翻转；CPU 渲染逐位确定、慢约 1.6 倍。D1 的“reset 后逐位确定”已补充为“机械臂轨迹逐位确定”。
- **没验证**：方法层面的优劣（种子太少）；“没抓起来”是没够到还是没抓住（末端离碗的距离没记录）；渲染噪声的具体机制。
- **学习材料**：笔记 [e1-closed-loop-eval.md](exercises/notes/e1-closed-loop-eval.md)；练习 [closed_loop_basics.py](exercises/closed_loop_basics.py)（V01–V07）、检查器 [check_closed_loop_basics.py](exercises/check_closed_loop_basics.py)、参考答案 [closed_loop_basics_answers.py](exercises/closed_loop_basics_answers.py)；检查器验证：参考答案 7／7，原样 0／7（全部尚未做），18 个错误版本全部抓住。D1 的练习编号改为 R01–R07（避免与数据审计的 A01–A08 冲突），重新验证 16 个错误版本全部抓住。

## 2026-11-13　D4：扰动分支数据

完整报告：[d4-branches.md](reports/d4-branches.md)。代码 [branching.py](src/branching.py)、[collect_branches.py](scripts/collect_branches.py)、[analyze_branches.py](scripts/analyze_branches.py)；清单与统计 [d4-branches/](reports/d4-branches/)；数据 `wm-robot-lab/outputs/d4-branches/`（6.2 GB，不进 git）。

- **起因**：WM 只用示教训练可能不看动作（R² 0.91–0.98）；用户 2026-11-12 决定直接收分支数据（不做小批对比），2026-11-13 同意我对其余各项的建议，并要求“在 logbook 里记录所有决策以便审查和解释”。
- **梗概（已验证）**：91 条示教、1372 条分支（训练 960、验证 204、测试 208）；重放到分支点逐位一致 1372/1372，开环分支重跑 15/15；每个分支点至少一条扰动分支后果与对照不同的比例：抓取前 68%、松开前 39%、BC 点 37%；抓取前平移分支块末末端偏 1.85 cm（中位数）；没有撞桌。4 进程约 85 分钟。
- **冒烟测试中发现并修正**：① 官方初始状态里碗悬空，开头 3 步下落约 7 cm（0.970 → 0.898），第一次冒烟时所有抓取前分支点因“碗动了 7.2 cm”被丢掉 → 基准改为落稳之后；② 松开前的分支以第一帧为基准，抬起高度被算成 0 → 改为相对桌面；③ `/tmp` 在 WSL 闲置停机后被清空 → 冒烟输出改放 `outputs/`。标定时记录的“碗初始高度 0.97”是落稳前的值，作废。
- **没验证**：WM 是否因此学会动作后果（要等 WM）；只抽查了 15 条开环分支的重跑。

**决策记录（供审查）**

| 编号 | 决策 | 取值 | 理由 | 谁定 | 验证 |
|---|---|---|---|---|---|
| U1 | 是否先做小批对比实验 | 不做，直接收 | — | 用户（11-12） | — |
| U2 | 渲染 | GPU（d3d12） | 快约 1.6 倍；分支点用重放到达，物理不受渲染噪声影响 | 用户（11-12） | 开环重跑 15/15 逐位一致 |
| U3 | 分支点位置 | 大部分在抓取、松开前，少部分其他 | 关键时刻前后果差别最大；E1 失败集中在抓取 | 用户同意我的建议 | 抓取前 68% 的点后果有分叉，高于其他点 |
| U4 | 到达分支点 | 3/4 重放示教、1/4 BC；前缀不合理就丢 | 重放覆盖示教状态，BC 覆盖策略实际会去的状态 | 用户同意 | 丢弃 21/364 |
| U5 | 分支长度 | 16 步扰动块 + BC 接 32 步 | 延迟后果；k ≤ 48 都能用 | 用户同意 | — |
| U6 | 扰动菜单 | 对照、平移、夹爪、其他一种 | 见 concept-branch-design-issues 问题 3 | 用户同意 | 见报告第 3 节 |
| U7 | 数量 | 每条示教 4 个点 × 每点 4 条 | 配对监督每点至少 2 条；训练约 500/任务 | 用户同意 | 训练 468／492 |
| U8 | WM 训练画面 | 全部用我们的渲染（示教也重放） | 避免画面来源与“是否扰动”相关 | 用户同意 | 示教重放已记录 |
| U9 | 意图头标签 | 只用示教动作的步 | 扰动、BC 的动作不是“专家会怎么做” | 用户同意 | 到 WM 训练时执行 |
| M1 | 数据范围 | 任务 34、38 的训练、验证、测试示教全部（91 条），分支继承来源示教的划分 | 测试分支做反事实测试，必须来自 WM 没见过的示教 | 我 | 划分计数见报告 |
| M2 | 初始状态匹配 | 示教第 0 帧末端位置的最近官方初始状态 | D1 的方法（最近 0.5 cm，重放 80% 成功） | 我（沿用 D1） | D1 已测 |
| M3 | 摆放种子 | `layout_seed(任务, 初始状态)`，base 0；同一条示教的所有分支相同 | 与 E1 一致；同一分支点的分支场景相同 | 我 | 逐位一致 1372/1372 |
| M4 | 落稳步 | 示教重放不加；BC 那段先“不动”10 步，并计入前缀 | 示教从第 0 帧开始就在动（D1 同样不加）；BC 与 E1 一致 | 我 | — |
| M5 | 落稳基准 | 示教重放取第 5 步，BC 取第 10 步 | 实测碗在前 3 步下落 7 cm | 我（冒烟后修正） | 冒烟复测：抓取前点全部通过 |
| M6 | 关键时刻 | 抓取 = 第一次张→闭；松开 = 抓取后最后一次闭→张；没有松开则第 3 个点改全程均匀 | 示教有的反复抓（最多 6 次切换） | 我 | 练习 K01 |
| M7 | 分支点时间 | 关键时刻前 U{0..24} 步，夹在 [5, L−16] | 24 步约覆盖最后 10–20 cm 的接近；保证对照块全是示教动作 | 我 | — |
| M8 | 前缀检查阈值 | 抓取前：碗移动 < 1 cm；松开前：碗高于桌面 > 2 cm 且距末端 < 8 cm；不得已成功；重抽 ≤ 3 次 | 实测夹着时碗距末端 4.8–7.0 cm | 我 | 丢弃原因见报告 |
| M9 | BC 模型 | conv1x1（E1 较好的变体），种子 7／8／9 按示教序号轮换；重放点的接续种子按（示教序号 + 点序号）轮换 | 增加多样性 | 我 | — |
| M10 | BC 分支点 | 落稳后跑 U{10..100} 步，取最后状态；途中成功则取成功前一步；不足 20 步则丢 | 均匀覆盖 BC 的接近、抓取阶段 | 我 | 91/91 有效 |
| M11 | BC 分支点的基础块 | BC 自己的 16 步（对照分支执行的动作） | 对照已经是 BC，扰动以它为基础 | 我 | — |
| M12 | 平移偏置 | 偏移 U[1,3] cm；方向随机、z 分量在 ±0.3 内再归一化；偏置 = 偏移 / 增益，增益实测 x 17.8、y 19.7、z 19.4 cm/单位/16 步；截到 [−1,1] | 能改变抓取结果的量级；以水平为主避免撞桌 | 我 | 块末末端偏 1.85 cm（中位数） |
| M13 | 夹爪翻转 | 随机起点、长 U{3..8} 步的窗口取反 | 一个参数覆盖提前闭合、不闭合、中途松开 | 我 | 后果不同 29%（抓取前） |
| M14 | 相关噪声 | 4 个节点、位置 σ 0.10、姿态 σ 0.05，线性插值，夹爪不变 | 平滑偏离，幅度约 1–2 cm | 我 | 块末偏 1.45 cm |
| M15 | 随机块 | 位置、姿态 U[−0.5, 0.5]，夹爪沿用基础块 | 覆盖面；避免每步乱开合 | 我 | 抓取前 72% 后果不同 |
| M16 | 第 4 条分支的选择概率 | 重放点：相关噪声 0.4、BC 0.4、随机 0.2；BC 点：相关噪声 2/3、随机 1/3 | 随机离示教太远，少放；BC 点的对照已是 BC | 我 | — |
| M17 | 成功后继续记录 | 每步后清 `env.env.done`，保证每条 48 步 | LIBERO 成功即标结束 | 我 | — |
| M18 | 记录内容 | 256×256 画面（旋转 180°）、8 维状态、动作、5 个物体位置（只诊断）、成功；示教重放和 BC 前缀每条示教存一次，分支只存分支点之后 | 保留最大灵活性（磁盘 937 GB 空余） | 我 | 6.2 GB |
| M19 | 确定性检查 | 每条分支核对分支点状态逐位相同；另抽 15 条开环分支重跑 | 保证“同一分支点”是真的同一状态 | 我 | 1372/1372、15/15 |
| M20 | 后果标签 | 抬起 ≥ 3 cm、抬着（> 2 cm）时到过盘子上方 6 cm 内、成功；相对桌面高度 | 与 E1 失败阶段同一套阈值 | 我 | 练习 K06 |
| M21 | 撞桌处理 | 只记录末端最低高度，不丢弃 | 示教最低 0.912 m；先看分布 | 我 | 最低 0.909 m |
| M22 | 随机种子 | 每条示教 `default_rng([2026, 任务, 示教])` | 可复现 | 我 | — |
| M23 | 并行 | 4 个进程 | 每进程约 3.1 GB 内存，16 GB 上限 | 我 | 85 分钟完成 |
| M24 | 练习 | K01–K07（D 与设计项 D1–D5 易混，选 K）；去掉一个等价的错误版本（“松开不限定在抓取之后”——第一次闭合前不可能出现闭→张） | — | 我 | 参考答案 7/7、原样 0/7、17 个错误版本全部抓住 |

- **学习材料**：笔记 [d4-branches.md](exercises/notes/d4-branches.md)；练习 [branching_basics.py](exercises/branching_basics.py)（K01–K07）、检查器 [check_branching_basics.py](exercises/check_branching_basics.py)、参考答案 [branching_basics_answers.py](exercises/branching_basics_answers.py)。

## 2026-11-19　WM 设计总览：现状、设计理念、W1–W9 讲解

文档：[wm-design-overview.md](reports/wm-design-overview.md)。

- **起因**：用户几天没看，要求重新叙述现状、重写设计理念、逐项讲 W1–W9，看完再做决定。
- **新的实测（为 W2 提供依据）**：冻结 ResNet18 空间特征（数据集画面），每格 512 维做固定 PCA，验证集保留方差：32 维 84.5%、64 维 91.0%、128 维 95.5%、256 维 98.4%；相邻一步特征变化约为整帧范数的 14.6%，16 步后约 45.5%（“未来 = 现在”基线在 16 步的相对误差约 45%）。
- **新提出的考虑（推断）**：仿真里动作给定时后果确定（D1、D4 逐位一致），所以给定动作的动力学本身不多峰；不确定主要来自部分可观测和意图。据此建议 W6 用测试分支比较均方误差与扩散，决定扩散头放在哪个头上（不推翻“用小扩散头”的决定）。

**决策记录**

| 编号 | 决策 | 取值 | 理由 | 谁定 | 验证 |
|---|---|---|---|---|---|
| M1 | 总览写成新文件，不改写草案 | `wm-design-overview.md`；草案开头加指向 | 草案保留讨论历史，总览给用户通读 | 我 | — |
| M2 | 为 W2 先测 PCA 保留方差 | 用数据集画面的空间特征、训练集拟合、验证集评估 | 我们的渲染画面特征尚未缓存；数据集画面足以估计量级 | 我 | 结果见上 |
| M3 | W1–W9 每项给出默认建议 | 见总览第 5 节决定单 | 用户要求逐项讲、再决定 | 我（建议），用户定 | 待用户回复 |

## 2026-11-19　WM 第一版：用户的决定（W1–W9）与实现进度

- **用户的决定（2026-11-19 原话）**：“可以，按照你这个去做吧，按照你的建议去做，然后记得记那个 logbook。”——即总览第 5 节决定单全部按建议，包括“交错序列 + 两个头”的读法。
- **环境**：Windows 的 Git 升到 2.56 后凭据管理器从 `mingw64` 移到 `ucrt64`，WSL 的 `credential.helper` 改为新路径（用户同意的建议）；`git ls-remote` 验证可访问私有仓库。

**用户的决策（本条以后的实现都以此为准）**

| 编号 | 决策 | 取值 | 谁定 |
|---|---|---|---|
| U1 | 序列读法 | 状态、动作交错；在动作位置预测下一个状态（动力学），在状态位置预测下一个动作（意图）；路 A 用 WM 自己的意图，路 B 用策略草稿 | 用户确认（11-19） |
| U2 | W1 token | 每步 16 个画面 token（4×4 格）+ 1 个状态 + 1 个动作；任务向量前缀 | 用户同意建议 |
| U3 | W2 压缩 | 固定 PCA，每格 512 → 128；预测特征本身，变化量作对照 | 用户同意建议 |
| U4 | W3 视野 | H = 8、k = 16、m = 8；按误差曲线再定 k | 用户同意建议 |
| U5 | W4 规模 | 4 层、宽 256、4 头；dropout + 早停 | 用户同意建议 |
| U6 | W5 意图头 | 先测示教动作多峰程度；单峰用均方误差，多峰与动力学共用小扩散头 | 用户同意建议 |
| U7 | W6 动力学头 | 状态用均方误差；画面特征均方误差与扩散两版都做，用测试分支比较 | 用户同意建议 |
| U8 | W7 λ | 目标标准化后 λ = 1，按验证曲线调 | 用户同意建议 |
| U9 | W8 训练方式 | 先教师强制；滚动误差增长明显快于“未来 = 现在”再加多步损失 | 用户同意建议 |
| U10 | W9 视野自适应 | 扩散多次采样的离散程度当可信度，先校准；动力学若用均方误差则改 3 个模型的集成 | 用户同意建议 |

实现中的决策（我做的，逐项写在下面的“WM 第一版”条目里，完成后补全）。

## 2026-11-19　WM 第一版：实现、核对与第一个模型的结果（训练队列进行中）

代码：[world_model.py](src/world_model.py)（模型）、[wm_data.py](src/wm_data.py)（序列、窗口、标准化、意图掩码）、[encode_wm_features.py](scripts/encode_wm_features.py)（特征 + PCA）、[train_wm.py](scripts/train_wm.py)、[eval_wm.py](scripts/eval_wm.py)、[check_wm.py](scripts/check_wm.py)（训练前核对）、[measure_action_modes.py](scripts/measure_action_modes.py)（W5）、[run_wm_queue.sh](scripts/run_wm_queue.sh)；配置 [wm-v1.yaml](configs/wm-v1.yaml)；结果 [reports/wm-v1/](reports/wm-v1/)。完整报告等队列跑完再写。

- **数据**【实测】：D4 的全部画面（示教重放 91、BC 前缀 91、分支 1372 条，共 83,047 帧）用与 BC 闭环相同的冻结 ResNet18 空间特征编码（1.8 分钟）；固定 PCA 每格 512 → 128，保留方差训练 96.1%、验证 95.8%、测试 95.9%（与 11-19 在数据集画面上测的 95.5% 一致）。训练窗口 40,665 个（约 80% 来自分支）。
- **W5 多峰测量**【实测】：按事先定的规则判为**单峰 → 意图头用均方误差**。混合模型里“分开的两峰”占验证样本 49%（输入含上一步动作）～69%（只有当前观测），但用权重最大的峰去预测，误差反而比普通回归大（+253%、+19%），说明这些“峰”是混合模型把一团数据切开，不是几种做法；加上上一步动作后 5 峰与单峰的似然没有稳定差别。详见 [action_modes.json](reports/wm-v1/action_modes.json)。
- **训练前核对**【实测】：[check_wm.py](scripts/check_wm.py) 25 项全部通过（掩码不偷看未来与本步动作、分支窗口与意图标签、标准化、滚动第 1 步 = 教师强制）。
- **第一次训练暴露的问题**：意图头的验证损失从第 2000 步起回升（示教只有 63 条，先过拟合），画面一步误差还在降；按总损失早停会停在第 2000 步，那时画面误差 0.050，还不如“复制当前帧”（0.041）（11-20 更正：当时只看了前几千步。在 3 个种子完整的验证曲线上按同样的规则模拟（[early_stop_rule.json](reports/wm-v1/early_stop_rule.json)），按总损失会留下第 2,500–4,000 步的权重，画面误差 0.040–0.045，和复制当前帧（0.041）差不多；按动力学留下第 28,000–29,500 步，0.030。结论不变，数字以这里为准）。→ 改为**按动力学损失早停**，另存“意图最好”的权重（M12，待用户审查）。
- **主模型（mse，种子 0）**【实测，单个种子，结论待 3 个种子与对照】：30,000 步仍在缓慢变好（第 29,500 步最好）；验证画面一步误差 0.0305（复制当前帧 0.0412）。测试集上：
  - 给定真实动作往后滚 16 步，画面误差每一步都低于“未来 = 现在”（第 1 步 0.68 倍，第 16 步 0.27 倍）；路 A（意图头自己出动作）第 16 步 0.34 倍。
  - 反事实测试（208 条测试分支）：配对辨认 36.5%（随机 25%）；抓取前“抬起 vs 没抬起”的成对排序 62%（随机 50%；探针读真实未来画面 93%，是上限）；预测出的分支差别只有真实差别的 0.28–0.56 倍（中位数），夹爪翻转分支的方向几乎没学到（余弦 0.07）。
  - 意图头：训练到最后验证损失 0.24（最好时 0.097，第 1500 步）——过拟合明显。
- **还没做**：其余 11 个模型（mse 种子 1、2；只用示教 ×3；扩散 ×3；预测变化量 ×3）正在队列里一个一个训，每个训完自动评估；之后写报告、笔记，并把 W6、W8、W9 的结论交给用户。

**实现中的决策（我做的；W1–W9 本身是用户 11-19 定的，见上一条）**

| 编号 | 决策 | 取值 | 理由 | 谁定 | 验证 |
|---|---|---|---|---|---|
| M1 | 训练画面 | D4 里我们渲染的全部帧，与 BC 闭环同一编码器和预处理；float16 缓存 | U8；闭环时 WM 吃的就是这种画面 | 我 | 83,047 帧，1.3 GB |
| M2 | PCA 怎么拟合 | 训练分区全部帧的格向量（92.7 万个），16 格共用一个投影 | 样本多；每格坐标系一致 | 我 | 验证保留 95.8% |
| M3 | W5 测法与判定规则（看结果前定） | 同样大小的 MLP：回归 / 单高斯 / 5 高斯混合；输入“当前观测”与“+ 上一步动作”；判多峰要同时满足“分开的两峰 ≥ 10%”和“最大峰误差比回归低 ≥ 10%” | 只看似然会把重尾、方差变化误当多峰 | 我 | 判为单峰；见上 |
| M4 | 注意力掩码 | 块因果：同一步的画面、状态互相可见，看不到本步动作；动作看得到本步观测和自己 | U1 的读法；意图头不能看到自己的标签 | 我 | check_wm 1a–2c |
| M5 | 动力学头怎么出画面 | 按格解码：第 j 格 = MLP([动作位置隐向量, 本步第 j 格隐向量])；状态 = MLP([动作位置, 状态位置]) | 不把 16×128 挤进一个向量；教师强制下可并行 | 我 | 未与其他做法比较 |
| M6 | 任务向量 | 每个任务一个可学习向量，放序列开头 | U2；只有 2 个任务 | 我 | — |
| M7 | 标准化 | 画面：PCA 坐标整体除以一个标量（2.577），保持各方向相对大小；状态每维；动作前 6 维每维、夹爪原样 ±1；变化量目标再除以 0.200 | W7 要求标准化，又不想改变特征空间的距离 | 我 | check_wm 4a–4c |
| M8 | 损失 | 画面 MSE + 状态 MSE + λ·意图 MSE，λ = 1 | U8 | 用户（λ）/ 我（组合） | — |
| M9 | 窗口与采样 | T = H + k = 24；分支窗口起点 ≥ t − H；所有窗口均匀抽 | 不重复取前缀；简单 | 我 | check_wm 3a–3b |
| M10 | 训练超参 | AdamW 3e-4、权重衰减 0.05、预热 500、余弦降到 10%、每批 32 个窗口、最多 30,000 步、半精度、梯度裁剪 1、dropout 0.1、每 500 步在固定的 2,048 个验证窗口上评估 | 常用默认值，没有调 | 我 | 种子 0 到 30,000 步仍在变好 |
| M11 | 早停规则 | **按验证集动力学损失（画面 + 状态）**早停、选权重；另存意图最好的权重 | 第一次训练：意图头第 2000 步后过拟合，按总损失早停会让动力学停在比复制当前帧还差的地方（11-20 更正：是“和复制当前帧差不多”，见 M26） | 我（W7“按验证曲线调”范围内）——**请用户审查** | 种子 0：动力学最好在 29,500 步，意图最好在 1,500 步 |
| M12 | λ 与意图过拟合 | 暂不改 λ；先量化“按动力学选的权重”上意图头差多少（评估 intentbest 权重对比） | 改 λ 是用户的 W7 决定，先拿数据 | 我（建议），待用户定 | 进行中 |
| M13 | 要训哪些模型 | mse ×3、只用示教 ×3、扩散 ×3、预测变化量 ×3 | W6、W2 的对照；“只用示教”是回答研究问题 2（分支数据有没有用）所需，**是我加的** | 我 | 队列进行中 |
| M14 | 扩散头 | 16 格一起去噪的 2 层小 Transformer，以按格的条件向量为条件；预测噪声；余弦噪声表；推理 DDIM 10 步（η = 0，随机性只来自起始噪声） | 逐格独立采样会让各格互相不一致（例如一格“抬起来”、另一格“没抬”） | 我 | 待评估 |
| M15 | 评估协议 | 只用测试分区；上下文 8 帧；示教上滚 16 步，分支上滚 48 步（超过 24 步窗口时保留最近 24 步）；指标：复制当前帧基线、配对辨认、碗位置探针 + 抬起成对排序、块末敏感度、可信度秩相关 | 回答“WM 有没有学会动作 → 后果” | 我 | 种子 0 已评估 |
| M16 | 碗位置探针 | 岭回归（训练分区拟合、验证选 λ = 10），物体真值只用于诊断 | 读出预测画面里碗的高度 | 我 | 测试误差 x 1.9、y 1.2、z 1.3 cm |
| M17 | 队列 | 一次只训一个，每个训完马上评估 | 实测两个并行合计 17.4 步/秒，不如单独一个 20.8 步/秒；评估与训练同时跑时显存溢出、慢十倍 | 我 | — |

- **暂停（用户 17:00 要求“这个跑完以后先暂停”）**：当时 mse 种子 0、1 已训完（种子 1 已评估），种子 2 正在训（16,400/30,000 步）。做法：停掉队列脚本本身，让种子 2 训完；之后不再开始新的训练或评估。种子 2 的评估、3 个意图最好权重的评估、集成评估，以及只用示教 ×3、扩散 ×3、预测变化量 ×3 都还没做；恢复时重新运行 `run_wm_queue.sh` 即可（已有的权重、评估结果会跳过）。监视网页上队列显示“已暂停”。

- **恢复（23:20，用户让我先查看暂停后的情况再决定要不要接着训）**：查看结果：种子 2 在 17:12 正常训完（最好的验证动力学误差 0.0322，在第 28,000 步），暂停期间没有别的任务在跑，GPU 空闲（44 °C）。决定恢复队列，理由：
  - 之前担心“30k 步时还在降、可能要训更久”。细看曲线（实测）：学习率按余弦退火，第 30,000 步降到峰值的十分之一（3×10⁻⁵；曲线文件里学习率只留 4 位小数，显示成 0.0000，我起初误读成“降到 0”，11-20 对照代码更正），验证图像误差从第 25,000 步到第 30,000 步只从 0.0307 降到 0.0305（种子 0），另两个种子也一样。最好的步数靠后，是学习率退火造成的，模型基本已经收敛。所以不需要改训练步数，剩下的模型继续用 30k 步。
  - 三个种子很一致（实测）：最好的验证动力学误差 0.0325 / 0.0323 / 0.0322；反事实匹配准确率 0.365 / 0.361（种子 0、1）。所以每种设置 3 个种子够用。唯一差得多的是碗被抬起的成对准确率（0.623 / 0.754），它只有 57 对，所以这个数本身噪声大，报告里要按 3 个种子的平均和范围来写。
  - 待用户决定的 M11（早停规则）、M12（意图头过拟合）不影响剩下几组的比较：这几组比的是动力学（MSE 与扩散、绝对值与变化量、带分支与只用示教），都在相同的步数和损失权重下比；意图头另存了最好权重。
  - 剩下的大约要 7–8 个小时（推测：每个 MSE 类模型训练约 27 分钟加评估约 9 分钟，扩散模型的评估要采样，会更慢），正好跑一夜。
    实际比这快：评估每个只要 2–3 分钟；只用示教的模型数据少，在第 3,500–4,000 步就最好，第 7,500–8,000 步早停，每个只训约 6 分钟。

- **恢复后到 11-20 00:03 完成的（实测，正式结论等报告）**：种子 2、3 个意图最好权重、3 个种子的集成都评估完；只用示教 ×3 训完，种子 0、1 评估完。
  - 只用示教的验证损失 0.069 与主模型的 0.032 **不能直接比**：两者的验证集不同（前者只有示教）。在同一批测试数据上比，一步画面误差：示教重放上 0.053 vs 0.042，分支上 0.045 vs 0.027（复制当前帧 0.061、0.036）——加了分支数据的模型在示教上也更好，只用示教的模型在分支上不如复制当前帧。分支上滚 48 步的误差 0.53 vs 0.35。注意：只用示教的训练数据本身更少，所以这里比的是“多加分支数据有没有用”，不是“同样多的分支比示教更有用”。
  - 意图最好的权重（第 1,500–2,500 步）动力学还没学好：第一步就不如复制当前帧，反事实配对 0.27–0.29（随机 0.25）。多存一份权重不能解决意图头过拟合，M12 仍需用户决定。
  - 3 个种子的集成：第 48 步误差 0.35 → 0.24，第一步几乎不变；部分可能只是平均后的预测更接近均值（推断），要和扩散的结果一起看。

- **第二次暂停（11-20 00:03，用户要求“现在先暂停”，并要在监视网页上加暂停按钮）**：停掉队列脚本和正在跑的只用示教种子 2 的评估（刚开始约 1 分钟，没写结果，恢复后重跑）；没有训练被打断，没有丢失任何权重。之后加了网页上的暂停 / 继续按钮（见下一条）。恢复时在网页上按“继续”。

## 2026-11-19　训练监视网页（无独立报告，详述）

- **起因**：用户要一个网页盯训练——损失、成功率等指标的走势图，当前进度、速度、预计剩余时间；风格简单、像论文（不要暗色、不要“科技风”）；以后复训也能接着用。
- **做法**：
  - 通用记录接口 [run_monitor.py](src/run_monitor.py)：`RunLogger(run_id, total, unit, group, meta)` 写 `wm-robot-lab/outputs/monitor/<run_id>/{meta.json, metrics.jsonl}`；指标按“分区/名字”命名（train/img、val/img 画在同一张图），`register_queue` 登记队列。
  - 服务 [monitor_server.py](scripts/monitor_server.py)：只用 Python 标准库，只监听本机 8765 端口；读上述文件，另报显卡利用率、显存、温度；进程不在了却没写结束状态的显示为“中断”。
  - 页面 [monitor_page.html](scripts/monitor_page.html)：白底、衬线字体、三线表、图按“Fig. n.”编号，色盲友好配色；图是页面自己画的 SVG（不依赖外部库）；每 5 秒刷新；队列进度、每个运行的进度条、速度、已用、预计剩余（另给“若早停最早”）、早停计数，选中运行的全部指标图（复制当前帧作参照虚线），组内对比图。
  - 已接入：[train_wm.py](scripts/train_wm.py)（WM 训练）、[eval_bc_closed_loop.py](scripts/eval_bc_closed_loop.py)（闭环评估：进度按回合，每 10 回合记一次各变体成功率）、[run_wm_queue.sh](scripts/run_wm_queue.sh)（登记队列）；接入前跑的种子 0 用 `--import-wm-log` 从文本日志导入。
- **怎么用**：`bash ~/Job/learning/scripts/monitor.sh` 启动（已在运行则不重复），Windows 浏览器打开 `http://localhost:8765`；`monitor.sh stop` 停止。电脑重启后要重新启动一次。
- **验证**：内置浏览器里看过页面（队列、运行表、7 张指标图、组内对比）；闭环评估的接入用 10 个回合冒烟测过（成功率曲线正确写入），冒烟数据已删除。对数纵轴刻度少于 3 个的问题已修。
- **顺带发现**：两个训练并行时合计 17.4 步/秒，单独一个 20.8 步/秒 → 队列改为一次一个（见上条 M17）。

### 2026-11-20　加暂停 / 继续按钮

- **起因**：用户要求在网页上能自己暂停、继续训练队列（此前两次暂停都是叫我手动停进程）。
- **做法**：
  - 网页的队列表多一栏“状态与控制”：在跑时有“立即暂停”“当前模型跑完再暂停”；已发出请求时可“撤回”；已暂停或中断时有“继续”。按钮发 `POST /api/control`，服务写 `outputs/monitor/control_<队列>.json`。
  - 训练（[train_wm.py](scripts/train_wm.py)）每 25 步看一次请求；“立即暂停”时把续训需要的全部状态存到 `outputs/wm-v1/resume/<名字>.pt`，以退出码 75 退出；再启动时自动从那一步接着训，训完删掉续训文件。收到 SIGTERM（`kill`）也一样处理。
  - 评估（[eval_wm.py](scripts/eval_wm.py)）每 2 秒看一次，“立即暂停”时直接以 75 退出、不写结果。
  - 队列（[run_wm_queue.sh](scripts/run_wm_queue.sh)）在每个模型开始前、每项评估开始前检查请求；子进程以 75 退出就把队列标为“已暂停”并退出。队列登记时写下自己的进程号和启动命令，网页“继续”按这个命令重新启动它（已完成的跳过）。
  - 服务（[monitor_server.py](scripts/monitor_server.py)）：控制接口能启动进程，所以只接受 Host 为 localhost / 127.0.0.1、并带服务启动时随机生成的口令（嵌在网页里）的请求。

| # | 决定 | 取值 | 理由 | 谁定 | 验证 |
|---|---|---|---|---|---|
| P1 | 暂停的种类 | “立即暂停”和“当前模型跑完再暂停”两种，可撤回 | 用户两次暂停分别是这两种需求（11-19 17:00 要“跑完再停”，11-20 00:03 要“现在停”） | 用户要按钮，形式我定 | 假队列走通全部流程 |
| P2 | 立即暂停时训练怎么办 | 存好续训文件再停，之后从同一步接着训 | 直接杀掉会丢掉最多半小时的训练；续训必须与不暂停的结果一致，否则会影响实验结论 | 我 | 见下面“验证” |
| P3 | 续训文件存什么 | 当前权重、AdamW 状态、学习率调度器、混合精度缩放因子、取样 / CPU / GPU 三个随机数状态、早停计数与两份最好权重、曲线、训练损失的半段累加、已用时间 | 少任何一样，接着训的结果都会和不暂停时不同 | 我 | 6 种“少恢复一样”的改坏版本全被抓到（见下） |
| P9 | 核对续训用确定性算法 | 核对时打开 `torch.use_deterministic_algorithms`，正式训练不开 | 不开时同样的训练两次就差约 5×10⁻⁴，会淹没“少恢复 dropout 随机数”这类错误；正式训练开了会变慢、没必要 | 我 | 打开后两次一口气训完逐位相同 |
| P4 | 立即暂停时评估怎么办 | 直接停、不写结果，恢复后整项重跑 | 评估只要 2–3 分钟，做续评不值得 | 我 | 真队列上测过（见下） |
| P5 | 检查频率 | 训练每 25 步（约 1 秒），评估每 2 秒 | 响应快，读一个小文件的开销可以忽略 | 我 | — |
| P6 | “已暂停”的约定 | 退出码 75 | 与“失败”（其他非零码）区分，队列据此决定是停下还是跳过 | 我 | 假队列、真队列 |
| P7 | 暂停期间的计时 | 不计入已用时间；速度、剩余时间照常算 | 否则暂停一夜后“已用时间”和速度都失真 | 我 | 续训核对里时间连续 |
| P8 | 控制接口的防护 | 只认本机 Host + 随机口令 | 防止浏览器里别的网站的网页向 localhost 发请求“替你按按钮”、防 DNS 重绑定 | 我 | 无口令、错 Host、坏队列名都被拒 |

- **验证（实测）**：
  - 续训与一口气训完一致（[check_wm_resume.py](scripts/check_wm_resume.py)，mse 与扩散各训 200 步、第 120 步暂停）。第一版核对用默认设置：暂停续训与一口气训完的最好权重最大差 4.5×10⁻⁴，可两次一口气训完之间也差 4.9×10⁻⁴——显卡上有些运算（并行求和、注意力的反向）的顺序不固定，同样的训练跑两次就不完全一样。这个“底线”太高：故意少恢复 dropout 随机数的改坏版本差 5.9×10⁻⁴，混在底线里抓不到；少恢复学习率进度的也只是勉强超过。所以核对改为打开确定性算法（`--deterministic`，只在核对里用，正式训练不受影响）：底线变成 0，**暂停续训与一口气训完逐位相同**（mse、扩散的权重、每段训练损失、每次验证损失的差都是 0）。
  - 故意改坏续训（每次少恢复一样），看核对能不能抓到：6 种全抓到——少恢复优化器（权重差 1.6×10⁻³）、学习率进度（7.5×10⁻⁴）、取样随机数（9.9×10⁻⁴）、dropout 随机数（3.4×10⁻⁴）、训练损失的半段累加（那一段训练损失差 0.6）、早停计数。早停计数在 200 步内一直是 0，比结果看不出来，核对另做一份把计数改成 3 的续训文件，看续训时读到的是不是 3。
  - 假队列（3 个任务，每个 6 秒）通过网页接口走了一遍：继续 → 跑完当前再暂停（停在下一个之前）→ 继续 → 立即暂停（任务中途停）→ 继续 → 请求后撤回（照常跑完）；退出的子进程被回收，不会被误认为还在跑。
  - 队列脚本本身：把 `run_wm_queue.sh` 复制到沙盒（换队列名、目录），训练、评估换成几秒钟的假程序，通过网页接口走了一遍：训练中立即暂停（存在第 11 步）→ 继续（“从第 11 步接着训”）→ 跑完当前模型再暂停（停在下一个模型之前）→ 继续 → 评估中立即暂停（恢复后这项重跑）→ 继续 → 请求后撤回 → 跑到底；最后 11 个权重、16 个评估、续训文件 0 个，都对。
  - 评估脚本：用测试队列名发“立即暂停”，8 秒内以退出码 75 退出，没写结果。
  - 没做的：在真队列上按“继续”再按“立即暂停”。用户要求暂停时我不再启动真队列（这一步被权限检查拦下，我认为拦得对），用户第一次按“继续”就是第一次真队列上的使用。
- **用户点“继续”没反应（00:52 报告）**：请求根本没到服务（队列日志里没有“按了继续”）。原因：用户是在应用内嵌的浏览器面板里点的，那里屏蔽了浏览器自带的确认弹窗，`confirm()` 不弹窗、直接返回“取消”，页面就什么也没发（控制台有提示，实测）。我用 curl 测接口时绕过了网页，所以没发现。修法：
  - 确认改成页面里自己画的（按钮位置换成说明 +“确定 / 取消”，15 秒不确认作废），任何浏览器都能用；
  - 服务重启后口令会变：页面收到“拒绝”就向 `/api/token` 取新口令再试一次（这个接口同样只认本机 Host；别的网站的网页读不到它的回应）；
  - 队列表每 5 秒重画一次，会换掉按钮；按下和松开如果正好跨过一次重画，这一下点击就丢了。改为内容没变或鼠标正按着时不重画。
  - 之后在同一个内嵌浏览器里点“继续 → 确定”，00:55 队列恢复（进程 25081），先重跑只用示教种子 2 的评估——这也是第一次在真队列上用这个按钮。
- **注意**：服务或网页代码改了以后要 `monitor.sh restart`，浏览器刷新一下（口令每次重启会变）。

## 2026-11-20　WM 第一版：队列跑完、扩散采样器的问题、报告

报告：[wm-v1.md](reports/wm-v1.md)；学习笔记 [notes/wm-v1.md](exercises/notes/wm-v1.md)，练习 [wm_basics.py](exercises/wm_basics.py)（G01–G10，19 道选择题）。

- **队列**：00:55 用户在网页上按“继续”后一直跑到 03:44 全部结束。扩散 ×3 每个约 30 分钟，到 30,000 步都没早停；预测变化量 ×3 每个约 7 分钟，在第 4,000–4,500 步最好、第 8,000–8,500 步早停。【实测】
- **扩散的评估数值异常**：一步误差约 400（复制当前帧 0.06）。在验证分区上定位到采样器从 t = 1 起步：ᾱ 被截到 1e-5，由预测噪声反推画面要除以 √ᾱ ≈ 0.003，噪声预测约 0.008 的误差被放大成约 800。训练时的验证只测预测噪声、没真正采样，所以没发现。修正：起点改为 0.95（验证分区上扫出来的），不重训；03:53–04:39 通过队列重跑 3 个扩散评估。【实测】
- **修好以后扩散仍明显更差，滚动发散**（分支上第 12–15 步起不如复制当前帧）。验证分区上诊断：教师强制下每步稳定；每步 8 次平均再当输入也只从 1.00 降到 0.84 → 平均预测本身有偏差，集中在方差大的 PCA 方向。猜测“起点从纯噪声出发丢了前几维的信号”用“当前帧加噪起点”检验，几乎没改善，**被否定**。【实测】
- **主要结论**（详见报告“结论”）：主模型每一步都比复制当前帧好（分支第 48 步 0.40 倍）；加分支数据有用（但只用示教的数据量少得多）；“动作 → 后果”只学会一部分，夹爪翻转几乎没学到；W6 建议第一版用均方误差；W2 保持特征本身；W8 在 k = 16 内不加多步损失；W9 用集成的分歧（同一步内秩相关 0.63）；意图最好的权重不能当 WM（M12 仍待定）。
- **练习的改坏测试有个坑**：改坏的文件大小相同、又在同一秒写出时，Python 会沿用上一个文件的字节码缓存（缓存按修改时间到秒和文件大小判断是否过期），第一次跑出“选择题 q14 选错 → G10 不通过”这种张冠李戴的结果。改为 `PYTHONDONTWRITEBYTECODE=1` 并每次删 `__pycache__` 后重跑，连同 q1–q13 一起重新验证：23 个改坏版本全部被抓到。之前续训核对的改坏版本是直接运行的脚本（不走字节码缓存），不受影响。

- **用户问“早停是什么、怎么突然加的”**：早停本身在 W4 的建议里（“dropout + 早停”，11-19 用户同意），但设计总览只写了这几个字，没讲它是什么。我改的是早停**看哪个损失**（M11）：11-19 第一次训练后从总损失改成动力学损失，只在 logbook 里标了“请用户审查”，没有先在对话里问用户就接着训了——这一步应当先问。这次回头在完整曲线上模拟两种规则，发现 11-19 写的依据数字不准（见 M26），已更正；图 [fig_early_stop.png](reports/wm-v1/fig_early_stop.png)。【实测】

**决策记录**

| 编号 | 决策 | 取值 | 理由 | 谁定 | 验证 |
|---|---|---|---|---|---|
| M18 | 扩散采样起点 | `DIFF_TMAX = 0.95`，不重训 | t = 1 处误差放大约 300 倍；验证分区上扫 0.8–1.0，3 个种子都是 0.95 最好；原始 DDIM 的 10 步序列也从 0.9 起步【文献，凭记忆】 | 我（M14 的实现细节，修错） | 验证一步误差 407 → 0.061；[check_diffusion_sampler.py](scripts/check_diffusion_sampler.py) 通过，起点改回 1.0 的改坏版本被抓到 |
| M19 | 选起点、诊断用哪个分区 | 验证分区 | 测试分区只用来报告 | 我 | — |
| M20 | 作废的扩散结果 | 移到 `reports/wm-v1/superseded/`（文件名加 `_tmax1`），不删 | 留作这个错误的证据 | 我 | — |
| M21 | 怎么重跑扩散评估 | 再启动 `run_wm_queue.sh`（已有结果自动跳过） | 队列已全部结束（不是暂停中），走队列用户仍能在网页上暂停 | 我 | 03:53–04:39 跑完 |
| M22 | 扩散发散的诊断 | 4 种滚法 + 按 PCA 维度拆 + 一个能否定的猜测 | 区分“采样抖动”“平均预测有偏”“起点丢信号” | 我 | 猜测被否定，照实写进报告 3.4 |
| M23 | 本次不重训扩散 | 改预测 v、训到早停、加深去噪器——列为 W6′ 交用户 | 是新的实验，GPU 约 2.5 小时 | 我（建议），用户定 | — |
| M24 | 报告的汇总口径 | 3 个种子的平均与范围；扩散的分支测试按 8 次采样平均，另报单次 | 与评估协议一致；单次采样对扩散不公平 | 我 | [summary.md](reports/wm-v1/summary.md) |
| M26 | 更正 M11 的依据 | 在 3 个种子完整的验证曲线上按同样的规则模拟，按总损失会留下第 2,500–4,000 步的权重，画面误差 0.040–0.045，和复制当前帧（0.041）差不多；按动力学留下第 28,000–29,500 步，0.030 | 11-19 只看了前几千步的曲线，写成“停在第 2000 步、0.050、不如复制当前帧” | 我（修错） | [plot_wm_early_stop.py](scripts/plot_wm_early_stop.py)；种子 1 按总损失 0.0396，略好于复制，所以不能说“还不如” |
| M25 | 新练习 | G09（单次采样误差 = 平均误差 + 离散）、G10（反推画面的误差放大）、q14–q19 | 这次评估的知识点和坑 | 我 | 参考答案 10/10；23 个改坏版本全被抓到 |

**待用户决定**（报告第 6 节）：W6（建议均方误差）、W6′（要不要再给扩散一次机会）、W2（建议保持特征本身）、W8（k = 16 内不加多步损失）、W9（建议集成）、M11 审查、M12 意图头过拟合怎么处理、可选的“同样数据量”对照。

## 2026-11-20　阶段总结：进度总览与知识点总结

文档：[progress.md](progress.md)（项目进度，持续更新）、[knowledge-summary.md](exercises/notes/knowledge-summary.md)（知识点与经验总结）。

- **起因**：用户要求把现在的状态、取得的成果、做了哪些选择、还要做哪些选择、今天几号、干到哪一步写进文档，logbook 要索引过去；并把知识点和经验总结一遍。
- **[progress.md](progress.md)**（最后更新 2026-11-20）：
  - 一句话现状：WM 第一版训完、报告已交，等用户决定。
  - 时间线：10-12 到 11-20。
  - 走到哪一步：流程图，研究问题 1–4 各自的进度，和原路线图的关系。
  - 成果一览：都是实测。
  - 决策状态：已定；现在等用户决定，W6、W6′、W2、W8、W9、M11、M12；到时再定。
  - 下一步候选 A–E 和我的看法；已知局限；文档地图。
  - 以后每完成一步或用户做了决定就更新它，页尾有更新记录。
- **[knowledge-summary.md](exercises/notes/knowledge-summary.md)**：
  - 按主题整理 10-15 到 11-20 的知识点：数据与仿真、实验方法、表征、BC、WM 设计概念、WM 第一版、工程经验、做研究的习惯。
  - 每节是“知识点 → 我们的数字 → 经验和坑 → 链接”。
  - 第 0 节单列这两天（WM 第一版）新学的 13 条；第 9 节是 10 道面试速答；第 10 节是自检清单。
  - 已登记到学习地图 [exercises/README.md](exercises/README.md)。
- **顺带整理**：
  - 仓库首页 [README](../README.md) 和设计草案 [wm-design-draft.md](reports/wm-design-draft.md) 开头加了指向 progress.md 的说明：草案里有些【待确认】【建议】已经过时。
  - 学习地图里 WM 第一版那一行补上了检查命令。
  - 下面的“待办”里，已被后来的决定取代、或已经做完的 3 条划掉并注明。
- **发现但没改的**：[research-question.md](reports/research-question.md)（10-15）还是“候选排序”版的假设和对照，和现在的设计（前瞻当策略输入、研究问题 1–4）不一致。重写要用户参与，列进了 progress.md 第 4.3 节。

**决策记录**

| 编号 | 决策 | 取值 | 理由 | 谁定 | 验证 |
|---|---|---|---|---|---|
| M27 | 进度文档放哪、怎么维护 | 新建 `learning/progress.md`，持续更新，页尾记更新历史；logbook 开头加索引 | logbook 按日期追加，是流水账；需要一页随时反映“现在” | 我 | 链接检查通过 |
| M28 | 知识点总结放哪、怎么组织 | `exercises/notes/knowledge-summary.md`；按主题组织，不按日期；数字只取报告和 logbook 里已有的 | 复习和面试按主题问；不引入新的、没核对过的数字 | 我 | 数字逐条对照各报告 |
| M29 | 待办清单 | 已被取代的 3 条加删除线并注明去向，不删除 | 保留历史 | 我 | — |
| M30 | 这次不配新练习 | 总结只汇总已有内容；对应的题已经在各套练习里 | 避免重复出题 | 我 | — |

## 待办

- ~~**WM 设计决定（2026-11-08）**~~（已被 11-09、11-11、11-19 的决定取代，现状见 [progress.md](progress.md) 第 4.1 节）：**WM 设计决定（2026-11-08，用户最终确认，取代先前的 F1）**：F2 加历史——WM 低频（每 m 个控制步一次）输入过去执行的动作、WM 隐状态、语言指令、当前状态和视觉特征，预测未来 k 步隐状态序列；动作预测器每步运行，输入该序列加当前观测输出动作；分开训练、WM 冻结；隐状态序列可解码成状态或动作序列在仿真里回放（诊断用）。m、k 待定；训练时要模拟“前瞻过期”。详见 [concept-foresight-design-choices.md](exercises/notes/concept-foresight-design-choices.md) 3.8 节。**最新的完整设计草案（已定／倾向／待定逐项标注）见 [wm-design-draft.md](reports/wm-design-draft.md)。**

- ~~下一步 d3-h5：世界模型的架构设计~~（已完成：用户 11-09～11-19 定了结构，WM 第一版 11-20 训完）。原文：**下一步 d3-h5：世界模型的架构设计——由用户来定。用户倾向 A（循环记忆加随机隐变量），想做的是方式 2（动作预测器拿 WM 的隐状态加实际观测联合预测动作，WM 提供前瞻），不做端到端的 Transformer；待他确认：前瞻的具体形式（F1–F4，见 concept-foresight-design-choices.md）、WM 是否仍是动作条件的、联合还是先冻结分开训练（他的直觉是先冻结）、前瞻视野（固定还是多视野加不确定性）、新的对照设计，确认后我复述再动手。** d3-h1（反转链表）是用户自己的任务，尚无产物。
- d3-h6（转移对齐审计）在路线图里排在 d3-h5 之后，它不依赖具体的架构；是否先做，等用户的意见。
- 配套练习（d2-h2 的 A01–A08、d2-h4 的 S01–S08、d2-h5 的 E01–E19、d2-h6 的 B01–B14、d3-h2 的 C01–C10）：用户抽空自己练，不阻塞后面的任务。
- 重跑 `view_tasks.py`，生成任务 38 的示教视频（按帧号取帧的修法改过之后还没跑过）。
- 可选：输入尺寸 128 与 224 的对比。
- ~~逐条回放示教验证成功~~：D1 抽查 20 条，按起始位置匹配初始状态后开环重放 80% 成功（见 2026-11-11 D1）。物体初始位置的比对仍未做。
- d1-h1（两数之和）、d1-h2（岗位要求）、d2-h1（有效的括号）：用户自己的任务，尚无产物。
- 留给后续审计：~~数据 10 fps 与仿真 20Hz~~（D1：一帧 = 一个控制步）、图像 256 与 128、~~示教是否从官方 init 出发~~（D1：相近但不精确，推断）。
- 任务 38 的示教视频已下载，可用 `view_tasks.py` 生成它的演示视频。
- E 盘旧目录（搬迁前的备份）何时删除：新位置的内容已推送到 GitHub（`52d207c`），等用户确认后再删。
- 是否把 `WSLInterop` 登记项写进 `/etc/binfmt.d/`，让它不再被中途清掉：等用户决定，未做（interop 本身已在 2026-11-01 修好，见速查第 5 条）。
- 评估循环里是否加入常驻实时窗口：E1 没加（批量评估录视频）；需要时再加。
- ~~D4 扰动数据~~：已完成（见 2026-11-13 D4，1372 条分支）。~~WM 的结构细节 W1–W9~~：用户 2026-11-19 按建议确定。~~WM 第一版的训练队列~~：11-20 03:44 全部训完，扩散评估修正后 04:39 重跑完；报告见 [wm-v1.md](reports/wm-v1.md)。**等用户决定**：W6、W6′、W2、W8、W9、M11 审查、M12（见 2026-11-20 条目末尾）；再下一步做什么也由用户定。
- 可选：E1 加训练种子（每个种子两个变体共 200 个回合，并行约 25 分钟），判断空间特征在方法层面是否更好；诊断里补“末端离碗的最近距离”，分清没够到和没抓住。
- ~~2026-11-01 提交 `52d207c` 之后新写的 logbook 内容（本条及速查第 4、5 条）尚未提交。~~（早已提交；之后每个任务做完都已同步。）
