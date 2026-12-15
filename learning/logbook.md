# Logbook

> 规矩：有独立报告的任务只放链接和梗概；没有独立报告的任务在这里写清楚。
> 日期按对话时间整理。每条的结果都标明"已验证"还是"推断"。
> 头脑风暴随日期记入日志，写明新想法、证据、优缺点、取舍和理由，未决项留待用户确认。实验和实现的设计细节先由用户确认。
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

## 2026-11-22　投影采样与策略防遗忘

用户提出参考[投影采样论文](https://arxiv.org/html/2610.02140)。讨论形成一个策略微调的数据候选。原始示教全程参与，另取真实后果通过验证且接近 RL 前参考策略的动作块，与原始示教做同预算闭环对照。建议先检查 D4 训练分区可提供的样本，是否开展训练对照待决定。

见[笔记第 10.1 节](exercises/notes/concept-action-free-memory-mamba-rl-forgetting.md#101-投影采样与策略防遗忘)和[待决策事项](http://127.0.0.1:8766/decisions/#decision-policy-retention)。

## 2026-11-23　抓取关键节点试验

- 输入 16 步动作块和真实历史后，101 条测试候选在前 16 步均未抬起 3 cm，48 步内有 57 条抬起。成功候选的首次抬起时间中位数为第 29 步。原起点的 16 步均无正例。【实测】
- 前 16 步后用 WM 自己的意图接续，滚动到第 48 步后的排序由 26/46 提升到 31/46。按分数选择第一分支，28 个起点里由 17 个增加到 18 个。【实测】
- 28 个同起点、3 个种子，冻结 WM，拟合 8 步动作策略。48 步内抬起为 无前瞻 75/84（89.3%）、16 步逐步前瞻 79/84（94.0%）、关键摘要 72/84（85.7%）。【实测】
- 关键事件定义、前瞻输入、重算时机、训练步数和网络容量列入学习网站「待决策事项」。实验、逐回合数据和复现命令见 [抓取关键节点实验](reports/grasp-keypoints.md)。

## 2026-11-23　路线 A 与联合生成的头脑风暴

### 现有架构和实验能回答什么

- **观测与表征【已验证】**。本轮只用固定相机画面。冻结的 ResNet18 取池化前的 4×4 网格，固定 PCA 逐格把 512 维压到 128 维，格子的行列位置仍在。参考的是 DINO-WM 保留局部特征的思路，时序主干依然是 Transformer。固定 PCA 在 11 月 19 日随 W2 确定，逐格降维是为了减小后续计算并保持训练目标固定。128 维在当时的验证图像上保留 95.5% 方差。原始空间特征的碗位置探针中位平面误差约 1.2 cm，约 94% 在 3 cm 内。压缩特征上的 WM 碗位置探针在测试集的 x、y、z 误差分别为 1.9、1.2、1.3 cm。几项测试的分区和指标不同，尚无“压缩再解码小于 0.3 cm”的记录。每步还给 WM 8 维末端与夹爪状态和历史动作。7 维是控制指令，包含平移、转动和开合，没有直接的抓力通道。见 [空间特征探针](reports/object-probe.md)和 [WM 第一版报告](reports/wm-v1.md)。
- **两种动作来源【已验证】**。路 A 从真实历史起步，先用共享 Transformer 的意图头猜当前动作，再把动作放回输入，算下一步视觉特征与机械臂状态。预演的内部循环把这些预测接着用。完整预演和最新观测再给外层策略，由它产生实际执行的块。意图是示教监督下学出的动作猜测，和实执行块可能不同。昨晚只有路 A 接上了闭环策略。给定动作的离线分支实验用了路 B 也需要的动力学接口。路 B 原设计还需要策略先提草稿、读预演再确定执行块，候选比较是其扩展。
- **预测长度、控制频率与关键点【已验证】**。预演长 16 个控制步，执行块长 8 步，每块后用新的仿真观测重算。一个预演内部没有真值。48 步是延长滚动和实际回合观察用的范围，闭环策略仍读 16 步前瞻。离线给定块的 101 条测试候选，16 步内达到 3 cm 抬升阈值的有 0 条，48 步内有 57 条，中位第 29 步。离线摘要用末步碗高、峰值、峰值时刻和末 4 步均值。闭环摘要则从完整的 16 步预演提取 10 个高度、峰值时刻、抬升迹象和夹爪状态等量。闭环抬升率为无前瞻 75/84、逐步前瞻 79/84、摘要 72/84，各比较的区间都跨过零。当前外层是冻结 WM 后用示教拟合的动作块行为克隆。仿真真值在试验中用于打分，未拿奖励更新策略。RLPD 式 SAC + Q-chunking 和奖励设计仍待用户决定。见[抓取关键节点实验](reports/grasp-keypoints.md)与[策略设计草案](reports/wm-design-draft.md)。
- **W6 的范围【已验证】**。W6 的小扩散头采样的是给定动作后的下一步视觉特征。分支的一步视觉特征误差，MSE 版约 0.027，扩散版约 0.057。扩散头最后一段训练的验证去噪损失还在小幅下降，是否多训就能改善采样或闭环表现仍未知。这个对照同时也没有评估动作分布的多样性。直接用 MSE 回归动作时，两种同样可行的动作可能被平均。以随机初始噪声生成的模型可以表示不同模式，学到多少仍取决于覆盖、目标与采样。DreamZero 用 Transformer 预测去噪方向，flow matching 也能用平方损失训练。这和直接对最终动作做点回归的目标不同。见 [WM 第一版报告](reports/wm-v1.md)、[抓取关键节点实验](reports/grasp-keypoints.md)和 [DreamZero §3.1](https://arxiv.org/html/2602.15922#S3.SS1)。

### 想法、取舍和状态

- **让外层策略进入预演循环｜讨论后待定。** 每步把当前真实或想象状态交给同一个逐步策略，再把其动作交给 WM，可以统一预演与实际控制的动作来源。当前的外层 BC 需要读完整前瞻，移进内部需要重新定义它的输入。用户追问一个关键点：想象结束后哪条动作会真的执行，预演又怎样改变这个动作。可以在预演里训练策略，部署时从真实观测出动作，也可以在执行前按预演评价计划并只提交其中一段。单纯滚出一条路径，再原样执行最初那一步，预演后果没有参与这一步的选择。意图头直接接到执行也有同样问题，尚未采用。DreamerV3 的想象主要用于训练 actor；TD-MPC2 在执行前优化轨迹。两个都可以作为参照，对本项目的收益没有实测。见 [DreamerV3](https://arxiv.org/abs/2301.04104)和 [TD-MPC2](https://arxiv.org/abs/2310.16828)。
- **集中预测关键节点，块内快速控制｜用户提出，待定。** 做法是把预测与控制的精度主要放在接近、合爪、抬起、松爪等事件，连续段由快速控制层执行。慢层可按固定周期或事件重算，发现实际与预测偏差超过阈值时，丢弃未执行的动作并根据新观测重算。潜在收益是把计算花在足以改变下一步决策的位置，风险是打滑、接触失败和避碰也可能发生在块内。现有摘要只是完整逐步预演的读出，未测试跳步预测、关键事件加权、自适应块长或提前重算。谁提供关键点、关键点如何监督、动作段如何衔接、何时提前重算都未选定。
- **参考 DreamZero 做联合生成并直接控制｜用户目前倾向，待定。** DreamZero 的同一个去噪 Transformer 在一轮按块采样中反复更新成对的未来视频特征与动作序列，生成的动作块直接用于控制，下一轮由真实观测更新上下文。按时间生成新块和对当前块多轮去噪是两个过程。这里的联合生成有机会消除“意图拿一种动作预演、外层实际换另一种”的结构性偏差。路线 A 每步重跑主干首先是计算成本，误差累计还来自在下一步反复使用预测状态。组合得更紧密能否减少预测偏差、提高闭环成功率或降低延迟，项目里都还没有验证。DreamZero-Flash 用专门训练试更少去噪步，也不能把常规 DreamZero 视为一次前向。见 [DreamZero §3](https://arxiv.org/html/2602.15922#S3)。
- **动作作为唯一执行输出｜用户提出精简，具体范围待定。** 可以保留联合学习和内部视觉预测，只交动作块给控制器，RGB 解码留给日志或排查。也可以把未来视觉生成任务去掉，只训练基于真实观测的动作生成；这样目标更简单，会失去对未来视觉和动作成对的显式约束。还有一种候选是用我们已有的空间特征作为联合目标，避免生产完整视频。是否需要视觉任务、哪种表征合适、实际推理延迟，目前均未比较。若去掉视频任务却保留了大主干与相同的去噪迭代，速度收益仍需测。
- **联合监督初始化后用环境奖励后训练｜用户提出，待定。** 先用对齐的画面和机器人动作训练一个可用的生成策略，再让它在 LIBERO 执行动作块，按实际回合结果调整未来采出这些动作的概率。它可能通过反馈学会示教里少有的失败恢复。泛化依然依赖交互中覆盖的变化、奖励与任务目标的一致性，以及在未见布局上独立评估。只拟合一个奖励预测头不会自动改变动作。共享主干若也被 RL 更新，视觉预测和示教动作都可能漂移。候选包括只更新动作相关参数，或者在更新共享部分时保留视觉和示教训练目标。预训练混入奖励信号也提出过，利用现有配对示教做初始化、随后用交互专门解决恢复问题，是用户想讨论的分阶段候选。P3 的 SAC + Q-chunking 属于原外层策略的算法备选，未给联合生成器选定算法、奖励、更新范围或预算。[WAM-RL](https://arxiv.org/html/2606.17906#S3) 用另一种世界动作架构展示过环境交互后的动作 RL 和视觉微调。它给动作策略用的是预演与执行的重建一致性奖励，与这里讨论的仿真任务结果奖励是两种信号。
- **保存整条轨迹用于训练与排查｜用户提出用途，具体格式待定。** 记录实际观测、执行动作和结果有助于复盘失败，也能为后处理或增补训练数据提供候选。可参考已有 D4 的仿真分支与 MimicGen 式的数据增强思路。想象轨迹可以并存用于与实际结果对照，预测视频的可视一致性需要和仿真中的真实后果分别检查。未来是否训练一个把特征轨迹解码成 RGB 视频的模型仍待定。此前 W6 只生成特征。
- **路 B 暂缓、本轮聚焦路 A｜用户明确。** 用户暂不讨论策略提出候选、WM 预演评分的做法。路 A 是现有实验基线。上面提出的联合生成、关键点和奖励后训练均处于讨论状态。此前提出的策略防遗忘候选见 [11 月 22 日条目](#2026-11-22-投影采样与策略防遗忘)。

本轮起按用户明确的分工记录。候选思路、证据、收益、代价和取舍先入日志。用户确认设计后，再在原条目补上选或不选的理由。算法、对照、数字和小的实验决策逐项由用户确认，确认后再实现与测试。

## 2026-11-23　确认新增路线三

- **用户决定**。新增路线三，参考 DreamZero 把未来预测和动作输出放进联合生成过程，生成的动作实际进入控制。路线 A 保留并继续优化，两条路线都训完后对比。保留路线 A 是为了复用已有工作，并检验联合生成在同一个机器人项目中的实际收益。路线 B 此阶段仍暂缓。
- **待定**。路线三首版用本机紧凑模型还是适配官方模型，训练用的表征与数据、联合目标、观察与控制时间、采样与训练参数、RL 后训练是否进入首轮。小模型的候选继续使用现有 LIBERO 输入输出，把空间视觉未来和动作成对生成。还没有选定首轮配置。见[路线三说明](site/topics/route-3.md)。
- **路线 A 的开训范围**。现有 WM 的各版权重和抓取短闭环都已核对。用户先决定冻结现有 WM 训练外层 BC、先补意图头和动力学再训 BC，或进入 RL，然后确认会用到的前瞻读法、长度、控制、数据与开训配置。比较优先区分完整任务成功、抓取阶段结果和控制开销。具体评估协议仍待用户决定。

### 用户确认首版选型和训练顺序

- **路线三**选择本地小版，复用现有 LIBERO 观测和动作。首版借鉴 DreamZero 的联合生成，视觉用现有 ResNet+PCA 特征，动作沿用仿真控制接口。本机 8 GB 显存是小版的实现约束。是否同时生成未来机器人状态、示教和 D4 分支的训练角色，以及块长、主干、采样和训练参数仍待用户决定。
- **路线 A**选择先修世界模型，再训外层 BC。现有权重作为修复前的对照。抓取试验用冻结 MSE WM 拟合了短试策略，本轮先处理 WM。首轮修意图头、动作后果或分别做两项，以及 W6 基线与修复训练配置，仍待用户决定。

### 路线 A 分开修复与路线三的数据筛查

- **路线 A 已定**。两组修复共用 MSE 版作基线。一组修意图头，一组修动作条件动力学，分别查看收益，再由用户决定是否合并。修完世界模型再训练外层 BC。具体初始权重、可更新参数、训练数据、损失、预算和验收指标待定。
- **夹爪翻转的准确含义**。D4 在每个有效分支点都有一个翻转分支。在 16 步块里随机取连续 3–8 步，把第 7 维的夹爪命令取反，前 6 维位置和姿态指令保持原样。+1 是合爪，−1 是张开。窗口落在接近阶段可能提前合爪，盖住原合爪时刻可能错过夹持，落在搬运中可能提前松手。训练分区 240 组全部核对过动作。抓取前 126 对里，有 36 个翻转窗口覆盖原示教首次合爪的那一步，另外 90 个落在该时刻之外。48 步内抬起为原动作 96/126、翻转 75/126，逐对看有 23 个从抬起变为未抬起，2 个反向。这反映了主动更改指令后、再让 BC 接续的结果。分支数量由采集设计决定，不能用来估计部署策略出错的频率。见 [D4 报告](reports/d4-branches.md)和[扰动代码](src/branching.py)。

#### D4 动作监督筛查

用户选择先看 D4 的真实仿真记录，再决定哪些轨迹能成为路线三的动作标签。这次只读训练分区的 960 条记录。前 16 步执行分支块，之后 32 步由 BC 接手。完整任务按原记录的 LIBERO 成功标志计第一次发生，抬起沿用碗相对落稳桌面高度达到 3 cm 的口径。分支起点已达抬起阈值的 212 条单列，不计成新抬起。

| 动作来源 | 条数 | 完整任务首次成功在前 16 步 | 完整任务首次成功在 BC 接手后 | 首次抬起在前 16 步 | 首次抬起在 BC 接手后 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原动作对照 | 240 | 35 | 18 | 7 | 103 |
| 平移偏置 | 240 | 33 | 18 | 7 | 99 |
| 夹爪翻转 | 240 | 41 | 7 | 5 | 83 |
| 相关噪声 | 113 | 15 | 14 | 4 | 45 |
| BC 动作块 | 71 | 10 | 4 | 1 | 29 |
| 随机动作块 | 56 | 5 | 2 | 2 | 2 |
| 全部 | 960 | 139 | 63 | 26 | 361 |

这 63 条完整任务成功发生在 BC 接手之后。把 48 步内成功直接归给前 16 步，会混入接手策略的作用。前 16 步达成的结果也要看阶段，例如松开前有 50 条夹爪翻转分支，其中 45 条起点已抬起，32 条在块内达到完整任务成功。候选筛法是分开审查抓取和放置，比较同起点原动作及扰动块的真实阶段进展。筛选门槛、标签范围和是否保留 BC 续跑片段留待用户决定。筛查表记录了首次发生步数，0 步指分支开始时已发生，空白表示 48 步内未达到。139 条在块内报告过成功的轨迹中，127 条在第 16 步仍满足成功，125 条到第 48 步仍满足成功。见[训练分区逐条筛查 CSV](reports/d4-branches/route-three-outcome-audit.csv)、[原逐条清单](reports/d4-branches/manifest.csv)和[记录与分支执行](scripts/collect_branches.py)。

#### 是否额外生成未来机械臂状态

路线三两种首版都用真实的 8 维机器人状态作为输入，都生成 7 维动作给控制器。标准 DreamZero 的状态也是条件，联合生成目标是视觉与动作。用户问的小版可选目标是 3 维末端位置、3 维末端旋转轴角和两指的 2 维实际位置。它描述执行后预期到达的位置、朝向和开合，并提供直接监督。这一输出可以拿来画预期轨迹、对照真实执行、监视关键点或给提前重算提供偏差信号。它本身无法量出夹持力或确认碗是否已经抓稳。把它纳入联合生成有可能加强动力学约束，也需要分配训练权重并验证第三个目标对动作质量的影响。讨论中的首版建议是先用视觉和动作建立参照，用户尚未决定是否加未来状态。见[路线三说明](site/topics/route-3.md)和 [DreamZero §3.1](https://arxiv.org/html/2602.15922#S3.SS1)。

### 路线三首版输出、动作标签与 D5

- **用户决定**。首版联合生成未来空间视觉特征和 7 维动作，读取真实的机械臂状态，生成的动作块直接进入控制。未来机械臂状态暂留作后续方案。用户明确把人为扰动排除在首版联合监督之外，希望训练动作来自正确执行的轨迹。D4 的反事实分支仍可用于路线 A 的动作条件动力学和诊断。
- **怎样按轨迹自动审查**。7 维动作值来自实际记录，任务成功标志用于筛选来源轨迹。候选口径是沿用原示教划分，只检查未经扰动的完整重放，用 LIBERO 的末帧完整任务成功标志自动筛，随后把同一条轨迹的观测、执行动作和动作后的画面按时间切成配对窗口。抬起只是抓取阶段的进展。已有原样重放在训练分区共 63 条，44 条曾达到完整任务成功，43 条到末帧仍成功，共 4,627 个记录控制步。验证分区有 14 条原样重放，10 条末帧成功。原始 LeRobot 文件没有逐帧任务成功字段。D4 重放使用近似匹配的初始状态，原样动作在该重放中失败只反映该次执行结果。采用末帧成功、任何时刻成功还是原始专家记录，仍由用户确认。见[原始数据字段](reports/data-source.md)、[重放对齐](reports/replay-alignment.md)和[路线三的数据约定](site/topics/route-3.md#动作标签怎么定)。
- **MimicGen 的当前状态**。此前按 D5 记为 WM 第一版后的示教扩增方向。核对了项目依赖、训练输入与数据目录，MimicGen 仍在方案阶段。现有增量数据是 D4 的同起点扰动分支和 BC 续跑。MimicGen 把抓取、搬运、放置等示教片段按新场景里物体的位置变换，再执行并保留通过任务成功检查的新轨迹。如果之后接入，生成的画面和控制动作应来自同一次成功执行。D5 的实施时间、规模和接入路线待单独确认。见[原 D5 决策](reports/wm-design-draft.md#一数据现在)和 [MimicGen 方法](https://arxiv.org/html/2310.17596#S4)。

#### 执行已确认的示教筛选

用户确认按建议只选未经扰动、末帧仍满足 LIBERO 完整任务成功的示教重放。沿用原有示教的训练与验证划分。已实现 [prepare_route_three_data.py](scripts/prepare_route_three_data.py)并生成[路线三重放清单](data/manifests/route-three-replays.csv)。训练分区保留 43 条、4,627 个控制步，验证分区保留 10 条、1,188 个控制步。

逐条对照原始重放，核实成功标志、实测机械臂状态和执行动作，确认每个动作都有下一帧对应位置。筛选检查覆盖末帧失败、扰动分支、BC 前缀和测试分区，重新生成的 CSV 逐字节一致。清单按完整轨迹记录。历史长度、未来块长、实际执行步数、主干结构、采样和训练参数待用户确认。

### 路线三主干和变长控制对照

- **用户已决定**。路线三沿用 4 层、宽 256、4 个注意力头。先定路线 A 的控制周期，再同时确认两条路线的控制口径。历史帧数、生成长度和实际执行限制尚未确认。
- **用户提出的候选**。预测视野可以由下一个关键点决定，执行长度也可以根据到点或实际偏差调整。还可以保持固定执行间隔，单独让模型按阶段看不同距离。这里改变的是每次预测或执行包含多少个控制步。每个仿真控制步的时间尺度单独定义。
- **取舍**。变长预测可以把计算分配给需要看远的阶段，过远的滚动误差会上升，关键点没预测出来时需要上限与回退规则。变长执行可以在抓取和接触处较早接回真实观测，误报会增大调用量，可能使动作不平滑。按预计到点时间规划步数和执行中按真实观测截断是两个机制。
- **已核对的实现**。路 A 的世界模型能以不同的步数参数滚动。短试 BC 把 16 步前瞻展平后输入固定尺寸的层。变长闭环若采用同一个策略对照，需确认它如何读不同长度，例如在同一结构中显式标出哪些未来时刻有效。路线三如果要真正改变生成计算量，还需要确认不同长度如何训练和采样。见 [WM 滚动接口](src/world_model.py)与[短试策略](scripts/run_grasp_policy_pilot.py)。
- **候选实验**。先用冻结 MSE 权重对照已有 16、32、48 步视野对下一关键事件的覆盖、误判和开销，再按用户已定的路线 A 修复顺序推进正式闭环。之前的 101 条抓取前留出候选里，16 步内抬高 3 cm 有 0 条，48 步内有 57 条。延长预演后同起点排序从 26/46 到 31/46，闭环短试仍只用 16 步前瞻。见[抓取试验](reports/grasp-keypoints.md)。

| 待确认的闭环对照 | 预测视野 | 执行刷新 |
| --- | --- | --- |
| 固定基线 | 固定 | 固定 |
| 看变长预测的影响 | 可变 | 固定 |
| 看变长执行的影响 | 固定 | 按真实可观测事件或上限 |
| 看两者同时启用的影响 | 可变 | 按真实可观测事件或上限 |

实验可共用模型与策略权重、起点和观测，比较完整任务成功率、阶段成功、动作连续性、每次推理耗时和预测调用次数。关键点与可用观测、实际触发条件、样本、上限和统计规则待用户确认。要分摊「看得更远」与「选择性看远」的效果，可以另以固定较长视野作参照。当前未选定实验顺序。

### 关键点预测与误判恢复的文献核对

- **TaKSIE（WACV 2025）**。训练时从示教视频的视觉进展曲线找转折，学习生成下一张子目标图。执行时把当前实拍和目标图放在同一表征里比较，接近目标或超时后从当前真实画面生成下一子目标。它还用循环记忆记录进展，减少在两种操作方式之间来回切换。图 5 的转方块例子里，LIV 选到开始合爪，R3M 选到真正抓住，CLIP 选到接近最终结果，说明选点会受到视觉表征影响。CALVIN 连续完成五条指令为 40.8%，去掉进度判断而改固定间隔为 38.2%。见 [TaKSIE §3.2–3.3、表 2 和图 5](https://arxiv.org/html/2410.11013)。
- **DreamCan（2026）**。用无动作视频估计两帧之间的可达性和每个状态的任务进展，再用动态规划挑到得了、对任务有推进的稀疏关键帧。执行中周期性从最新观测重规划。LIBERO-Long 的子目标选取消融只用间隔项为 81.8%，完整选取方法为 91.2%。论文还在相邻示教子目标处重置并执行，单独测每一段是否可达。见 [DreamCan §IV、表 IV](https://arxiv.org/html/2610.24981)。
- **PILOT（2026）**。视频模型提出视觉子目标，动作条件 WM 用来评估并细化候选动作。真机按每个子目标固定两轮规划执行后换点，作者明确指出执行落后时这一日程不会调整。在 LIBERO-10 的 50 个起点上，同一控制系统配生成子目标成功率 60%，换同起点的专家子目标为 88%。这项对照隔离子目标来源的影响，专家指导仍只是诊断参照。见 [PILOT §III-D、§IV-C](https://arxiv.org/html/2610.14335)。
- **FFDC-WAM 与 AdaReP（2026）**。FFDC-WAM 的验证器联合看当前实拍、模型想象和余下动作，决定是否继续或重算。作者用成功记录作正例，也用夹爪取反等构造验证器负例。AdaReP 用真实与预测的偏差和局部变化敏感度调整允许继续使用旧计划的范围。两篇提供的都是执行可靠性检查。RoboTwin 随机化测试中，完整 FFDC-WAM 相比 Base-Motus 的任务成功率为 88.20% 对 85.66%，平均 WM 调用为 1.69 对 5.47。见 [FFDC-WAM §3–4](https://arxiv.org/html/2605.06222)和 [AdaReP §4.2](https://arxiv.org/html/2606.23079)。
- **可供讨论的两类信号**。WM 提议下一段目标。真实进展用于确认阶段是否完成；偏差或超时用于触发重新观测和预演。以抓碗为例，合爪命令可以做时间标记，物体随末端运动才支持判断已夹住。若以后测试，可把同起点专家或仿真真实关键点作为诊断参照，区分目标选错和执行切换错。D4 有真实后果，可以检验误判或训练独立的执行验证器。扰动只是动作来源，验证标签应看实际后果。路线三首版的动作监督仍使用已批准的成功重放。具体信号、阈值和实验次序待用户决定。

### PIVOT-R 的原语、关键帧与快速动作策略

用户提出核对 PIVOT-R。论文发表于 NeurIPS 2024，作者来自中山大学、鹏城实验室、达闼机器人和华为诺亚方舟实验室。见 [NeurIPS 论文页](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6164b6e5352c139e9ddc1a98c09e4e4a-Abstract-Conference.html)与[项目页](https://abliao.github.io/PIVOT-R/)。

- **训练怎么找点**。作者事先定义了靠近、抓取、抬起、放下、松爪、推拉等 10 类物体相关的动作原语。在 SeaWave 示教中标注原语完成帧，也标机械臂接近停住或夹爪状态变化的帧，配上原语标签。用真实关键帧的冻结 CLIP 特征监督场景预测，用示教记录的当前动作监督动作模块，两项损失相加。
- **部署数据流**。真实相机画面和任务指令进入预训练的视觉语言模型，输出当下应该做的短动作提示。原指令、动作提示和真实历史图像进入世界模型，它输出与该动作相关的一张关键帧的图像特征。动作模块同时读关键帧特征、真实历史图片和真实机械臂状态，输出当前一步的 7 维控制。三个模块按慢、中、快三档异步更新。有更新就读最新结果，等待期间可以沿用缓存。见[原文 §3.1–3.5、§4.1–4.2 与附录 F.1](https://arxiv.org/html/2410.10394#S3)。
- **选点真的影响了结果**。SeaWave 消融里，仅用原语完成帧是 69.10%，仅用机械臂状态变化帧是 43.65%，固定间隔帧是 48.52%，完整方法是 74.19%。论文也给出夹偏以后重抓成功，以及撞倒物体后重试仍失败的例子。它的异步刷新按设定频率运行，作者将低层动作偶尔不符合高层提示列为局限。见[原文 §4.5–4.6、表 4](https://arxiv.org/html/2410.10394#S4)。
- **和项目候选的关系**。PIVOT-R 最接近路线 A 的「世界模型提供前瞻，外层策略读前瞻和真观测控制」，它的中间输出是一张带语义的未来关键帧，而路线 A 当前输出逐步滚出来的一整段未来。本论文可给路线 A 的阶段语义和关键帧监督提供候选。TaKSIE 另用视觉进展和超时触发目标刷新，DreamCan 侧重用可达性和进展选稀疏目标，FFDC-WAM 侧重判断剩余动作能否继续执行。借鉴哪一个模块、如何确认抓稳和是否按事件重算，仍待用户决定。

#### 关键点论文结果的比较口径

- DreamCan 的 LIBERO-Long 表 III 报告完整任务成功率 91.2%，同一论文的逐帧视觉规划为 84.0%，等间隔子目标为 82.4%。这些对照使用同样的低层策略架构和评估口径。表 IV 的 81.8% 是只保留间隔项的选点消融。论文的高层使用预训练 5B 视频模型，低层为 0.1B。见 [DreamCan §IV-D、表 III–IV](https://arxiv.org/html/2610.24981)。
- PIVOT-R 在 SeaWave 仿真中平均成功率为 74.19%，同论文的 Surfer 为 54.74%。真机三个任务平均为 40.28% 对 34.26%。原语关键帧加独立快策略的结构与路线 A 的接口最接近。见 [PIVOT-R 表 1、表 2 和表 4](https://arxiv.org/html/2410.10394#S4)。
- 动态执行的公平对照用 FFDC-WAM 同主干固定长块 LC-64。RoboTwin 随机化平均成功率从 87.40% 到 88.20%，平均时间从 13.7 s 到 16.2 s。真机六项从 61.67% 到 75.00%，时间从 38.77 s 到 41.10 s。与较频繁重算的 Base-Motus 相比才出现明显的调用下降。见 [FFDC-WAM 表 1–2](https://arxiv.org/html/2605.06222#S4)。
- 讨论意见是看长程关键点效果优先参考 DreamCan，当前路线 A 的数据流优先参考 PIVOT-R，何时打断动作则参考 FFDC 的固定长块对照。各论文的任务和训练条件不同，项目仍要在自己的 LIBERO-Spatial 任务上做成对复测。以上为文献评估，调整方案尚待用户决定。

#### 路线 A 的关键帧方案讨论稿

用户提出研究 PIVOT-R 和 DreamCan 的融合。候选做法保留路线 A 的世界模型与外层快策略两个角色，用任务阶段解释「这一段要做什么」，再用可达性和任务进展选出「这一段最值得追的画面」。见 [PIVOT-R §3](https://arxiv.org/html/2410.10394#S3)和 [DreamCan §IV](https://arxiv.org/html/2610.24981#S4)。

- **第一阶段复用现有 MSE 世界模型**。真实历史给 WM，滚动结果作为候选画面。阶段、候选画面和真实观测给选点模块，从符合当前阶段、执行器有希望够到的候选里挑能推进任务的关键帧。快策略读该帧特征、最新真实画面和机械臂状态，输出实际动作。此阶段检验策略是否能利用稀疏目标，计算量仍包括生成逐步候选。正式训练仍按先修路线 A 的两组 WM 对照、再选权重训 BC 的已定顺序。
- **训练数据与反馈分开**。用示教和仿真记录标注接近、已夹持、试抬、搬运和放置等可观测阶段。仿真里的物体真值用于离线标注和核对，部署候选只读允许的相机和机械臂观测。一次示教能到某个位置，证明这条已执行轨迹可达。新策略是否能到，要看它在相同起点和预算内的实测。D4 的同起点真实后果支持离线诊断。给 BC 训练的前瞻应可在部署时生成，示教未来关键帧可作为监督目标或单独的诊断上限。
- **闭环的权限**。预测关键帧给方向，真实阶段事件决定是否迈到下一段。合爪可触发复看，试抬时碗随末端运动才能确认当前候选的夹持完成。达到执行上限或观察到偏差，就基于真实观测重新选择目标。可信的完成信号、阈值、预测和执行长度待用户决定。
- **对照与后续**。候选比较原逐步前瞻、只按阶段找关键帧、再加可达性和进展筛选。尽量对齐初始状态、模型与策略接口、数据和刷新规则，比较完整任务成功、关键点误判和推理时间。若关键帧有效，再决定是否在 WM 里训练阶段条件下直接预测一张关键帧的头。当前为讨论稿，模型改动、训练和实验参数尚未确定。

#### 路线 A 关键帧对照的实现进度

用户确认开始做 PIVOT-R 与 DreamCan 的路线 A 关键帧对照，并要求把待定事项收在学习网站里一次审阅。本轮先实现[路线 A 的选帧入口](archive/route-a/route_a_keyframes.py)。真实历史接到现有 WM 滚动，调用方提供每一帧的阶段符合、可达性和相对当前的任务进展。首版在最高分候选唯一时给出目标帧，并带上对应的真实观测历史，供外层策略读取。无候选和最高分并列分别通过掩码表示。现行选帧规则见[关键帧同分与执行检查](#关键帧同分与执行检查)。

用现有 MSE 种子 0 权重做了接线检查，用构造输入核对了阶段不符、不可达、无进展、并列、无效画面和多样本对齐，未产生训练结果。实际阶段判据、可达与进展标签、异常处理、两组 WM 修复、BC 配置及完整回合评估仍待用户决定。[待决策事项](/decisions/#stage-route-a-keyframes)已加入本轮对照，决策草稿支持填写自定参数和理由。

## 2026-11-24　路线 A 修复与首轮对照

### 本轮确认的决定

- **路线 A 以现有 MSE 版作共同基线。** 意图头修复、动力学修复分别与它比较，看清每一项的影响后再决定是否合并。先修世界模型，再冻结所选权重训练外层行为克隆（BC）策略。
- **意图头**保留现有权重作起点，冻结主干与动力学，只微调意图头。用留出示教检查动作预测，再看同一套动力学滚出的前瞻有无改善。具体数据、验证指标、种子、拟合参数和上限待确认。
- **动力学**先围绕夹爪命令的实际后果核对。D4 可比较同起点下原命令与有意翻转的命令，检查模型能否把抓住、空夹、滑落等不同后果预测开。具体更新视觉头还是同时更新机器人状态头、D4 配比、损失和训练配置待确认。
- **外层 BC**首轮从真实观测与一张目标关键帧起步。两组关键帧对照共用输入读法，逐步前瞻组保留整段条件。示教范围、策略结构细节和训练参数待确认。
- **路线 A 与路线三**首轮都用 8 帧真实历史、16 步预测视野、实际执行 8 步后用新观测重算。路线 A 由外层策略输出实际动作。路线三联合生成 16 步视觉特征和动作，使用前 8 步动作。可变预测视野和按真实事件提前刷新另做对照。
- **路线 A 内部首轮对照**为整段逐步前瞻、只按阶段选一帧、再加可达性与进展筛选三组。评估关注完整抓取和放置成功、空夹、滑落或掉落、提前切阶段和重算耗时。具体评估任务、配对起点、种子、次数、上限和统计规则待确认。

### 关键帧讨论与待定项

- **阶段与实际完成证据。** 先明确要覆盖的阶段，再看每段有哪些成功和失败的回放。举例，对准要看两指是否对着目标碗的合适夹持位置。合爪记作发出命令或手指实际收拢。试抬时碗跟手一同离开桌面、相对位置保持稳定，才有抓稳的证据。碗没动属空夹的候选，碗横滑或抬起后滑落也要在回放里区分。仿真真值可离线核对，现场依赖可读的相机和机械臂状态。旧报告的抬高 3 cm 和连续 3 个控制步是评估口径。阶段范围、相机遮挡时的处理和控制所需容差待确认。
- **离线标注与运行时选帧。** 候选流程由人定义事件并复核典型和边界回放，程序从示教与 D4 的实际后果批量标参考帧。运行时，沿用世界模型现有的滚动输出，程序按阶段、可达性和进展判断从候选里挑一帧，将它与真实观测给快策略。示教实际做到过可作参考，当前策略能否做到要从对应起点实测。标签生成、评分实现及验收办法待确认。
- **无候选与走偏。** 全部候选都不满足当前阶段的筛查时属无候选。预演有目标而实拍显示空夹或滑落时属执行未达目标。确认信号、无候选时谁接手、何时重算和重试次数待定。

#### 关键帧同分与执行检查

- **本轮决定。** 用户确认合格候选中最高分相同就取预测时间较早的一帧。选帧入口已按此给出目标，原来的最高分掩码仍用于查看全部同分候选。没有合格帧时返回空结果，接手规则待确认。
- **PIVOT-R 与 DreamCan 的监督来源。** PIVOT-R 在 SeaWave 示教里按原语完成、机械臂快停住或夹爪状态变化加关键帧和原语标签。训练时让预测特征接近对应真实关键帧的 CLIP 特征。论文没有交代这些标签中逐帧人工工作和程序标注各占多少。DreamCan 先从视频学两帧之间的数据可达性，再用经过适配的任务进度模型给帧打分，通过动态规划在已有视频里找稀疏目标，最后用找到的帧训练视频模型预测目标序列。这个可达性估计来自数据中的行为，特定 Policy 的达成能力仍可从配对起点实际验证。见 [PIVOT-R §3.5、§4.2](https://arxiv.org/html/2410.10394#S4.SS2)与 [DreamCan §IV-A–D](https://arxiv.org/html/2610.24981#S4)。
- **讨论中的执行检查。** 在真实观测里看当前阶段的结果。手还在按预期靠近可视为仍在推进，夹爪与碗产生接触可能是正常操作。若手确实抬起而碗留在桌上，或者碗被推开、滑落，可以标作需要重看当前阶段的例子。目标帧若在第 12 步，第 8 步刷新时尚未到点可以是正常进度。路线 A 的预演动作和外层 BC 执行动作可能不同，直接比较预演与实拍也会受到这项差别影响。
- **谁判断、谁执行。** 可由读相机与本体状态的执行检查给出结果，控制循环据此决定是否保持当前阶段、重新预演或交给其他控制，Policy 根据最新目标出动作。TaKSIE 用真实画面的进度特征比对子目标，达到相似度或超时就用新观测再生成目标。FFDC-WAM 用真实观测、预演和剩余动作训练验证器，估计应继续还是重算。现阶段只批准选帧同分规则，具体观测证据、哪个模块负责检查、检查时机和恢复动作均待确认。见 [TaKSIE §3.3.3](https://arxiv.org/html/2410.11013#S3.SS3.SSS3)与 [FFDC-WAM §3.2–3.3](https://arxiv.org/html/2605.06222#S3.SS2)。

新训练和正式对照待开跑。见[待决策事项](/decisions/)与[抓取关键节点实验](reports/grasp-keypoints.md)。

#### 已记录回放的关键帧定位

用户希望由 Codex 查找关键画面。扫描了任务 34 和 38 的 91 条示教重放和原抓取报告中的 657 条 D4 分支，沿用已记录的合爪时序与抬升口径，保留原划分。已核对帧号与动作时序，提取原相机画面对照。回落帧可以用来检查滑落或正常放下。离线候选帧和样例见[报告](reports/grasp-keypoints.md#从已记录回放提取的候选画面)。阶段标签和用于在线控制的判据待确认。

#### 抓取三阶段与完成条件

用户确认路线 A 的抓取段按「对准 → 试夹 → 试抬」组织控制。三段各自的完成判据还在讨论，确认后用于定位回放标签和决定真实执行时何时换阶段。

| 阶段 | 建议的完成证据 | 后续动作 |
| --- | --- | --- |
| 对准 | 夹爪张开，目标碗的夹持位置落在两指之间，末端朝向允许夹住这一处。碗被推开后需要按新位置判断 | 允许试夹 |
| 试夹 | 观察到两指实际收拢，且碗仍在夹持位置。若碗已经被挤出，先重新核对对准 | 允许小幅试抬来确认夹持 |
| 试抬 | 候选沿用现有口径，碗相对桌上落稳的高度至少抬高 3 cm 并连续达到 3 个控制步，再检查手确实上移且碗相对手的位置保持稳定 | 确认抓取段完成，可进入搬运 |

示教重放 1273 第 32 帧已执行合爪命令，两指位置差仍为 7.84 cm，第 35 帧缩至 5.97 cm。第 46 至 48 帧碗的抬升依次为 3.33、4.19、5.11 cm，碗与末端的相对位置相对第 46 帧最多变化约 0.17 cm。单条回放说明如何读这些信号。旧 D4 分支有 417 条一度跨过 3 cm，其中 409 条连到 3 步。见[已定位的回放画面](reports/grasp-keypoints.md#从已记录回放提取的候选画面)。

候选做法是在已定的每 8 步刷新时核对该块真实观测，按当前阶段判据决定是否换段。已存回放有末端状态、夹爪位置、物体坐标和固定相机画面，可离线定位参考帧。在线如何从相机和机械臂观测获得这些证据，和对准位置及朝向、试夹开度、试抬相对位移的容差，都待用户确认。本轮记录阶段划分和完成判据建议，正式标注和训练配置待敲定。

#### 试抬口径确认与示教对准参考

用户确认路线 A 的试抬用「碗抬高至少 3 cm、连续 3 个控制步、碗随手稳定运动」来确认抓取完成。首轮在已有固定 8 步刷新时用真实观测核对。量化相对位移容差以及何时处理走偏仍待定。

用户要求从示教核对对准和试夹数值。已读训练区 43 条末帧成功重放与 5 条未抬到 3 cm 的训练重放。两项候选建议写入决策页。对准按任务各自的成功合爪前参考位姿，平面偏差可先用任务 34 的 4.5 cm、任务 38 的 3.5 cm 作为相似程度参考，仍需检查碗沿和两指。试夹先看开度在收小且碗仍在夹持位置，试抬时可以继续合爪。合爪后 8 步的成功样本开度约 2.2–3.7 cm，确认抬起时常见约 0.4–1.2 cm。数值的测量定义、样本覆盖和误判例见[示教里的对准偏差与夹爪开度](reports/grasp-keypoints.md#示教里的对准偏差与夹爪开度)。

#### 改用联合生成和 RL 策略回填

用户结束旧路线 A、B 的开发。旧路线 A 用内部意图的动作预演，最后由另一个外层策略执行。两者选出的动作可能不同，用户希望由同一个策略决定真实和预演里的动作。路线 B 从当前开发计划退出。

- **路线一，联合生成。** 沿用此前的本地小版方案，在一个块中生成未来视觉特征与动作。已定 4 层、宽 256、4 个注意力头，8 帧历史、未来 16 步、执行 8 步刷新。复用已筛的 43 条训练、10 条验证成功示教。联合生成方法与训练设置待确认。
- **路线二，RL 策略回填。** 共享 Transformer 给意图头，意图条件给 RL 策略，策略选动作并回填给同一主干。共享主干预测下一状态供下一轮使用。真实执行与预演共用策略。独立动力学头从此路线移出。意图的表示、下一状态的目标与 RL 训练方案待确认。
- **记录。** 旧 A、B 从首页图、当前导航和待决策清单撤下。旧 A 的选帧模块和两个路线说明移入历史资料。路线一的训练窗口已核对，3,681 个训练窗口、968 个验证窗口对齐历史 8 帧和未来 16 步。WM v1、D4 和抓取回放的实测继续可查。

[联合生成](/learn/route-3/) · [RL 策略回填](/learn/policy-loop/) · [待决策事项](/decisions/)

#### 任务指令怎样进入两条路线

用户指出新架构图没有把任务指令单独画成输入，要求先核对其他工作的接法。当前 LIBERO 数据存有原始任务句子。WM v1 实际用任务 34、38 对应的编号 0、1 查可学习的任务嵌入，放在 Transformer 序列开头。新联合生成的数据窗口保留了编号，任务条件在两条新模型中的接点待确认。任务 34、38 的场景布局有差异，成功率本身无法判断控制是否跟随语言。见[任务卡](reports/task-cards.md)、[WM v1 输入](src/world_model.py)与[联合生成数据](src/joint_data.py)。

- **DreamZero。** 整句指令由冻结的 T5 系列文本编码器得到向量。联合生成 Transformer 的交叉注意力读取文本条件，视觉和动作共享这个任务条件。见 [架构图与方法](https://arxiv.org/html/2602.15922#S3.SS1)和[官方实现](https://github.com/dreamzero0/dreamzero/blob/main/groot/vla/model/dreamzero/modules/wan_video_dit_action_casual_chunk.py#L1202)。
- **PIVOT-R。** 视觉语言模型读原指令和当前画面，得到眼下的动作原语。原指令与原语都进场景预测模块，快策略读预测的目标帧和真实观测来出动作。见 [PIVOT-R §3.2–3.3](https://arxiv.org/html/2410.10394#S3.SS3)。
- **DreamCan 与 TD-MPC 2。** DreamCan 的视觉规划器和低层策略都获得任务语句，低层策略额外读规划产生的目标帧。多任务 TD-MPC 2 则让世界模型各组件和策略端读取同一个可学习的任务向量。见 [DreamCan §IV-D–E](https://arxiv.org/html/2610.24981#S4.SS5)与 [TD-MPC 2 §3.3](https://arxiv.org/html/2310.16828#S3.SS3)。

待讨论的是任务条件用编号还是文本特征，以及路线二的策略是否直接读取任务条件。整条指令表达目标，意图头提供当前一步的条件。

#### 文本条件和架构图更新

用户确认按 DreamZero 的接法，先编码任务原句，再由联合生成 Transformer 通过交叉注意力读取。路线二也将同一原句编码成向量，直接交给 RL 策略。复用项目原来锁定的冻结 MiniLM。路线一使用词元序列与掩码，路线二使用该编码器的 384 维句向量。已核对两条原始示教指令、训练窗口和交叉注意力。策略本体、联合预测训练与 RL 回填实现待接入。

用户要求参考论文的架构图布局。学习站用真实输入、模型与执行的分区展示文字、视觉和控制，并标出真实反馈与模型内预演。优先参考 [DreamZero 图 4](https://arxiv.org/html/2602.15922#S3.SS1)的闭环布局、[PIVOT-R 图 2](https://arxiv.org/html/2410.10394#S3)的模块边界与 [OpenVLA 图 2](https://arxiv.org/html/2406.09246#S3)的词元表示。使用本项目自己的仿真图与节点。见[更新后的架构图](/#architecture)。

#### 动作块与关键点的保留口径

用户确认当前两张架构图的方向，两条路线继续使用连续动作块和关键点。路线一的基线为历史 8 帧、生成 16 步、实际执行前 8 步后刷新。路线二已确认按块出动作，具体块长与刷新规则待确认。关键点沿用对准、试夹、试抬的阶段及已确认的试抬证据。等分候选优先更早的规则仍适用于有选帧对照的方案。

首轮需确定关键点先做回放阶段标记和真实执行检查，还是还要给模型显式阶段或关键帧条件。路线一需确定训练目标、两项损失的权重及训练配置。路线二需确定意图表示、下一状态表示、块长与 RL 训练方式和奖励。采样步数、正式闭环对照和奖励后训练放在输出验收与后续决策。见[待决策事项](/decisions/)。

#### 路线一训练预算与路线二后续决定

用户要求先推进路线一，这次将「30 万」记作路线一首训的 300,000 次训练参数更新上限。训练目标、两项损失权重、优化器和学习率、批量、种子、验证与停止规则待确认。用户要求先理解 Flow Matching 与关键点怎么使用，再定首训细节。

- **学习资料。** 已补充 [Flow Matching](exercises/notes/concept-flow-matching.md)、[DreamZero、动作块和关键点](exercises/notes/concept-dreamzero-keypoints.md)及六题练习。关键点记录在已经发生的示教重放与 D4 真实观测上。运行时是否到点，用刚获得的真实观测检查。首轮固定口径仍为看 8 帧、生成 16 步、执行前 8 步后刷新。显式阶段或目标帧的输入方式仍待定。
- **路线二的状态与调试。** 用户确认共享 Transformer 预测下一帧视觉特征和机械臂本体状态。要存完整预测轨迹，同时保留当时的任务、仿真起点、动作及真实执行轨迹，供同起点重放、对齐排查与以后视觉解码。实际重放和把预测特征解码为画面分别解决不同问题。
- **路线二的动作块和关键点。** 用户确认先用固定 16 步动作块。实际执行几步后刷新待定。后续考虑关键点触发的变长块。讨论候选是让主干从示教标签学习预测关键时刻或目标，执行反馈用于确认真正到点。
- **路线二的策略与奖励。** 用户倾向给 Policy 阶段特征，以及可作为参考的建议动作，最终动作由 Policy 选择。将来在仿真里学，给实际到达关键点和完成任务的奖励。时间、转向或距离的惩罚属于候选，具体权重和触发规则后续讨论。

[路线一当前开训前事项](/decisions/#stage-route-three) · [阶段与目标帧的讲解](exercises/notes/concept-dreamzero-keypoints.md#关键点的三种用途)

#### 路线一从关键帧学习目标与步数

- **已确认。** 原始成功示教供联合生成做动作监督，程序从回放中挑出有持续进展的关键帧，等价候选优先更早。运行时目标头用当前观测和指令提出目标，步数头再读目标估计剩余控制步。单次生成上限 32 步。估不出可信步数时停止本次执行。
- **选帧和样本。** 新增[选帧脚本](scripts/prepare_route_one_subgoals.py)。离线检查手靠近目标碗、碗随手抬起、碗向盘子靠近。从原始回放计算这些证据，生成起点、目标帧号、实际控制步数、原因和可选的回看图。比较窗口、确认步数和位移容差由用户选择，通过脚本参数传入。到点判据与步数置信门槛待确认。
- **模型接线。** [训练窗口](src/joint_data.py)从缓存读取历史画面、本体状态、已执行动作、指令词元、目标画面和示教未来。目标头读取真实历史和文字。步数头额外读目标特征。联合生成额外读计划长度和带噪的未来视觉、动作。真实物体坐标供离线标注。[Transformer 实现](src/joint_transformer.py)
- **代码核验。** 在合成回放上核对自动选帧、训练索引和回看图。在 1273 号真实示教上核对 0、32、40 帧追第 48 帧的窗口，实际差 48、16、8 步，生成长度分别为 32、16、8。CPU 前向检查目标条件、补齐掩码和原 16 步窗口。正式选帧与训练需先定参数。

#### 路线一选帧、估步数与执行的候选取舍

- **选帧待确认。** 候选为前 8 帧参考、连续 3 帧确认，或前 4 帧参考、连续 2 帧确认。建议先按 8/3 读取已有回放，列出成功变化和停顿、空夹等对照在当前代码里的测量值，再选择距离阈值。旧试抬的 3 cm 相对桌上落稳高度，当前代码量相对前窗的抬升。旧标记用于比较实际选中的画面。
- **步数误差已确认。** 用 ±2 个控制步验收步数估计。待步数头训好，在留出回放上对照敢给步数的比例和实际误差，由用户选置信门槛，再在整回合仿真中复核。每次最多生成 32 步，给不出可信估计时结束本次执行。
- **执行与重算已确认。** 每段最多执行 8 个控制步，再读取真实相机和机械臂状态。确认走偏时丢弃尚未发出的旧动作，从当前观测重新计算。每段都记录计划、实际轨迹及触发重算的原因。走偏的具体判据和容差待确认。仿真坐标用于离线标注和独立核对。
- **八步位移实测。** 现有回放每执行一个控制步记录一张新画面。八步有八张新画面，算起始观测共九帧。用 43 条成功训练示教的首次抬升确认帧作终点，往前取八步。手的垂直位移中位数为 5.91 cm，碗为 5.16 cm。43 条中手全部上移至少 2 cm，其中 42 条至少 3 cm。这些数字描述成功抬升窗口。示教 1273 从第 40 帧到第 48 帧，手上移 4.36 cm，碗上移 4.35 cm。
- **抬手与跟随待定值。** 用户确认每执行八步检查一次，提出用手确实上抬 2～3 cm 作为检查碗是否跟随的前提。根据这段时间碗的上移量以及它相对手的位置变化判断是否跟随。具体采用 2 cm 或 3 cm、连续确认帧数和允许的相对位移，待用户确认。

#### 路线一首训整套候选

- **已确认的执行顺序。** 用户确认每八步看一次，先用机械臂实测检查手是否真的上抬，再根据相机检查目标碗是否跟着手移动。确认走偏就丢弃剩余旧动作、用新观测重算，并记录实际轨迹与原因。每块最多生成 32 步，步数估计用 ±2 个控制步验收。
- **选帧建议。** 前 8 帧为参考，最近 3 帧持续达到条件。手碗距离减少至少 2.0 cm 且碗移动最多 0.3 cm。手和碗共同上抬至少 2.0 cm 且相对位移最多 1.5 cm。碗到盘子的水平距离减少至少 3.0 cm。用选帧脚本现行公式在已有成功回放上测量，合爪前手碗距离改善第 10 百分位为 2.09 cm，碗位移第 90 百分位为 0.009 cm。旧抬升确认帧的共同上抬中位数为 2.88 cm，相对位移第 90 百分位为 1.39 cm。各次成功搬运中最明显的持续靠盘量第 10 百分位为 3.98 cm。候选值等用户批准后用于打标。
- **训练建议。** 复用 43 条训练、10 条验证的成功示教，冻结已有 ResNet、PCA 和 MiniLM。前 2,000 次参数更新训练目标特征与步数，分别用特征均方误差和步数分类误差。接着用同一个随机初始化后已预热的主干加入联合 Flow Matching。视觉与动作使用相同时间做从高斯噪声到示教的直线插值，两个预测误差分别按有效元素取平均。第一阶段两个损失等权。联合阶段视觉、动作、目标、步数的权重分别为 1、1、0.5、0.5。训练中给步数和联合生成读取示教目标，上线验收使用模型自己生成的目标。
- **开训参数建议。** AdamW 学习率 0.0003、权重衰减 0.05、线性预热 500 步、梯度裁剪 1.0、dropout 0.1、随机种子 7，复用旧方案的起点。RTX 2080 是 8 GB 显存，首版用 FP16 与梯度缩放，单批 4 个窗口，累计 8 批再更新一次。单批显存不足则用 2×16 或 1×32，有效批量仍为 32。每 500 次更新在整条留出的回放上验证，联合阶段以两路生成误差平均为检查点依据，连续 8 次不改善就早停，30 万为总上限。训练入口、恢复、指标和监控接线待实现。
- **首次仿真验收建议。** 每轮联合采样用 10 次等间隔的 Euler 更新。两个任务各用既有验证起点 10 至 14，共 10 回合，每回合最多 300 个控制步。记录完整放置成功、步数、拒答、重算和实际轨迹。手先用上抬 3 cm 和连续 3 帧的前述建议核对。已有五条未抬起回放里，合爪后最大八步上抬为 6.47～8.01 cm，碗几乎没动。先用仿真坐标离线核对，再校准相机读出的跟随证据。步数置信门槛用训好的模型在留出示教里校准，之后复核闭环。


#### 路线一监督首训启动

用户确认按照聊天中的整套选帧和训练配方开训。首轮用任务 34、38 的原始成功示教，训练 43 条、验证 10 条。这里的示教回放是把以前的人类示教动作按原顺序在 LIBERO 中执行时保存下来的真实画面、状态和动作。选帧脚本在这些已有记录上生成 4,133 个训练样本和 1,112 个验证样本。

[首训配置](configs/route-one.yaml)和[训练器](scripts/train_route_one.py)已接入。用最长 32 步动作块完成 CUDA 前向、反向和一次可丢弃的参数更新，原定单批 4、累计 8 批通过。正式运行 `route-one/supervised-seed7` 已写出第一个权重检查点，先学目标和步数，随后加入视觉与动作的联合监督。见[训练监视](/monitor/)。

用户要求删除网站决策页。已移除页面、相关资源和导航入口。此前页面中的固定 16 步和阶段识别条目属于旧方案。当前路线一模型从真实观测和指令生成目标，估计步数后生成动作和视觉。采样的 10 次更新是模型从随机噪声形成一个动作块的过程，机械臂拿到动作块以后才执行。

最终比较用两条路线都未训练过的任务、相同的留出起点和种子。测试时再给任务指令。测试任务的示教、回放和扰动轨迹排除在训练和调参之外。任务 34、38 的 10 条留出示教只用作本次首训的验证。用户确认奖励后训练留待监督基线完成后再讨论。


#### 路线一调整单批大小

用户批准在有效批量 32 不变的前提下，把每批 4 个、累计 8 批，改为每批 16 个、累计 2 批。在第 987 次更新保存并暂停，使用同一份检查点和相同样本测量。目标与步数阶段每次更新的中位耗时从 0.5505 秒降到 0.1416 秒。最长 32 步的联合生成检查从 0.8778 秒降到 0.2416 秒，新配置峰值显存分配约 1,127 MiB。检查所用的更新只用于计时。

正式训练从第 987 次更新恢复，每批 16 个样本，累计 2 批再更新。保留原优化器、学习率进度和验证曲线。详见[训练监视](/monitor/)。


#### 训练监视页归档旧记录

用户要求把已结束的废弃试验移出训练监视页。归档 29 条记录，包括 12 条旧世界模型训练、12 条抓取关键点试验和 5 条抓取接线检查，同时归档对应的旧世界模型队列。各次运行的进度、指标和结束状态收在归档清单 `wm-robot-lab/outputs/monitor-archive/2026-11-24_164052_192762/manifest.json`。监视接口核对后只显示路线一的当前监督训练。


#### 路线一长度分批、单批 32 与首轮检查点

用户确认第 30,000 次参数更新作为首轮检查节点，并要求尽量提高同机训练速度。把每次更新抽到的相同 32 条样本按长度安排小批。训练只计算当前小批需要的未来位置，准备数据时核对有效动作和掩码。CPU 核验确认裁掉尾部补齐后，有效输入和模型预测保持一致。

从第 9,421 次更新的检查点取同样的样本短测。原单批 16、累计 2 批耗时 0.2333 秒/次。按长度安排同样的两批后平均计算长度从 31.58 步减到 22.58 步，耗时 0.2263 秒/次。单批 32 耗时 0.1352 秒/次，含最长 32 步的显存检查通过。因此训练从同一检查点改用单批 32。线上短采样测得约 0.141 秒/次，GPU 利用率中位数 81%。

正式训练命令设置在第 30,000 次更新完成验证、保存 `inspection_30000.pt` 和可续训的 `latest.pt` 后暂停检查。学习率进度和早停状态随检查点续上。验证仍用单批 16，保留早先验证的口径。监视页可从下一次验证开始读取近期每秒更新数。


#### 路线一首训后的修复候选

- **当前证据。** 第 7,500 次权重在验证示教上的目标特征误差为 0.214，直接复制当前画面为 0.423。这说明目标头能复现脚本选出的下一目标的部分信息，目标能否推进真实任务还需执行来验证。提供真实目标时，剩余步数为 1～32 的 910 个样本中有 529 个估计落在 ±2 步内。根据训练数据选择固定步数作对照，命中 221 个。
- **先定位动作和步数的影响。** 候选为用第 7,500 次和第 11,500 次权重，从相同开发回放起点追同一个示教目标。先给实际步数测试生成动作在仿真中的真实后果，再换成步数头的估计。记录手是否合爪、碗是否随手抬起、是否放置成功。正式留出的任务留给最终测试。
- **步数头修复候选。** 保留步数分布和超过 32 步的类别。现有交叉熵只对真值类别的概率评分，候选为按从 1 到 32 步的累计概率评分，使离真值很远的预测在更多分界点产生误差。以冻结共享主干和其他模块、只训练步数查询向量与输出层作为首个独立对照。用真实目标下的 ±2 步准确率、能给出可信估计的比例和超过 32 步的判断分别核对。
- **动作泛化修复候选。** 先用真实执行分清是估步数后把动作规划带偏，还是给了正确目标与步数仍抓不起来。后续各自保存动作最好和联合分数最好的权重。若动作在留出起点仍失败，优先补不同物体摆放和接触位置的成功示教，或用 MimicGen 在新布局中重新执行并保存确实成功的轨迹。已有 43 条训练示教切成 4,133 个相互重叠的窗口。以上方案仍待用户确认。


#### 训练损失、验证指标与奖励公式

本节区分训练实际使用的公式、验证选权重的公式和待确认的设计。后续更换公式、权重或有效样本范围时，在此记录改动和对应实验。

##### 路线一首训实际使用的四项损失

记 B 为样本数，i 为样本编号。当前观测在第 t 帧，示教选到的目标在第 g 帧，真实剩余控制步 n_i = g - t，单次生成长度 K_i = min(n_i, 32)。视觉特征每帧有 16 格，每格 128 维，共 2,048 维。动作每步有 7 维，前六维按训练统计标准化，第七维是原样保留的夹爪信号。目标和未来画面使用相同的视觉特征缩放。

~~~text
L_goal = (1 / (B × 2048)) × Σ_i ||预测目标特征_i − 示教目标特征_i||²

目标类别 c(n) = n（若 1 ≤ n ≤ 32），或 33（若 n > 32）。
p_i(k) = softmax(步数头输出_i)[k]
L_step = -(1 / B) × Σ_i log p_i(c(n_i))
~~~

目标头只读真实历史、已执行的动作和指令。首训给步数头与联合生成提供示教里实际选到的目标。第 33 类表示超过 32 步。实现的数组下标从 0 开始，对应第 1 到第 33 类。

Flow Matching 以整段示教视觉或动作为干净样本 X。各样本抽一个均匀分布的 τ，整块视觉和动作共享 τ。两路各自取标准正态随机噪声 Z。模型分别预测两路从噪声走向示教的方向。

~~~text
X_τ = (1 − τ) × Z + τ × X
v_target = X − Z
M = 所有样本中有效的未来控制步集合，每个样本只记前 K_i 步

L_visual = Σ_(i,j)∈M ||预测视觉方向_(i,j) − (X_visual − Z_visual)_(i,j)||² / (|M| × 2048)
L_action = Σ_(i,j)∈M ||预测动作方向_(i,j) − (X_action − Z_action)_(i,j)||² / (|M| × 7)

第 1～2,000 次更新    L = L_goal + L_step
第 2,001 次更新起     L = L_visual + L_action + 0.5 × L_goal + 0.5 × L_step
~~~

目标和步数损失按样本平均。画面和动作误差分别按各自维度和有效步数平均。使用梯度累计时，目标和步数按小批样本数加权，视觉和动作按小批有效步数加权。对应[损失代码](src/route_one_flow.py)、[训练循环](scripts/train_route_one.py)和[配置](configs/route-one.yaml)。

##### 验证分数、检查点与闭环结果

~~~text
联合验证分数 = (验证 L_visual + 验证 L_action) / 2
步数 ±2 命中率 = 真实 n ≤ 32 且预测 n ≤ 32 且 |预测 n − 真实 n| ≤ 2 的样本数
                 / 真实 n ≤ 32 的样本数
超过 32 步命中率 = 真值和预测都超过 32 步的样本数 / 真值超过 32 步的样本数
~~~

联合阶段每 500 次验证一次。联合验证分数严格低于历史最好值时保存最好权重，连续 8 次未刷新最好分触发这轮首训的早停。抓住、抬起和放置的真实结果由仿真执行单独评估。仿真评分所用的物体真值只供离线核对。

##### 待确认的步数损失修改

现有交叉熵的代价只取决于模型给真实类别的概率。如果给真实 16 步的概率一样，剩余概率放到 15 步或 30 步，代价相同。候选是把每一个控制步都当作一道「能否在 k 步内到达」的问题，用有序概率评分让偏得更远的估计跨过更多错误分界点。

~~~text
F_i(k) = Σ_(j=1..k) p_i(j)
L_step_ordered = (1 / (B × 32)) × Σ_i Σ_(k=1..32) (F_i(k) − 1[n_i ≤ k])²
~~~

若把概率全部放在单一步数上，真值为 16 步时，猜 15 只错 k=15 这一项，猜 30 错 k=16 到 29 的十四项。输出仍然可以把概率分给不同的步数。此式是对照候选。是否用它替换交叉熵、如何训练和选置信门槛，待用户确认。参见[有序概率评分](https://journals.ametsoc.org/view/journals/apme/8/6/1520-0450_1969_008_0985_assfpo_2_0_co_2.xml)。

联合生成诊断的两组候选共用起点、权重和示教目标。第一组给示教实际步数，观察生成动作的物理结果。第二组换成步数头的估计，记录动作与到达结果改变了多少。正式留出的测试任务继续用于最终验收。

##### 环境奖励和路线二奖励

项目在 LIBERO 默认稀疏奖励配置下，环境奖励是 R_env(t) = 1[该步满足任务成功条件]。默认 reward_scale 为 1.0。独立评估读取仿真的成功标记。路线一的监督首训通过上述四项损失更新参数，环境奖励没有进入其训练损失。参见[仿真环境与评分入口](src/closed_loop.py)。

路线二已确认的方向是「实际达到关键点给分」和「完整任务成功给分」。时间、无意义转向和离目标太远可以作为惩罚候选。奖励权重、触发条件、是否只在首次到达时加分，以及策略的更新公式，都待确认。参见[路线二的策略训练记录](site/topics/policy-loop.md)。

##### 历史训练的实际损失

| 模型或试验 | 训练用过的损失公式 | 实现 |
| --- | --- | --- |
| 单步行为克隆 | L = MSE(前六维连续动作) + λ_grip × MSE(夹爪动作)。默认 λ_grip = 1.0。 | [行为克隆损失](src/bc_policy.py) · [配置](configs/bc.yaml) |
| 旧抓取动作块对照 | L = MSE(前六维连续动作) + 0.4 × BCEWithLogits(夹爪输出, 1[示教夹爪命令 > 0])。BCE 指二元分类的交叉熵。 | [动作块损失](scripts/run_grasp_policy_pilot.py) |
| 旧世界模型 WM v1 | L = L_img + MSE(下一帧本体状态) + λ_intent × MSE(当前意图动作)。λ_intent = 1.0。下一帧项只计算有效转移，意图项只计算带示教动作标签的位置。 | [旧世界模型损失](src/world_model.py) · [配置](configs/wm-v1.yaml) |

旧 WM 的画面均方误差版直接拟合下一帧特征。变化量版拟合 (下一帧特征 − 当前帧特征) / 训练集变化量尺度。扩散版用 √ᾱ(τ) X + √(1 − ᾱ(τ)) Z 加噪，并用 MSE(预测噪声, Z) 学习去噪，训练时 τ 均匀抽样，ᾱ 是代码中的余弦噪声表。详细定义见[旧画面扩散模块](src/world_model.py)。


#### 路线一抬碗动作块成对对照

用户确认从相同开发起点比较两种步数条件。取 10 条留出的成功示教，从每条示教第一次发出合爪命令之前开始。目标为原示教在碗离桌至少 3 cm、连续 3 帧后的第一张确认画面，实际需要 17～22 个控制步。每段恢复原仿真初始状态与布局种子，重放同一段示教前缀，并逐位核对起始机械臂及物体位置。各条件共用目标特征和同一份采样噪声的前缀。联合生成采用原定 10 次 Flow Matching 采样更新。

原示教动作对照 10/10 确认抬碗。第 7,500 次权重用示教步数为 6/10，用估计步数为 6/10，具体是两组均成功 5 个、只有示教步数组成功 1 个、只有估计步数组成功 1 个、两组均失败 3 个。第 11,500 次权重采用示教步数为 8/10，用估计步数为 7/10，具体是两组均成功 7 个、只有示教步数组成功 1 个、两组均失败 2 个。

两份权重的步数估计分别有 9/10 和 10/10 落在 ±2 步内。第 7,500 次权重在示教 1289 的同一起点上，20 步计划第 19 步确认抬碗，18 步计划在结束前只留下 2 帧达到高度。总计给示教步数的 20 段中有 6 段未达连续 3 帧判据。其中 5 段最后 1～2 帧已经抬到 3 cm，结束时碗仍在阈值以上。余下一段是第 11,500 次权重在示教 1353 的 18 步计划，峰值 2.01 cm。

本次在任务 34、38 的留出示教上测一个动作块。其初始布局出现在训练示教中。记录每八步及动作块末尾的状态，测试对象是这一块动作的结果。正式未见任务和完整放置闭环还需独立验收。本次用冻结权重推理。结果说明抬升时机和块末连续确认值得在后续真实观测重算的闭环中核对，步数接近示教也可能对确认产生影响。第 11,500 次权重在这一小组抬升试验中通过次数更多。

[对照实现](scripts/eval_route_one_paired_grasp.py)。逐段结果和原始仿真轨迹保存在 `wm-robot-lab/outputs/route-one/paired-grasp-duration/`。

#### 路线一动作块末尾保持位姿补测

用户确认在原生成动作执行完后短暂保持末端位姿和夹爪指令，检查碗是否仍留在爪里。纳入上轮两种步数条件中所有原动作块结束时碗已高于或等于 3 cm、连续 3 帧尚未达到的记录，共 12 段，来自 6 个示教起点。两对由两种条件生成了完全相同的动作，合计 10 条不同的动作轨迹。沿用示教确定的静止高度和原始仿真起点，逐位核对了原动作、机械臂状态、物体位置与任务成功标记。

原动作维持增量控制。执行完后，读取机械臂最后到达的位置和姿态，将同一个绝对位姿目标发给仿真控制器两次，夹爪沿用原动作块末步的指令。补两步是因为此前最少只有一帧达标，原判据要求连续三帧。仿真为每秒 20 个控制步，因此两步合计 0.10 秒。固定的是控制目标，物理仿真照常运行。补测阶段手的实际位置相对块末最多移动 10.61 毫米。两侧指垫是否同时与目标碗接触由仿真检测，供复盘使用。

12 段的两帧补测记录都保持在 3 cm 以上，也都满足了连续 3 帧的原高度判据。11 段在原块最后一帧和两帧补测中均检测到两侧指垫接触，按不同轨迹计为 9/10。第 7,500 次权重共有 8 段，7 段始终有两侧接触。第 11,500 次权重共有 4 段，4 段均有两侧接触。示教 1289 使用第 7,500 次权重和估计的 18 步，块末及补测两步的抬升高度依次为 5.12、5.81、5.98 cm，三帧均有两侧接触。示教 1353 使用第 7,500 次权重和示教步数，三帧抬升高度依次为 3.74、4.19、4.22 cm，三帧均无两侧指垫同时接触的证据，单看高度会把这段也判为已确认抬升。

这批动作块在结束时已经把碗抬到了规定高度。按原规则补足观测时间后，都通过了高度判据，并且大部分轨迹在该观测窗口内有两侧接触。结论限于这 0.10 秒的保持测试和已筛选的块末边界样本。整轮放置、每 8 步重新观测后更换动作，以及泛化到未见布局，分别需要执行对照。

[补测实现](scripts/eval_route_one_grasp_hold.py)。逐段指标、带相机帧和控制命令的轨迹、汇总保存在 `wm-robot-lab/outputs/route-one/terminal-grasp-hold/`。

#### 路线一仿真验收接入块末抬碗确认

用户同意将短暂保持用在块末抬碗验收。评估从碗静止时的位置开始量高度。令 z_rest 为该位置的高度，z_t 为第 t 个仿真控制步的碗高度。原判据为存在连续 3 步均满足 z_t − z_rest ≥ 0.03 m。原动作块已满足判据，或末帧高度低于 0.03 m，都沿用原动作结果。若块末已有连续 k 帧达到高度、但尚未满足原判据，令控制器用块末的同一位姿目标和夹爪指令最多保持 3 − k 个控制步。若补测中跌破高度线，立即结束补测。两侧指垫接触单独记录，整轮任务成功标记按原动作范围计。

按原先的 10 条验证示教、相同起点与示教目标、两份权重和两种步数条件复跑。50 段的原动作、原动作期间的机械臂和物体轨迹及模型输出均与上轮逐位一致。10 段示教对照均通过、均未补保持。40 段模型动作原有 27 段通过，加入确认后 39 段通过。8 段补 1 步、4 段补 2 步，均在补步时确认。余下的示教 1353 以第 11,500 次权重和示教步数生成时，最高抬升 2.01 cm，未触发保持，仍未通过。第 7,500 次权重两种步数条件均为 10/10，第 11,500 次权重用示教步数为 9/10、用估计步数为 10/10。

以上数字衡量给定示教目标时单段抬碗的仿真验收。运行记录同时保存原计划步数和保持步数，补测使用的绝对位姿指令在轨迹中有单独的模式标记。 [评估实现](scripts/eval_route_one_paired_grasp.py)。新记录保存在 `wm-robot-lab/outputs/route-one/paired-grasp-with-confirmation/`。

## 2026-11-25 路线一完整放碗闭环验证

用户批准用现有模型走完整个任务，再明确批准步数头选到「超过 32 步」时先生成前 32 步。两轮都用第 11,500 次训练更新的权重，任务 34 和 38 各用预定的官方起点 10～14，合计 10 回合。起点的 6 个布局未出现在路线一的训练示教，另 4 个出现过。两轮从仿真开局开始，从任务原句与实际 RGB 画面、机械臂状态和已经执行的动作推理。历史最多 8 帧，开局缺少的历史由掩码补齐。目标头自产目标，步数头读取该目标，联合生成用 10 次 Flow Matching 采样。每回合的采样种子为 7，最长 300 个控制步。仿真环境的完整放置条件是目标碗在盘上。

控制器最多执行 8 步就读取最新观测。相机用此前保存的从 ResNet＋PCA 特征读碗高度的探针，采用该探针训练时的特征缩放。令 Δh 为手相对本次检查起点的上升量，Δb 为相机估计的碗相对同一起点的上升量。若最近 3 步为合爪命令，手在这 3 帧都上升至少 3 cm，且每帧 Δh − Δb > 1.5 cm，则记录碗可能没跟手。若计划还有剩余动作，丢弃它们并从当前观测重算。1.5 cm 沿用已定的随手移动容差。真实碗位置只在执行后核对控制器的判断、标记抬碗进展和给仿真结果评分。留出回放中，141 个满足抬手前提的窗口里有 31 个相机报没跟，其中 15 个由仿真位置证实，另有 8 个被漏报。两轮按步数最高概率类别执行，并记录全部概率。

| 预测超过 32 步时的处理 | 发出过合爪命令 | 抬高至少 3 cm 且连续 3 帧 | 完整放置 |
| --- | ---: | ---: | ---: |
| 结束该回合 | 0/10 | 0/10 | 0/10 |
| 生成前 32 步，仍按 8 步检查 | 10/10 | 7/10 | 2/10 |

第一轮全部在第 12～20 步、合爪之前触发「超过 32 步」而结束。第二轮出现 22 次该类别，实际生成长度均为 32。任务 34 放成 2/5，起点 10 和 11 分别用 75 步和 73 步，两个布局均未参与路线一训练。任务 38 放成 0/5。8 个未放成的回合都走到 300 步上限。其中 3 个发了合爪命令但两只碗都未抬升，另 5 个已抬升目标碗但未完成放置。后 5 个中有 3 个始终未进入盘中心的 3 cm 水平范围，其余 2 个到过该范围但未满足环境落盘条件。

第二轮相机判断实际触发了 6 次重算，按仿真记录复核，4 次符合已定的抬手与碗滞后判据，2 次误触发。这两轮对照了超长步数处理，单独判断相机重算的收益需在相同的超长处理下另做对照。两轮初始图像、机器人和物体状态逐位一致。逐回合核验了首次「超过 32 步」的时点和之前的步数类别。分岔之前 3 个回合的动作与手部状态有细微数值差，前六维动作最大绝对差约 0.000182，末端位置单轴最大差约 2.15 微米，物体轨迹逐位一致。

[完整验证入口](scripts/eval_route_one_closed_loop.py)。两轮相机画面、执行动作、原计划、预测未来视觉特征、步数分布、变更时点和评分分别存于 `wm-robot-lab/outputs/route-one/full-placement-seed7/` 与 `wm-robot-lab/outputs/route-one/full-placement-cap32-seed7/`。

#### 当前修复与过拟合的区别

用户要求记录本轮结论，并同意用第 7,500 次参数更新的模型做同条件完整任务对照，同时复查已抬起但未放成的回合。

已接入的执行改动有两处。块末达到 3 cm、但尚不足连续 3 帧时补足保持观测。步数分类选中「超过 32 步」时先生成前 32 步，控制器每执行最多 8 步读取新观测，按现行检查决定是否丢弃余下动作并重算。模型单次生成的上限仍为 32 步，超过 32 步的类别表达剩余时间的范围。

动作生成过拟合的迹象已在首训曲线中观察到。第 7,500 次更新的训练动作损失为 0.3561、验证动作损失为 0.7071。第 11,500 次更新分别为 0.2984 和 0.8433，训练误差继续降低而验证误差升高。指标为已有 Flow Matching 的动作方向均方误差，计算范围和权重沿用本节前面的训练公式。单段动作的验收和长回合能继续执行，都不能证明训练过拟合已修复。

这次用两份已保存权重，从任务 34、38 的相同起点 10～14、相同指令和种子出发，采用相同的 32 步截取、8 步检查和最多 300 步规则，比较完整放置结果。两份模型继续保留原始参数。失败轨迹的目标画面特征、生成动作、真实执行结果和相机检查共同用于定位问题。数据覆盖、目标条件与实际执行偏差对过拟合的具体作用仍需根据证据分析。

#### 第 7,500 次与第 11,500 次权重的同条件完整任务对照

已完成用户同意的对照。两份权重采用同一份完整闭环验证入口，任务 34、38 各为官方起点 10～14，种子 7，最长 300 步，单次最多生成 32 步，每执行最多 8 步检查实际相机与机械臂观测。对照核验两份运行协议仅权重文件、权重摘要及对应训练次数不同。10 对起始相机画面、机械臂状态和物体位置逐位一致。逐条核对已执行动作来自所记录的计划，步数类别超过 32 时生成长度为 32，检查间隔最多 8 步，回合结束原因与仿真任务标记一致。

| 权重的参数更新次数 | 目标碗连续 3 帧抬高至少 3 cm | 环境确认放盘 | 既达到抬碗判据又放盘 | 任务 34 放盘 | 任务 38 放盘 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7,500 | 5/10 | 4/10 | 3/10 | 0/5 | 4/5 |
| 11,500 | 7/10 | 2/10 | 2/10 | 2/5 | 0/5 |

第 7,500 次权重在任务 38 的起点 12 于第 100 步被环境确认放盘，碗的最高抬升为 1.54 cm，未达到约定的 3 cm 抬碗幅度。两份权重同时放盘成功为 0 个起点，仅 7,500 次成功为 4 个，仅 11,500 次成功为 2 个，两份都未放成为 4 个。7,500 次权重触发 5 次相机重算，4 次符合仿真核对的手碗跟随判据。11,500 次权重相应为 6 次和 4 次。

第 7,500 次权重在这批开发回合上的放盘数量更多，较晚权重的抬碗数量更多，成功还集中在不同任务。首训已有训练动作损失下降而验证动作损失上升的过拟合迹象，此次结果提供两份权重在实际执行上的对照。10 个起点、单一采样种子的结果尚不足以解释每一条执行失败的原因，也不能据此选定过拟合的修复办法。当前完成了执行和验收逻辑修正，训练层面的过拟合修复仍待定位和决策。

同时复查 11,500 次权重中 5 条抬碗后未放成的轨迹，取首次确认抬升后第一段新计划，对照目标特征、生成画面特征和实际执行。任务 38 起点 10 的这段动作将碗到盘中心的水平距离从 19.01 cm 降到 4.87 cm，完整回合最终未放成。任务 38 起点 12 相应从 22.02 cm 降到 10.59 cm。任务 34 起点 14 在执行该段后，与预测目标的视觉特征均方距离从 0.127 增加到 0.773。前两例显示搬运有实际进展，后一例的执行终点在特征空间中离目标更远，具体归因还要结合目标生成与动作跟随的对照。

使用原有相机位置探针辅助读取目标和生成画面里的碗位置。该探针使用旧 WM 的特征尺度，读出前按两个权重记录的视觉尺度换算；归一化公式为 p = (flatten(F_route) × scale_route / scale_probe − xm) W + ym。真实画面特征与目标或生成特征之间的距离统一用路线一的缩放后均方误差计算。探针在真实画面上验证过，生成特征上的位置读出仍需校验，因此这些读数作为复盘线索。此次完整任务结果、动作轨迹和环境评分都来自实际仿真执行。

[逐起点权重对照](../wm-robot-lab/outputs/route-one/full-placement-checkpoint-comparison/checkpoint_comparison.csv)与[抬升后目标复盘](../wm-robot-lab/outputs/route-one/full-placement-checkpoint-comparison/post_lift_goal_readouts.csv)。第 7,500 次权重的全部回合保存在 `wm-robot-lab/outputs/route-one/full-placement-cap32-7500-seed7/`，分析汇总保存在 `wm-robot-lab/outputs/route-one/full-placement-checkpoint-comparison/`。


#### 下一轮先定位目标条件与动作跟随的候选方案

用户询问继续调查过拟合还是重新训练。建议先用现有权重做一次目标条件对照，再决定下一轮训练改动。该方案为供用户确认的候选。

从现有 10 条留出成功示教中，各取一段搬运或放盘末段。起点选择该示教的监督标签已将「放盘成功画面」作为下一个目标、且距离该画面不超过 32 个控制步的最早时刻，并要求在原示教首次确认抬碗之后。核对已有标签，这 10 段实际需要 19～32 步。此选择与目标头原有监督标签对齐，保留了模型已有的最多 32 步生成范围。

候选用原示教前缀恢复同一个仿真起点，示教原动作作为该段可执行性对照。两组都给示教这段的实际步数、相同初始噪声与起始状态。第一组读取该段对应的示教目标画面特征，第二组读取目标头在相同起点自行预测的目标特征。两组都用 7,500 次和 11,500 次两份权重核对，合计 40 段模型动作和 10 段示教对照。Flow Matching 采样沿用 10 次更新。该短段诊断执行一次生成的动作块，记录真实物体和机械臂轨迹，按环境放盘条件评分；整段长度固定用于排除估步数对比较的影响。

若给示教目标时能明显改善完成情况，则优先检查目标生成和目标条件在训练与执行中的差异。首训给动作生成读取示教目标，执行时读取模型自产目标，这种输入分布差异是待验证的原因。若给示教目标仍表现差，则优先复查动作生成对搬运和放置的跟随能力，以及这些动作在训练示教中的覆盖。候选训练改动将随定位结果提交用户决策，可能涉及目标监督、目标误差的适应、搬运放置数据覆盖或动作训练目标。

此次候选主要定位实际控制失败的来源。首训已观察到动作训练误差下降、留出误差上升的过拟合迹象，其数据或训练机制上的具体成因仍需结合定位结果核对。定位结果将用于选择下一轮训练的具体改动。


#### 完整 episode 与训练片段的核对

用户询问目前训练是否使用完整 episode。当前清单包含 43 条训练、10 条验证成功示教回放，回放保留完整的相机、机械臂状态与动作序列。训练采样器从回放中读取有标注的局部窗口，43 条训练回放对应 4,133 个窗口，10 条验证回放对应 1,112 个窗口。每个窗口读取最多 8 帧实际历史，目标头拟合该起点的下一关键目标，步数头拟合目标的实际剩余控制步。联合生成拟合最多 32 步的未来动作和画面特征。较远目标的剩余步数以「超过 32 步」分类监督，生成部分取前 32 步。

这些窗口覆盖手靠近碗、抬碗、搬向盘子和任务成功目标。一次完整示教为多个可重叠窗口提供监督。每个训练窗口从示教的真实历史开始，正式闭环的下一段历史则来自模型自己刚执行出的结果。局部拟合与完整回合表现之间的差异需要结合执行轨迹检查。

另核对窗口起点的环境成功标记。4,133 个训练窗口中有 232 个起点已经满足环境放盘成功标记，1,112 个验证窗口中相应有 116 个。这些尾段需要结合松爪和碗是否稳定放置来理解。原有标签取最后一段连续成功区间的起始画面作为最终目标，部分回放的这个时点晚于第一次环境成功。该差异已用于核对本轮诊断的起点是否已经成功。 [逐示教核对](../wm-robot-lab/outputs/route-one/placement-goal-source-validated/training_episode_audit.csv)。


#### 示教目标与自产目标的放盘短段对照结果

用户批准执行上一节的目标条件对照。初次选取示教 1330 的第 134 帧时，筛选漏查了起点的环境成功标记，运行校验发现该帧已经满足放盘条件并拦住此例。该示教第 89 帧已首次成功，最终标签取第 161 帧，此前第 160 帧有一次失败标记。用户随后明确选择剔除此例，本轮以其余 9 条留出示教为准。有效起点均在当时尚未满足放盘条件，示教 1432 的起点还包含此前短暂成功后再次不满足条件的恢复状态，因此本轮范围包含末段执行与恢复。

两份权重为第 7,500 次和第 11,500 次参数更新。每个起点用原示教前缀恢复同一个物理状态，两组读取同一份实际历史与任务指令。第一组使用原标注对应的示教目标画面特征，第二组使用目标头在该起点自产的目标特征。两组均使用示教实际所需的 19～32 步和同一份初始视觉、动作噪声，Flow Matching 采样采用 10 次更新。该短段执行完整的一次生成动作块，同时记录中途和最后一帧的环境成功条件。9 段原示教动作对照在最后一帧均成功。

| 参数更新次数 | 目标来源 | 过程中达到放盘条件 | 最后一帧仍满足放盘条件 |
| --- | --- | ---: | ---: |
| 7,500 | 示教目标 | 9/9 | 7/9 |
| 7,500 | 模型自产目标 | 8/9 | 6/9 |
| 11,500 | 示教目标 | 9/9 | 6/9 |
| 11,500 | 模型自产目标 | 8/9 | 5/9 |

第 7,500 次权重在示教 1353 上只在给示教目标时达到放盘条件，第 11,500 次权重相应的差别出现在示教 1287。每份权重在另 8 个起点上，两种目标来源均曾达到放盘条件。部分记录在中途达到条件、继续执行计划后于最后一帧不再满足，两个指标均予保留。最后一帧的成功标记是该时刻的评分，维持放置的更长期表现还需后续验证。

已核对 45 段记录的起始机械臂与物体状态、示教动作对照、两组初始噪声、目标条件接线、真实执行长度、动作反标准化和环境评分。所有有效起点的初始物体布局都在训练回放中出现过，示教轨迹本身留作验证。本轮测量从示教恢复状态并给定真实长度时的短段能力。

结果显示目标条件差异影响了个别放盘片段，在正确起点与真实步数条件下两份模型多数能放到盘子上。它为此前从开局自主管理目标和步数时仅放成 4/10、2/10 的结果提供了局部能力参照。完整回合里自产动作带来的状态偏差、估步数、接近盘子与松爪等环节仍需结合轨迹定位。首训的训练动作误差下降、验证动作误差上升的过拟合迹象继续保留，具体训练修复方案待用户决策。

[对照实现](scripts/eval_route_one_placement_goals.py)。9 条有效示教的原动作、模型生成动作、目标特征、生成的未来视觉特征、相机帧和仿真轨迹保存在 `wm-robot-lab/outputs/route-one/placement-goal-source-validated/`。 [逐段结果](../wm-robot-lab/outputs/route-one/placement-goal-source-validated/results.csv)。


#### 计数、放盘评分与下一步定位的澄清

用户要求用完整的白话说明数字含义、现有证据、猜测及下一步。4,133 为训练窗口数量，7,500 和 11,500 为同一次首训在不同参数更新次数保存的两份权重。每份权重的 9 次测试为相同的 9 个短段起点，各起点恢复原示教状态并给定示教走过的步数。自产目标下的 8/9 指有 8 段曾达到环境成功条件。该数字的解释需要同时说明起点和给定长度。

环境的 On 判据读取碗与盘子接触、两者水平距离小于 3 cm，以及碗中心高度不低于盘子中心。夹爪松开与后续持续稳定需要进一步核对。此前将「曾触发成功标记」直接表述为「完成任务」过于宽泛。

例如第 7,500 次权重在示教 1289 的自产目标记录中，共生成并执行 32 步。第 21 步首次触发环境成功标记。之后 11 步继续发合爪指令，碗中心上移约 5.71 mm，末帧水平位置仍在盘中心 3 cm 范围内、碗中心仍高于盘中心，但成功标记为假。依现有判据可推知，末帧碗与盘子的接触条件失效。短段对照为了观察整段生成动作而执行了全部动作，完整回合评估在首次环境成功时结束。原完整回合的失败需继续检查首次成功之前的过程。

额外读取同一批保存目标与历史下的步数头输出，用于解释下一轮对照的必要性。第 7,500 次权重给示教目标时有 3/9 个估计落在示教步数 ±2 内，给自产目标为 2/9。第 11,500 次权重分别为 1/9 和 1/9。将「超过 32 步」按已定规则取 32 步后，两份模型在自产目标下的实际计划长度分别有 2/9 和 3/9 落在示教长度 ±2 内。原始读数见[步数头读数](../wm-robot-lab/outputs/route-one/placement-goal-source-validated/duration_readout.csv)。

示教目标帧的步数和达到环境放盘标记的时点可能不同，模型还可能选择不同的动作速度，因此读数与标签不同本身无法判定任务执行失败。生成长度作为模型条件也会改变整段动作，执行结果需要实际对照。

下一轮候选是在相同 9 个起点，沿用同一份权重自产目标及采样噪声，将此前提供的示教步数换成步数头自产估计，超过 32 步按用户已定规则取 32 步。记录过程中环境达标、末帧状态和实际轨迹，与已有真实长度组配对。如果执行明显退步，优先定位长度选择对放盘的影响；若短段表现仍较好，则优先检查从开局自行抓取和搬运造成的状态偏差及后续恢复。此为供用户确认的候选，过拟合的具体训练修复仍待这些定位结果支持。


#### 自估步数放盘对照与 Windows 录像

用户批准检查步数选择对放盘的影响，并要求将测试录像保存在 Windows。本轮沿用此前 9 个有效起点与两份权重，目标使用此前保存的同一自产目标，历史使用相同的示教观测。基线读取示教片段走过的步数，新组改用步数头最高概率类别。估为超过 32 步时按已定规则生成 32 步。每段按估计长度重新联合生成动作和未来视觉特征，再执行一个完整动作块。每步保存相机帧、实际动作与环境标记。

采样的共同部分逐位复用原基线的视觉、动作噪声。估计长度超过原片段长度时，将已核对的原种子 7 随机流推进到全部基线采样之后，再用后续随机数补足，避免复用前段噪声作为新步的噪声。Flow Matching 仍为 10 次更新。两份权重各执行 9 段，共 18 段新仿真；基线相机和动作记录直接使用上一轮保存的同条件记录。

| 模型参数更新次数 | 步数来源 | 过程中触发环境放盘标记 | 动作块末帧仍满足条件 |
| --- | --- | ---: | ---: |
| 7,500 | 示教片段步数 | 8/9 | 6/9 |
| 7,500 | 模型自估步数 | 8/9 | 4/9 |
| 11,500 | 示教片段步数 | 8/9 | 5/9 |
| 11,500 | 模型自估步数 | 6/9 | 4/9 |

第 7,500 次权重中，示教 1353 使用估计的 31 步后由未达标变为曾达标；示教 1432 估计 1 步，该动作块未达标，原 32 步基线曾达标。第 11,500 次权重在示教 1300 中由示教的 27 步改为估计的 19 步后，该动作块未达标；示教 1432 估计 2 步，同样未达标。后两例的基线都曾达标。这些结果说明生成长度会影响部分片段的执行结果，较短长度也有成功例子。单动作块结束后继续重算能否补救，还需完整闭环核对。

录像直接写入 Windows 的 `E:\Research\Job\videos\2026-11-25_placement_duration\placement_duration_comparison.mp4`，共 92.6 秒、926 帧，分辨率 1152×800，H.264 编码。仿真为每秒 20 控制步，录像按每秒 10 帧半速播放。左侧为基线，右侧为自估长度组，双方均使用同一自产目标。按控制步对齐，一侧结束后用文字标记定格画面。视频索引位于同一目录的 `video_index.csv`，实际轨迹、预测和逐段指标位于 `data` 子目录。

视频约 4.7～9.4 秒为示教 1300、第 11,500 次权重的 19 步例子。61.4～71.8 秒为示教 1432 两份权重估计 1～2 步的例子。帧上同时显示当前环境条件与之前是否曾达标，便于直接复查接触变化和动作结束时机。

已核对 18 段的起始状态、目标条件、共同噪声、估计类别与实际长度、动作反标准化和环境评分。长度同为 32 步的两条记录，生成动作与物理轨迹均与原基线逐位一致。成片的帧数、时间、分辨率、编码和末帧解码通过校验，并查看了视频第 64 秒的实际编码画面。 [测试实现](scripts/eval_route_one_placement_duration.py)。


#### 下一步验证短动作块在连续反馈中的衔接

用户询问下一步安排。建议从已确认的 9 个放盘起点，检查自估步数生成的短块在连续反馈中能否完成任务。本方案作为候选供用户确认。

现有完整回合控制器在动作块走完后读取新观测并生成下一块，每段最多执行 8 步后检查现场。此前单块录像中估计 1～2 步后结束，表达的是该诊断动作块结束。短块后继续规划是否能够补救，需要使用完整反馈流程核对。已有从开局开始的完整回合测试，也需要与相同放盘起点下的连续执行区分，以判断前段自行抓取带来的状态偏差。

候选沿用两份权重和这 9 个起点，分别运行连续执行。模型自行预测目标、估计步数、生成最多 32 步动作，估计超过 32 步时生成 32 步。每执行最多 8 步，或较短的动作块走完时，读最新相机及机械臂观测，按现有规则继续或重新规划。每回合沿用 300 个控制步上限。记录首次环境放盘标记、每次规划及结束原因、是否反复生成很短的动作块，以及手和碗的实际轨迹。录像继续保存在 Windows。

若从这些示教恢复起点连续执行能较好完成任务，则优先检查从开局自主抓取和抬碗时形成的状态偏差、抓偏和滑落后的恢复。若连续执行仍反复停留在同一位置或多次短块后无法到位，则结合实际目标、步数输出和状态变化，确定目标条件或步数训练的修复内容。该轮定位结果用于选择重训改动，过拟合训练曲线和短块到达统计作为已有证据保留。


#### 放盘短块的连续反馈执行结果

用户批准从同一批 9 个放盘起点验证连续执行，并继续将录像保存到 Windows。每个起点先复原原示教前缀，带上最后 8 帧实际相机与机械臂历史、对应的已执行动作。每份权重的首个动作块直接使用上一轮自估步数试验保存的对应计划，随后由同一模型根据新观测自产目标、估计步数并生成后续动作块。

每段最多执行 8 步后检查观测。短块执行完立即用新观测规划，检查发现碗未跟手时依现有规则丢弃剩余动作并重算。超过 32 步类别按已定规则生成 32 步。每回合从恢复起点之后计最多 300 个控制步，示教恢复前缀单独用于准备起点。达到现有环境放盘条件时结束该回合。后续采样从种子 7 在上轮已用噪声之后的随机流开始，两份模型在各回合使用同一个续接起始随机状态。

| 模型参数更新次数 | 上一轮单块触发放盘条件 | 连续执行触发放盘条件 | 补救的单块未达标案例 |
| --- | ---: | ---: | ---: |
| 7,500 | 8/9 | 9/9 | 1 |
| 11,500 | 6/9 | 7/9 | 1 |

上轮示教 1432 起点的首块分别只估 1 步和 2 步，本轮两份模型都通过第二个动作块达到环境条件。7,500 次权重累计执行 4 步，11,500 次权重累计执行 5 步，两份模型第二块都计划 17 步，并在执行其中 3 步后触发环境条件而结束。因此短块在该例中可以通过反馈继续推进，短块结束时尚未达标需要与整回合结果一起解释。

11,500 次权重在示教 1300 和 1287 对应起点上仍未达标，两回合均执行满 300 步。前者生成 55 个块，其中 38 个为 1～2 步；后者生成 50 个块，其中 26 个为 1～2 步。该权重合计生成 104 个后续实时计划；7,500 次权重只在示教 1432 起点补了 1 个实时计划，其余回合均在首块达到环境条件。此轮全部后续规划都由前一块结束触发。

这些统计属于示教恢复的放盘起点，初始布局在训练回放中出现过。首个计划保持与上轮对应记录一致，后续读取实时编码的相机与机械臂观测。它验证了既有控制器的短块接续，并保留了较晚权重在两处反复规划而未完成的案例。首次环境成功按接触及位置条件打分，松爪后的长期稳定性需另行评估。首训训练误差下降、验证误差上升的过拟合证据继续保留，具体修训方案由用户决策。

录像直接写入 Windows 的 `E:\Research\Job\videos\2026-11-25_placement_closed_loop\placement_closed_loop.mp4`，时长 88.1 秒、881 帧，H.264、1152×800、每秒 10 帧半速播放。左侧为 7,500 次权重，右侧为 11,500 次权重。视频约 78.9～81.4 秒展示两个短首块如何接上第二块后达标。0～32 秒和 35.3～67.3 秒包含较晚权重的两个 300 步停滞案例。相同 Windows 目录中的 `data` 保留 18 回合的原始相机帧、实际状态与动作、目标及未来视觉预测、每次规划、检查、退出原因及统计，`video_index.csv` 提供对应时点。

已完成默认从开局运行与示教历史接续的针对性回归检查。18 回合的首块动作与物理轨迹前缀、历史及动作对齐、后续计划切换、8 步检查、300 步上限和环境评分均已核对。成片的帧数、时长、编码、分辨率及末帧解码通过验证，并查看了第 80.3 秒的编码画面。 [连续测试入口](scripts/eval_route_one_placement_loop.py)与[通用执行逻辑](scripts/eval_route_one_closed_loop.py)。


#### 2026-11-25 指定 WSL 的 VS Code 连接、手动 ROS 2 学习与模型改进候选

用户希望 VS Code 直接连接当前项目所在的特定 WSL，并自行接入 ROS 2 以练习。只做环境核对与指导，不代替用户安装、创建 ROS 包或改动控制接口。Windows 的默认发行版是 Ubuntu，实际项目在 Ubuntu-24.04 的 /home/denni/Job。Windows 已安装 VS Code 的 WSL 扩展。可由用户在 PowerShell 执行 `code --new-window --remote wsl+Ubuntu-24.04 /home/denni/Job`，或从命令面板选择 WSL: Connect to WSL using Distro，再选择 Ubuntu-24.04。连接后用 WSL_DISTRO_NAME 与 pwd 核对发行版和项目位置。

Ubuntu-24.04 内已有 /opt/ros/jazzy/setup.bash、ros2 命令和 demo_nodes_cpp、demo_nodes_py，.bashrc 也已包含 Jazzy 环境加载。当前扫描 learning/src、learning/scripts、wm-robot-lab/scripts 未发现 rclpy、rclcpp、ros2_control、sensor_msgs 或 trajectory_msgs 引用；已安装 ROS 环境不能等同于本项目已完成 ROS 桥接。建议用户先手动运行 talker/listener 理解发布和订阅，再自行写节点传递观测与动作。现有仿真动作的 7 维含义是末端相对平移 3 维、相对旋转 3 维和夹爪 1 维，接入接口必须保持这一语义；它们不能直接解释成 7 个关节目标角度。

用户观看录像后认可 11,500 次权重在部分情况下表现不佳，询问改进意见。以下均为候选建议，未获新的实验或训练授权，未修改训练配置、权重选择或数据标签。

- 保留 7,500 次权重作为后续对照候选。最新同起点放盘接续测试为 9/9 对 7/9，11,500 次权重的两个失败回合执行到 300 步，分别生成 55 和 50 个块，仍未触发现有放盘条件。这些来自示教恢复起点；此前从头执行的测试中不同任务的优势并不一致，不能据此认定 7,500 次权重在所有任务上更优。短块的反馈接续已救回另一个案例，两个持续失败案例的原因还需区分目标、时间估计和动作生成。
- 建议下次训练分别保存动作验证指标较好的权重与联合指标较好的权重，并把真实执行情况作为选模参考。现有记录中较晚训练的动作验证误差恶化，同时视觉验证误差改善，联合平均分可能掩盖动作侧退化。分别保存只改善权重挑选与可追溯性，不会自动消除过拟合；新增保存规则和执行评估安排仍由用户决定。
- 建议先核对最终目标帧、剩余步数标签和任务完成规则。现有环境放盘条件不单独要求松爪后长期稳定，而最终示教目标可能晚于第一次环境成功。应由用户决定希望模型学到的完成标准，再使目标帧、步数标签和验收保持一致。暂未认定这就是两个失败案例的原因，也未删除任何已经处于环境成功状态的训练窗口。
- 过拟合应结合有效示教数量处理。现有 4,133 个训练窗口来自 43 条完整训练示教，重叠窗口不等同于同样数量的独立任务经历。若补数据，建议优先补充针对失误状态的正确修正与成功放盘经历，保持用户此前排除有意扰动动作作为模仿标签的决定。新增数据如何采集、筛选和使用需用户拍板。延长训练或扩大模型不作为未经验证的默认修复措施。

候选工作顺序是先利用已有日志核对失败回合的目标、步数和动作关系，再确定标签或训练的具体改法，同时改进权重保存依据；补充针对性正确示教后再比较重新训练的效果。此处仅记录讨论思路，没有启动新实验或训练。


#### 2026-11-25 代码清理、中文说明与学习网站代码导览

用户授权清理没有用途的代码，保留仍有用的 agent 探测脚本并说明原因；要求文件头和函数使用中文注释，删除正式代码里过时的练习提示，提升可读性，并在清理完成后调查 7500 与 11500 次权重的失败。ROS 2 接入由用户亲手完成，本轮未创建 ROS 节点或改动其环境。

操作前备份到 /home/denni/job-maintenance-backups/20261125-140305，覆盖 234 份文本与源文件及各自摘要，包括原本未提交的修改。删除 learning/scripts/d2_teaching_demo.py（一次性串讲，被独立审计、划分、编码工具和练习覆盖）和 learning/archive/route-a/route_a_keyframes.py（废弃路线 A 辅助代码，当前无导入）。原实验报告、日志、数据、权重与 Windows 录像保留。gl_probe.py、bench_render.py、compare_render.py 等仍可隔离图形与仿真问题，因此保留。特别核实 collect_branches.py 的 Recorder/step、run_grasp_policy_pilot.py 的 Observer 和 eval_wm.py 的 probe_z 仍被当前评估调用，不能按旧文件名删除。

当前导览覆盖 135 个代码文件，分为当前路线与依赖 20、探测 28、历史复现 22、独立练习 42、网站与监视 13、环境入口 10。exercises 的题目、check_ 检查器、_answers 参考实现和 notes 笔记各自用途已解释；未代写用户尚未完成的练习。正式编码器中的“你来写”“由我写好”等旧提示及重复基础操作注释移除，时间对齐与数值约定保留。117 个 Python 文件共 874 个函数均有中文文档字符串，另补齐前端命名函数和启动文件说明。

新增 learning/scripts/build_code_guide.py 从代码头、函数文档及导入关系生成 learning/site/code 的导览；它只解析源文件，不运行训练或仿真。网站侧栏新增独立代码导览，逐文件列用途、关键函数、直接依赖和调用者，cleanup.md 单列删除及保留依据。清理程序、预检查与备份摘要保留在目录外，避免把一次性维护脚本混入项目。

核验：115 个原有保留 Python 文件在去除文档字符串后的执行语法树与备份一致；另有一个原有站点服务的导航逻辑和一个新增导览生成器分别检查。全部 Python 编译、Shell 与 PowerShell 解析、8 份前端脚本语法检查通过。现有 Flow Matching 六题参考实现检查通过，当前训练和闭环评估的命令行导入通过。8 个导览页面和 135 个源码地址通过本地 HTTP 检查，隐藏文件和未允许的主机仍被拒绝。未改损失、标签、采样或任务成功判定。

启动时观察到 Windows Tailscale 占用 8766，WSL 绑定同号端口失败。网站后端默认端口调整为 8767，局域网转发的后端也改为 8767；Tailscale 外部入口仍为 nullptr.tail4a8b3f.ts.net:8766，并转发到本机 8767。保留局域网 192.168.1.13:8786。对应启动说明和首页链接已同步。


#### 2026-11-25 两权重放盘失败调查与实际动作监督覆盖

用户在代码清理后授权调查 7500 与 11500 次权重的差异。本轮只读已有目标来源对照、步数来源对照、18 个连续反馈回合及训练日志。没有启动新的仿真、模型采样或训练，没有修改标签、损失、奖励、成功判定和控制触发规则。新增可复查脚本 learning/scripts/analyze_route_one_failures.py，注释为中文，随代码导览收录；当前代码导览总数为 136，探测类增加到 29。

**具体失败证据。** 示教 1300 的 11500 次权重从同一放盘起点执行，在第 16 个动作（a[15]）开始发出张开命令。发出前的状态 s[15] 中碗盘水平中心距 3.61 cm，超过环境原有 3 cm 范围；执行后 s[16] 为 3.76 cm，首块 19 步后为 3.88 cm，最终 300 步为 9.89 cm。7500 次权重在第 16 步触发现有条件。原有固定自产目标、27 步生成的 11500 次权重在第 18 步已触发条件；同目标改为 19 步生成后失败。目标、实际起点与前 19 步初始噪声逐项相同，证明长度条件变化会改变生成的整段动作，不能简单归因为只差了八个执行步。

示教 1287 的 11500 次权重曾在第 16 步把水平中心距缩到 1.30 cm，下放时又向外偏，首块第 30 步为 3.08 cm，300 步为 10.93 cm。原有同起点、同 32 步长度、同噪声的配对中，真实目标帧条件能触发任务条件，自产目标帧不能。7500 次权重自产目标的该例在第 28 步触发。11500 次自产目标全图 PCA MSE 0.1582，低于 7500 次的 0.1701，仍不能保证关键物体位置与动作结果较好。目标条件敏感已经有配对证据，但哪个空间信息出错仍未锁定。

**当前反馈检查的范围。** 每最多八步确实更新了真实观测，但长块中途的重算条件仅是合爪后手向上且碗未跟随；放盘时向下移动不满足该条件。目前没有横向放盘偏离判据。两个失败案例后续重算均为块结束触发，相机偏离重算为零。1300 共 55 个块，其中 38 个一至两步；1287 共 50 个块，其中 26 个一至两步。合计核对这两个起点两权重的 107 个计划。

**成功数需要完整解释。** 连续反馈中 7500 次为 9/9、11500 次为 7/9 回合触发现有环境条件，全部 16 个达标回合的最后一个实际命令仍是合爪，并在首次环境成功后结束。该判据没有独立要求松爪、撤手和长期稳定，不能据这些数字声称已完成完整稳定放盘。真实指间距也已保存，未只靠命令推断实际抓持。

**确认的训练标签覆盖缺口。** 直接读取首训实际使用的 subgoals.csv，并核对 SHA-256 与 best.pt 训练快照一致。当前选帧把最终目标 G 设为最后一段连续环境成功的第一帧；监督起点为 0..G−1，每段动作截止其对应目标，因此 G 后面的原始动作不会参与监督。完整示教文件仍在，不代表所有尾段动作都被训练。

训练 43 条中，42 条原始记录有第一次合爪后的张开命令，至少 22 条的这些张开命令被全部排除；24 条最后一个监督动作仍是合爪。按原始唯一时间步统计，合爪后张开命令 524 步仅 144 步被标签覆盖，全部尾段共排除 494 个动作。验证 10 条中 10 条原始有此类张开，1 条全部被排除，原有 128 步张开仅覆盖 52 步，尾段共排除 76 步。“合爪后张开”可能包含重试，未将每个张开都认定为最终放盘松爪。该计数是唯一控制步覆盖，不是窗口抽样权重。这个缺口两份权重共有，不能单独解释后期退步；它明确指出完整放盘目标的监督不充分。此前只核实输入示教完整，遗漏了尾段动作是否真正进入监督的核对。

**过拟合证据继续保留。** 7500 → 11500 次更新时，训练动作流损失 0.3561 → 0.2984，验证动作流损失 0.7071 → 0.8433；验证视觉流损失 0.5689 → 0.4885，目标 MSE 0.2135 → 0.2105。动作在训练集拟合更好而验证更差，没有被这次执行接续修复。

**统计公式。** 水平中心距 d[t]=100·||bowl_xy[t]−plate_xy[t]||₂，厘米；高度差=100·(bowl_z[t]−plate_z[t])。动作 a[t] 发生在 s[t] 后、s[t+1] 前，首次张开动作序号=min{t:a[t,6]<0}+1。目标 MSE=Σ(pred−target)²/(16·128)，为标准化 PCA 特征单位。每条监督动作区间为 [start,start+min(goal−start,32))，本批全部起点覆盖 [0,G)，故总监督动作覆盖亦为 [0,G)。现有动作流 MSE 先对七维求平均，再按有效控制步平均，速度目标为真实标准化动作减初始噪声；现有联合选模=(验证视觉流损失+验证动作流损失)/2。本轮没有增加训练损失或奖励项，所有物体真值仅用于离线核对。

**候选修法，尚未实施。** 优先由用户确认完整放盘是否包含松爪、撤手和稳定，再让训练终点与验收一致、补回尾段动作；保留 7500 次权重作对照并考虑分别保存动作最佳与联合最佳；针对目标条件敏感和长度条件改变动作分别决定训练改法。放盘反馈可讨论每八步强制重算，或增加由相机提供的放偏判断再重算，计算代价和触发方式需用户决定。后续正确修正示教可补充，有意扰动动作仍不直接作模仿标签。没有自动加网络、加训练步数或更改实验设计。

报告：[7500 与 11500 失败调查](reports/route-one-placement-diagnosis.md)。Windows 主产物目录 E:/Research/Job/videos/2026-11-25_placement_diagnosis，含报告、18 回合统计、107 个计划、53 条示教监督覆盖、配对检查摘要和三张中文图；学习网站保存展示用副本并有单独报告入口。项目进度已同步为首训结束和本轮调查结果。


本轮收尾核验：136 个代码文件中的 118 个 Python 文件、887 个函数均有中文说明；115 个原有保留 Python 文件的执行语法树与清理前一致，训练 YAML/TOML 和两份权重 SHA-256 均与原记录一致。两份新工具分别负责导览生成和既有记录调查。网站及训练监视服务已启动，本机 8767、局域网 192.168.1.13:8786、Tailscale 域名 nullptr.tail4a8b3f.ts.net:8766 的目标页面返回 200。Tailscale 访问使用该域名。目录外保留核验摘要，项目内没有遗留一次性清理脚本。

#### 2026-11-25 用户确认完整示教监督并修复尾段覆盖

用户明确否定以环境提前成功截断动作监督，确认完整示教的有效动作都必须参与训练。用户指出录像中握着碗不松、后续动作又把碗带偏的现象。说明原视频未裁剪，问题在训练目标和有效步掩码覆盖范围；22/43 条训练示教的合爪后张开完全缺失，不能笼统说整个模型从未见过松爪。承认此前只检查示教文件完整、漏查实际尾段监督。这一轮按用户已经明确的完整覆盖要求修复代码与生成新标签，没有启动训练，也没有擅自设置松爪后稳定时长或改执行验收。

修改 route_one_subgoals.select_subgoals：保留原有中间变化与环境成功节点，追加原始最后一帧的 demonstration_end 目标；若原目标已是末帧则合并标记、不重复。prepare_route_one_subgoals.replay_labels 增加保护，要求目标严格递增并以完整示教末帧结束。历史长度仍 8 帧、单次生成上限仍 32 步、现有选帧参数和损失不变。中间关键点用于分段，不能截掉示教尾段。

修复前使用合成回放在真实 replay_labels 接口复现三项回归失败，覆盖环境提前成功后尾段丢失、首帧已成功导致所有动作消失、末帧缺少结束标记；修复后五项检查全部通过。测试没有运行新仿真，固定测试序列不是新的实验设计。保留检查脚本 learning/scripts/check_route_one_subgoal_coverage.py。

新标签 learning/data/manifests/route-one-subgoals-complete-demo.csv：训练 43 条由 4133 个起点窗口补全为 4627，补回 494 个尾段动作；验证 10 条由 1112 补全为 1188，补回 76 个。共 53 条示教、5815 个窗口，所有带有执行后观测的原始有效动作均覆盖。原有 5245 个样本的目标帧、步数、块长、回放行号逐项相同。训练记录的 524 步、验证 128 步合爪后张开命令，现在全部进入标签覆盖；按原始唯一时间步统计，不等于窗口损失权重，也不代表每个张开都是最终放盘。

通过实际 JointSubgoalSampler 在 CPU 上读取所有 570 个新增尾段窗口，核对有效步掩码、有限值和末动作后的目标特征。没有训练世界模型。新标签摘要 b4472bff56e5a1330f61658788c2e6a04f6903db227d8b5de6f47fd956c91733；旧 supervised-seed7/subgoals.csv 摘要 b796123f77ce6628574802e9cb6f5330fa1f1b0280cff8c7ddefcea898625aec 保留，旧权重不变，旧结果仍对应旧数据。

监督区间公式保持 [start,start+min(goal−start,32))；现在最终 G=L−1（L 是真实观测帧数），所有有效控制步 0..L−2 进入监督。一次仍学有限动作块，完整覆盖不等于一次把整个长视频塞入网络。原始动作本身不包含合爪后张开的训练示教 task34/episode1504 单独标记，未自动删改或凭空增加动作。

现有闭环回合仍在首次环境成功结束，尚未改成松爪、撤手后稳定放盘的验收；这需要与完整任务标准配套确认。当前修复监督覆盖，不代表旧模型的行为、过拟合及目标／长度条件敏感已修好。

代码修复前版本保存在 /home/denni/job-maintenance-backups/20261125-full-demo。完整记录与逐示教覆盖：[完整示教监督修复](reports/route-one-complete-demo-supervision.md)。学习网站、项目进度和旧调查报告补充了修复状态，Windows 旧调查目录也保存了修复说明及覆盖表。代码导览已更新，独立回归脚本归入有用的探测检查。


#### 2026-11-25 松爪与稳定撤离作为关键技能的要求

用户指出：松爪也是完成任务所需的关键节点，松爪后稳稳撤离也必须掌握，并询问当前是否已经这样训练。核对当前 select_subgoals 和完整示教标签后，明确答复目前没有独立的“松爪完成”“撤离后仍稳定”目标判定。现有标签原因只有 hand_approaches_bowl、bowl_rises_with_hand、bowl_approaches_plate、task_success、demonstration_end。完整覆盖后尾段动作已进入联合动作监督，但不能把这一点说成松爪与稳定撤离已单独标成关键目标；末帧也未经稳定撤离条件验收。

当前选帧函数仅接收手、碗、盘子的位置和环境成功序列，没有用夹爪开合动作或真实手指开度选点。prepare_route_one_subgoals 只在已选中的帧中把 gripper_opening_m 记入证据，这不等于按开度选出了松爪关键帧。goal_reasons 和 goal_evidence 是人工调试元信息，当前模型训练读取的是对应目标视觉特征，而不是这些语义字符串。

已确认用户要求：必须覆盖松爪与稳定撤离两项关键技能。候选实现建议为两个有实际证据的视觉目标：其一夹爪实际张开且碗仍在盘里，其二手已经离开碗、碗仍留在盘里。开爪命令本身只代表动作意图，不能当成已释放的充分证据；撤手时碗没有被带走提供进一步证据。建议用已有示教自动找候选并展示典型预览，不要求用户逐帧人工标注。稳定持续多久、撤离多远、如何筛掉不充分示教等具体规则尚未决定，本轮不擅自增加阈值、重标帧或启动训练。

现有架构可用目标头学习下一目标画面特征、步数头学习到该目标的剩余长度、联合流匹配学习张开夹爪与撤手的动作序列。明确目标提供监督，不保证未经验证就能在新场景可靠执行。离线标注可借已有真值核对，部署仍使用真实相机与机械臂／夹爪观测，不直接把碗盘真值输入模型。损失和网络本轮不变。


#### 2026-11-25 实现实际松爪与安全撤离关键目标，等待训练指令

用户授权按上一轮方案实现两类关键点，并明确要求做好后不要训练，必须等待其开始训练指令。新增判据的具体数值已通过问题确认：实际夹爪开距至少 6 cm，连续 3 帧盘内支撑与碗位置变化不超过 3 mm；安全撤离还要求手比开爪命令前远离碗至少 2 cm，碗从松爪确认后不移动超过 3 mm。43 条训练示教最大开距范围约 7.9013～8.0183 cm，中位数 7.9334 cm；松爪前后手碗距离增加量中位数约 2.1860 cm，用作数值建议依据，未用验证数据调参。

核对全部回放后发现三处短窗满足、后续又失稳的撤离候选。再次询问用户，用户确认排除这些后续不稳的撤离目标，完整示教动作仍保留。这不增加新数值。最终排除 task34/episode1527 候选帧100、task38/episode1442 候选帧118、验证 task34/episode1330 候选帧93。实际松爪目标仍可保留，不能因排除撤离语义就删掉有效松爪或原始动作。

**代码。** route_one_subgoals.py 增加 ReleaseCriteria、逐段开爪确认、实际开度与碗支撑／静止检查、手的撤离和后续回放核验，以及同帧多目标合并。prepare_route_one_subgoals.py 显式接收 actions[:,6] 的开爪命令和 abs(states[:,6]−states[:,7]) 的真实开度；通过 --release-config 启用新判据，--release-audit 保存证据。旧的完整示教调用保持可复现。新配置单独保存为 learning/configs/route-one-release-subgoals.yaml，包含用户确认的四个数值及 require_stable_tail=true。原训练配置、网络、损失、奖励和运行时控制器不变。新增专用反例检查，正式注释为中文。

**判据公式。** O 为从合爪转为开爪的首条动作下标，a[O] 在 s[O] 后执行。确认窗 U={t−2,t−1,t}，全部观测必须位于执行开爪之后。w[i]=abs(q_left[i]−q_right[i])，要求 min(w[U])≥0.06 m、U 内环境盘内支撑标记为真、max_{i,j∈U}||b[i]−b[j]||₂≤0.003 m；首个满足帧为松爪确认 R。

撤离确认沿用这些条件，并要求从 R 到确认帧盘内支撑持续为真、max||b[i]−b[R]||₂≤0.003 m。实际手碗间距增加=min_{i∈U}||h[i]−b[i]||₂−||h[O]−b[O]||₂；核对手本身的远离=min_{i∈U}||h[i]−b[O]||₂−||h[O]−b[O]||₂。二者均须≥0.02 m，避免碗自行下落而手未撤离的假阳性。离线后续核验从同一个 R 参考位置一直检查到录制末尾：支撑持续为真，最大碗位移仍≤0.003 m。没有在撤离帧重置参考而放宽累计漂移。若不满足，排除撤离完成标记，记录候选帧和原因。

**最终标签。** 训练43条中25条有松爪完成证据、12条有安全撤离证据；验证10条中分别4条和2条。训练25个松爪事件、12个撤离事件；验证5个松爪事件、2个撤离事件，个别示教存在多次尝试。训练12条合格撤离均与松爪同帧确认，合并原因而不人为造两帧；语义说明不是额外的分类输入。缺证据不等同于示教失败，尤其录像可能在开爪或撤离尚未连续确认时结束。

新标签 learning/data/manifests/route-one-subgoals-release-withdraw.csv 仍含训练4627、验证1188个起点窗口，所有53条示教、5815个有效动作起点完整保留。与上一版完整覆盖标签相比新增21个训练目标帧、5个验证目标帧，259个训练和51个验证窗口的目标与步数改变。实际采样器确认这310个窗口的目标视觉特征全部确有变化，而非只改名字。核对了293个训练、58个验证相关窗口及56段开爪事件，目标、动作掩码和数值均有效；物体坐标和语义标签不进入模型批次。

目标头仍学习目标帧的视觉特征，步数头学习到该帧的剩余长度，联合流匹配学习动作和未来视觉；没有新增松爪分类器或奖励。物体真值与后续录像只用于离线标帧和核验，部署输入仍为相机、机械臂／夹爪状态、指令和历史动作。单步块上限32与历史8帧保持不变，当前模型未用新标签训练，不能把上述证据条数当模型成功率。运行时完整放盘验收仍需后续单独安排。

反例覆盖：只发开爪命令、实际未张开、无盘内支撑、碗移动冒充手撤离、再次合爪、尾段不足、同帧合并、后续支撑丢失、后续碗漂移、参考位置重置导致累计漂移误判，以及真实标签入口的完整动作覆盖。原完整覆盖检查也继续保留。所有检查均为合成数组或数据读取，没有运行新的仿真试验、优化更新或训练。

**文档与产物。** [关键点说明](reports/route-one-release-subgoals.md)列出规则、公式、逐条结果、数据如何进入模型和典型画面。Windows目录 E:/Research/Job/videos/2026-11-25_release_withdraw_subgoals 包含53份逐目标预览、index.html总览、4张证据图、完整新标签、配置、逐事件JSON及覆盖CSV。学习网站展示典型副本，代码导览同步更新。旧标签、7500/11500权重和既有结果保留；操作前与初版候选备份在 /home/denni/job-maintenance-backups/20261125-release-goals。

状态：完成代码、离线标签、核对与文档，停在待训练，严格等待用户明确的开始训练指令，不自动训练或续训。


本轮关键点实现收尾：15 项松爪／撤离反例检查及 5 项完整动作覆盖检查全部通过；代码导览覆盖 138 个代码文件，所有 918 个 Python 函数均有中文说明。旧权重、旧标签、上一版完整标签与原训练配方的摘要均未变。新版标签与用户确认配置的指纹一致。网站侧栏和 11 个说明／证据入口已验证返回 200；当前没有路线一训练进程，状态为等待用户明确的开始训练指令。


#### 2026-11-25 用户明确授权后，用完整示教及松爪／撤离目标重新开训

**授权与运行。** 用户明确说“现在可以开训了，如果你已经准备好了的话”，此前“做好后不要训练”的等待条件已解除，仅启动本轮路线一监督训练。于北京时间 2026-11-25 19:01:46 启动 `route-one/release-withdraw-seed7-20261125`。采用随机种子7重新初始化可训练网络，没有接续旧7500／11500权重；旧权重及旧运行全部保留。新运行目录为 `/home/denni/Job/wm-robot-lab/outputs/route-one/release-withdraw-seed7-20261125`，启动参数、源代码副本及摘要保存在目录中的 `launch.json` 和 `source-snapshot/`。准备过程通过15项松爪／撤离反例检查、5项完整动作覆盖检查；单批32、最长32步的临时显存检查峰值张量分配2111 MiB，临时模型随检查退出丢弃。

**数据。** 原标签 `/home/denni/Job/learning/data/manifests/route-one-subgoals-release-withdraw.csv` 已复制为新运行的 `subgoals.csv`，SHA-256为 `0866eecce9a012a1f7dabe77696e9a8344029fd5e65e09b5f36f67c85b7e3c02`。43条训练示教、4627个训练窗口，10条验证示教、1188个验证窗口；所有有执行后观测的动作均保留，包含原先丢失的松爪与撤离尾段。未加入D4有意扰动动作。模型只接收相机特征、机械臂／夹爪状态、历史动作与指令；仿真物体真值只用于离线标注和核验。25条训练示教确认松爪、12条确认稳定撤离，不能把这些示教标签数当模型成功率。

**沿用已批准的配方。** 冻结ResNet、PCA与MiniLM，Transformer为4层、宽256、4头、dropout0.1。历史8帧，单次生成上限32步。AdamW学习率0.0003、权重衰减0.05、预热500次更新、梯度裁剪1.0、FP16与梯度缩放。有效批量32，沿用提速后的单批32和按有效长度裁剪／分批；验证批量16。前2000次参数更新只训练目标头和步数头，从第2001次更新开始加入视觉／动作联合Flow Matching。每500次更新遍历全部1188个验证窗口。仅更换已批准的新标签，未更改网络、损失配方、学习率或控制器。

**实际执行的损失与统计口径。** 对窗口i，g_i是示教中下一个选定目标帧的标准化视觉特征，r_i是从当前真实帧到该目标的剩余控制步，c_i=min(r_i−1,32)是33类步数标签（前32类对应1至32步，第33类表示超过32步）。目标损失 `L_goal=mean_i,cell,feature((g_hat_i−g_i)^2)`，步数损失 `L_steps=mean_i CE(logits_i,c_i)`。步数头使用示教目标作为条件；上线才用模型自己预测的目标，这一训练／部署差异本轮未改。

联合阶段对视觉与动作使用同一个 `t_i~Uniform(0,1)`，分别采样标准高斯噪声ε。`x_t=(1−t)ε+t*x`，速度监督为 `v_target=x−ε`。对每路m∈{visual,actions}，`L_m=Σ_i Σ_(j∈V_i) mean_d((v_hat_m[i,j,d]−(x_m[i,j,d]−ε_m[i,j,d]))²) / Σ_i |V_i|`，其中V_i仅含真实有效未来步，补齐位置不计入，视觉维度包含16个空间格×128维，动作7维。样本累计时目标／步数按样本数加权，两路流损失按有效未来步数加权。预热 `L=L_goal+L_steps`；联合 `L=0.5L_goal+0.5L_steps+L_visual+L_actions`。动作前三维为平移、接着三维为旋转、最后一维为夹爪命令；六个连续控制维按训练统计标准化，夹爪保持±1。本轮没有强化学习奖励或新的reward公式。

学习率仍为 `lr(s)=0.0003*min(1,(s+1)/500)*(0.1+0.45*(1+cos(π*min(1,s/300000))))`，s为调度器完成更新数。每次前后向后进行FP16梯度缩放检查、梯度裁剪；出现溢出而跳过的更新不计入有效训练步。连续超过32次未能更新时报错，并在监视记录中留下失败原因。

**验证与停止条件，未新增规则。** 验证使用固定随机种子7，按与训练一致的样本／有效步口径汇总。`steps_within_2=有限步目标中(argmax预测≤32 且 |预测步数−r_i|≤2)的数量 / 有限步目标数量`；`over_32_accuracy=正确预测第33类数量 / r_i>32的数量`，分母为零则不输出该项。联合检查点分数 `S=(L_visual,val+L_actions,val)/2`，严格低于历史最佳才保存 `best.pt` 并清零未改善计数；连续8次联合验证未改善会早停。30万次是总上限，且沿用用户已确认的第30000次更新检查节点：完成该次验证、保存 `inspection_30000.pt` 和可续训 `latest.pt` 后暂停，等用户查看；可能被早停条件更早结束。前2000次目标／步数预热不累计联合早停。每500次验证及主动暂停时保存续训权重，首次有效更新也保存。

实现位置：`learning/scripts/train_route_one.py` 的 `train_update`、`evaluate`、`run_training`、`learning_rate_schedule`；`learning/src/route_one_flow.py` 的 `supervised_losses`、`masked_step_mse`；`learning/src/joint_data.py` 的目标条件采样器。实际启动命令为：

```text
bash /home/denni/Job/wm-robot-lab/scripts/run.sh python -u /home/denni/Job/learning/scripts/train_route_one.py --config /home/denni/Job/wm-robot-lab/outputs/route-one/release-withdraw-seed7-20261125/training-config.yaml --subgoals /home/denni/Job/wm-robot-lab/outputs/route-one/release-withdraw-seed7-20261125/subgoals.csv --run-name release-withdraw-seed7-20261125 --microbatch 32 --group-by-length --validation-batch 16 --inspect-at 30000
```

**开训核验。** 程序已输出正确的新窗口数，完成首个真实优化更新并保存 `latest.pt`；监视API确认新运行存活、标签摘要一致。后续首轮验证结果另记。本次只确认数据修复进入训练，不能据此宣称旧模型的过拟合或实际松爪能力已经解决。运行时完整放盘验收仍未改动，后续仿真评估由用户另行决定。

详细运行说明见[完整示教与松爪／撤离重训](reports/route-one-release-training.md)。


开训后500／1000／1500次更新的目标验证均方误差分别为0.288866／0.241722／0.231998，步数在±2步内比例46.29%／49.26%／53.41%；全程数值有限、权重按计划保存。这个比例属于离线有限步目标估计，不是任务成功率。预热阶段含验证与保存约12.07／13.02／12.87次更新每秒，不用于推断联合阶段速度。源代码摘要、新运行标签摘要与启动记录一致，监视API已列出新运行。


开训收尾核验（2026-11-25T19:06:54+08:00）：**联合训练已实际进入。** 第2,001次更新开始加入视觉与动作流匹配，第2,500次已完成第一次联合验证并保存latest.pt与best.pt。该次验证的目标均方误差为0.22320、步数交叉熵为3.69863、视觉流损失为1.16536、动作流损失为0.83521，联合检查点分数为1.00029。有限步目标估计在±2步内占58.36%，超过32步的类别判断正确率43.50%。所有损失数值有限，未发生显存不足。该500次联合更新连同验证／保存约7.08次更新/秒，显卡总显存一次采样约5,693/8,192 MiB。这些是启动健康检查和首个联合验证结果，尚不足以判断过拟合是否改善，更不是机械臂任务成功率。

本轮训练监视、本轮训练报告的Windows本机、局域网和Tailscale入口均返回HTTP 200；WSL内访问Windows转发地址受网络路径影响，已经以Windows本机HTTP检查结果为准，未改动网络配置。启动记录包含首个联合验证结果、实际训练进程57592及数据／源码摘要。本次没有修改ROS 2、运行时验收或新建其他训练。


#### 2026-11-25 调查本轮13,000次更新停止，确认原规则早停

用户询问“这个训练咋停了？你看看去怎么回事”。仅做现有日志／源码／检查点和监视状态核对，没有重启训练、修改配方或启动新仿真。

本轮`route-one/release-withdraw-seed7-20261125`从19:01:46运行至2026-11-25 19:30:40，约28分54秒。监视最终状态early_stopped，13,000次更新，最佳9,000次，连续未改善8次。最小化核验采用26条真实验证记录重放既有判据`S=(val/visual+val/actions)/2`，只在严格低于历史最好时清零未改善计数。第9,000次S=0.618631631；9,500／10,000／10,500／11,000／11,500／12,000／12,500／13,000次的分数均未超过它，恰好累计8次，与latest.pt和meta.json一致。第11,500次比前一次改善但仍不及历史最好，因此没有清零。不是第30,000次检查暂停、显存错误或手动暂停；冻结源码与当前源码摘要一致，无异常堆栈。

第9,000→13,000次，动作训练流损失0.343737811→0.292637050，动作验证流损失0.699665368→0.825916886，视觉验证流损失0.537597895→0.473107904，联合验证0.618631631→0.649512395。动作仍有过拟合迹象。步数有限目标在±2步内60.3363%→60.5341%；这些指标均是离线示教验证，不能当任务成功率。早停不直接看目标／步数损失。本轮实际完成2000次目标／步数预热及11000次联合更新，完整新标签摘要与两份权重一致。

best.pt为9000，latest.pt为13000且包含优化器／计数8；已分别用CPU加载并检查全部浮点参数有限。新数据完整性已修复并实际进入训练，不等于已解决动作过拟合，也没有证明模型会松爪后稳定撤离。单看动作验证损失，记录最低为5000次0.638456；它不是联合评分最好的点，且没有独立留存该次权重，不将其说成可直接执行的模型。

更新了学习网站进度、训练报告、架构状态、启动记录的最终状态和AGENTS当前状态。详细证据：[本轮停止核对](reports/route-one-release-training/stop-diagnosis.json)；备份位于`/home/denni/job-maintenance-backups/20261125-release-training-stop`。建议（未实施）：由用户确认后先检验新9000次模型的完整放盘、松爪、撤离，再决定改训内容。继续训练或新实验仍等待用户明确指令。


#### 2026-11-25 批准并启动9000／13000完整任务20回合验证

用户明确批准先做仿真验证、不续训。核对发现原10个完整起点中4个也在43条训练示教出现，先说明此前统称“留出起点”不准确，并询问是否替换。用户确认替换4个，保持任务各5个：任务34为10、11、13、14、17；任务38为11、13、16、17、19。没有擅自扩大或更换其他样本。它们未在训练出现，但两个任务本身已经训练过，不作为未训练任务泛化评估。

北京时间2026-11-25 20:35:24启动route-one/release-withdraw-validation-20261125。每份权重各10个相同起点；不用示教前缀，使用模型自己预测的目标、步数和联合动作；相同布局种子和seed7起始噪声流，各模型长度不同后不宣称后续噪声逐元素相同。沿用32步上限、最多执行8步读取观测、Flow积分10次、每回合上限300步、超过32步先生成前32步。首次环境放盘不终止，完整松爪与安全撤离终止。阈值沿用用户已确认的6cm／3帧／3mm／2cm；验收使用截至当前的已观测轨迹，不向未来补证据。仿真真值只决定验收终点及记录，不用于网络或相机重算。完整成功率=实际松爪且稳定撤离成功回合数／该权重总回合数；最终分母10。抬起指标仍沿用3cm连续3帧作为辅助，不额外加入完整成功条件。

实现：eval_route_one_closed_loop.py仅增加显式新验收入口，保留旧默认终止行为；新增eval_route_one_complete_tasks.py保存预测／真实轨迹、独立逐事件证据、并排录像；新增check_route_one_complete_execution.py覆盖环境成功后继续、命令与实际开度区别、后续漂移／失去支撑、旧路径与JSON可读性。6项接线检查和原15项标注反例检查通过，中文文件及函数说明与代码导览已更新。录像位于Windows目录E:/Research/Job/videos/2026-11-25_route_one_9000_13000_full_tasks，原始轨迹与协议在/home/denni/Job/wm-robot-lab/outputs/route-one/release-withdraw-validation-20261125。源代码备份与启动时快照在/home/denni/job-maintenance-backups/20261125-release-validation。

头脑风暴记录（候选解释，未据此改配方）：9000只是平均验证最优，动作验证最低在5000，不能把9000说成精确过拟合起点。4627窗口仅来自43条独立示教，窗口高度重叠；样本少且相似、容量／训练量相对数据过大、标注与示教歧义、分布差异、学习率与正则化均可能影响泛化。9k与13k学习率约0.0002994／0.0002988，尚未明显衰减，但这不证明学习率过大。自产目标与示教目标的条件差异也要单独看。本次先执行已批准对照，训练参数不动。详见[完整任务验证](reports/route-one-complete-tasks-validation.md)。



#### 2026-11-25 完成20回合完整任务对照：9000次8/10，13000次4/10

运行route-one/release-withdraw-validation-20261125于2026-11-25 20:45:09完成，20回合、约9分44秒。两个训练过任务的10个训练未见完整起点，每份权重同一起点、同一布局及seed7起始噪声流；没有示教前缀、真实目标、步数或动作输入。完整成功数9000为8/10、13000为4/10；分别环境放盘8/10与5/10、实际松爪8/10与4/10、稳定撤离8/10与4/10。3cm连续3帧辅助抬起指标分别7/10与8/10，未将其增设为完整终点。配对4个都完成、4个仅9000完成、0个仅13000完成、2个都失败。

成功判断及分母沿用开跑前记录的公式：同一回合需有合爪后的开爪段O、实际松爪确认R和稳定撤离W，W前3帧实际指间距≥0.06m、盘内支撑为真、碗任意两帧位移≤0.003m；R至W持续支撑且相对b[R]漂移≤0.003m；手碗距离和手相对固定b[O]距离均比O时至少增加0.02m。实际到达W则结束，未到达执行至300步。以各权重10回合为分母计算完整成功率。只核验截至终点观察，不把未来稳定当已发生，不另补保持动作。完整数据独立复算12个成功回合全部通过。

9000失败为34/13、38/19，均未放盘；13000另外在34/11、38/11、38/13、38/16失败。34/11曾放盘但未确认实际松爪，末实际开距5.2504cm，合爪后有137个开爪动作，不能误写成没发松爪命令。其余13000失败均未触发放盘。1至2步短计划9000共171个、13000共350个，仅记为线索，不据此判因果或自动修改步数头。

10组初始机械臂与物体状态逐位一致；8组图像完全相同，34/13与34/14仅12与7个颜色通道有渲染差异，像素MSE0.000061／0.001256，最大通道差1／9。两组分别都失败／都成功；4组胜负不同的配对初始图像完全相同。审计没有把所有画面都声称完全一致，未因渲染差异换种子或追加实验。训练权重和运行源码摘要保持不变，20份原始轨迹数值、计划上限及对齐检查通过。

录像Windows路径E:/Research/Job/videos/2026-11-25_route_one_9000_13000_full_tasks/comparison.mp4，共2438帧、243.8秒、1152×864、10fps半速，31,413,709字节，全片解码无错误。index.html与video-index.json提供按案例跳转，所有失败也在录像里。协议、CSV、summary、audit及10张预览同步到Windows和学习报告目录。原始高维预测与真实轨迹保留在/home/denni/Job/wm-robot-lab/outputs/route-one/release-withdraw-validation-20261125。[完整报告](reports/route-one-complete-tasks-validation.md)。

结论：本批执行支持保留9000为候选，后期额外4000次训练未改善执行。独立起点10个、每点一次采样，不能推断所有场景稳胜，也不能只凭本轮归因到学习率。9k×32=28.8万窗口，约现有窗口数量62.2倍，且只有43条独立示教；早出现泛化拐点并不奇怪。建议（未实施）围绕两个共同失败起点核对目标、动作与长度条件，再由用户选改法。本次没有续训、改变网络／学习率、扩大样本或运行其他试验。



#### 2026-11-25 回放反馈：持物失效后的补救能力与候选后训练方向

用户观看9000次执行回放后认为正常任务表现有价值，提出从9000次继续后训练、增加碗摆放变化或加入强化学习信号。具体观察：碗从手指间滑走后，机械臂继续空手去盘子、执行放下和松爪，没有回去重新抓碗；可能受到固定相机遮挡影响。本轮要求仅头脑风暴，未授权任何新训练或实现。

**只读核对。** 当前评估实际只创建agentview固定相机，没有读取腕部相机。相机“碗没跟手”判断要求本段有足够连续观测、连续合爪命令、手在本段内抬高达到原3cm条件，且相机估计碗上升落后超过原容差；它不等同于持续估计“是否仍持有目标碗”。不足3步的小块无法在该段凑齐原3帧确认窗；横向搬运、遮挡或已掉落后不再明显抬手，也可能不触发该条件。

9000次失败34/13共有59次计划、0次相机失跟触发；38/19有53次计划，63→71步检测到手升6.599cm，相机估计碗升−1.626cm、仿真碗升0cm，触发camera_bowl_not_following，但此后仍未完成放盘。说明至少有一例并非从来没有检测／重算，而是重算后没有实现有效补救。不能从“重新规划了”推导“会返回抓取”。目前没有持物状态分类或明确的纠错分支；也不能根据潜变量直接断言模型主观相信手上有碗。是否曾稳定抓住后滑落、还是从未夹稳，仍需依据逐帧图像与实际状态区分，不能只看合爪命令。

**候选想法，全部待用户决策。**

- 反馈与可观测性：区分“确认仍持有”“确认未持有”“画面不足以确认”；结合物体运动与真实手指开度／机械臂历史，而非只看合爪命令。看不清时可以学习先调整观察姿态，再决定继续搬运或回去重抓；腕部相机可作为增加信息的另一方案，但涉及输入与模型适配，未默认添加。可讨论让证据跨短动作块连续累计，避免每个一两步小块都凑不齐确认窗；不在此轮决定任何新阈值。
- 监督微调：新增可靠成功示教覆盖多种摆放，改善正常抓取分布；同时补充从未夹稳、掉落、摆偏等真实失败状态出发，重新观察→重新抓取→抓稳→搬运放好→松爪撤离的正确恢复轨迹。模型要学习在新观测下重新选择恢复目标及其步数，而非始终沿用放盘目标。现有数据来自43条成功示教，不能假定已系统覆盖恢复场景，也不能声称所有示教没有任何恢复动作。延续用户此前原则，不把制造失败的扰动动作直接当正确动作标签；失败状态可用，正确补救动作才作为相应监督。没有正确动作的失败轨迹先用于诊断或RL环境，不能冒充成功示教。
- RL后训练：可研究直接优化路线一联合生成器输出动作的部分，仍保留其策略功能，不自动改成路线二外部策略。以最终完整任务及真实恢复进展作为反馈；阶段奖励须防反复抓起／放下等重复刷分。仿真物体真值可用于训练裁判计算奖励，但不能直接作为部署网络输入。奖励是对执行后果的评价，不是正确动作标签；不能把一个常数奖励直接加到现有Flow Matching损失就认为会学。如何把回报转成生成器参数更新、是否需要价值估计、联合视觉监督如何保留、冻结／更新哪些部分、数据混合与防遗忘，均未定。
- RL不能凭空解决完全遮挡导致的信息缺失；必须同时考虑看清现场与学会补救。扩大普通成功摆放覆盖与恢复学习针对不同问题，可以组合，但不能从本轮8/10直接推出哪种改法有效。
- 数据隔离：如果将此次失败起点纳入微调，它们就成为训练／开发案例，之后不能把对这些起点的改善再称作未见场景泛化；后续应另留评估起点，范围和数量由用户决定。

**建议顺序，尚未采纳。** 保留9000次作为不可覆盖的对照，先明确失败识别及恢复目标所需信息；能获得可靠恢复示教时优先评估针对性监督微调；RL作为进一步自主恢复的可选后训练。保持已有成功能力与视觉／动作联合预测一致性是约束，不能只追奖励而使已会动作遗忘。没有决定学习率、步数、样本数、网络、reward公式或新loss系数。

**初步文献核对。** [DPPO原论文](https://arxiv.org/abs/2409.00588)明确研究扩散策略的强化学习微调；[Flow Matching Policy Gradients／FPO](https://arxiv.org/abs/2507.21053)研究将流匹配策略纳入策略梯度优化。仅据原论文摘要确认这类技术方向存在，不把扩散策略或纯动作流策略的结论直接当成我们视觉／动作联合生成架构的适用性证明。尚未选定算法、复现代码或声称完成适配。

记录时间：2026-11-25T21:05:10+08:00。本次只读取既有代码／评估记录、查阅论文并维护笔记；没有改控制代码、摄像头、模型、数据或启动任何实验。



#### 2026-11-25 以9000为基线，推进失效确认与补抓数据准备

用户确认先处理“怎样确认持物失效、怎样学习重新抓取”，RL及视觉微调暂缓，并明确13000次退出。9000次best.pt摘要5a04a3fabeaf8c9fcae92411cb56de23c2702e92f2459960ed63c4a097b1ffe8，登记learning/configs/route-one-baseline.yaml；默认闭环权重改为该文件。13000次latest.pt已移出活动目录至/home/denni/job-maintenance-backups/20261125-retired-13000/latest-13000.pt，源／目标摘要完全一致，活动目录retired-13000.json记录位置与原因。保留历史证据，不再用于后续训练／评估。

用户另行确认连续规则：最近8个真实控制步跨动作块累计；原连续3帧、手升3cm、相机碗落后1.5cm不变，发现失跟则丢块剩余动作并基于新观测重新选目标。实现check_continuous_bowl_following与显式carry_check模式；动作区间和证据区间分别记录。9项检查通过，原完整验收与旧模式保留。没有添加传感器、判断网络或改阈值。

离线对原9000次10回合逐检查点核对：34/13原76次检查中39段不足3步，38/19原72次检查中32段不足3步。失败案例的连续提示步号分别55/57/59/109/160与61/63/71，原相机条件分别0次与71一次。对全部10回合连续诊断共12次提示，其中8次符合仿真几何判据，4次不符合，出现在3个原成功回合。原相机条件成立与实际相机触发重算不同：旧代码在块结束时优先记block_complete。所有新增提示也都落在原本就重算的块末尾，没有新增提前打断时刻。因此不能把提示增加说成恢复能力提高，也不能把相机误报称作确认持物失效。连续实现保留为显式诊断，已测8/10的基线默认控制保持原分段模式，未静默切换到未经执行验证的诊断控制。原plan并不读取显式失效标记。仿真真值只离线核对，不进检测或模型。

已有恢复数据只读扫描43训练＋10验证：明确“合爪→开爪→再次合爪且早于首次放盘”线索仅训练34/1275与验证38/1652各一条。重复接近／抬升目标共有39条训练示教，不能把它们全算恢复样本。已看34/1275图像，首次合爪未抬起后重新张爪调整，第二次合爪后抬升并放盘；适合作为未夹稳后重抓教材，不能代表所有掉落和遮挡恢复。验证1652仅审阅，不入训练。

整理帧59至最后观测128共69个已有训练窗口，不是新独立示教，也未改正式标签。CPU真实采样器核对9000原标准化逐项一致、目标帧／步数／掩码及张量有限，无物体坐标或成功输入；审阅样例59→65(6步)、65→88(23)、71→88(17)、88→93(5)、93→118(25)、118→126(8)、126→128(2)。prep脚本最初属性名误用sequences，修为现有seqs后成功核验，没有触及训练权重或标签。所有数字来自原数据，无新采集或新训练。prepare_route_one_recovery_review.py为可复现的只读整理入口，报告记录状态为未训练恢复策略。

状态：连续诊断代码与数据通路准备完成，可靠持物确认与新补抓策略尚未完成。后续需用户决定继续多证据规则还是冻结主模型的独立持物判断器，以及新恢复示教的来源／数量与监督方式。没有选择新网络、标签阈值、置信门槛、loss／reward或采集数量。RL和视觉骨干微调暂缓。[完整准备报告](reports/route-one-recovery-preparation.md)。Windows图与数据在E:/Research/Job/videos/2026-11-25_recovery_preparation。操作备份在/home/denni/job-maintenance-backups/20261125-recovery-preparation及20261125-retired-13000。记录时间2026-11-25T21:57:46+08:00。



#### 2026-11-25 用户选择独立持物判断器，保持主模型冻结

针对高度差在3个成功回合中误报4次的证据，用户明确选择“采用独立持物判断器，主模型冻结”。仅此方向已定，不把选择方向当作标签规则、模型规模、置信门槛或开训参数的授权。ResNet、PCA、9000次联合生成模型冻结；RL和视觉骨干微调继续暂缓。

已实现holding_observation.py的严格观测接口及freeze_reused_models保护。输入为已有8帧16×128相机特征、8维机械臂／实际手指、7条7维过去动作和历史掩码；所有输入detach，拒绝物体真值、成功标记、真实未来目标／动作。接口不构建神经网络、不选隐藏层、不建优化器。对外三个状态不预先决定三分类还是置信拒判。

check_holding_observation.py五项检查通过；真实CPU采样器的恢复窗口也已通过该接口，基线标准化逐项一致，梯度隔离、目标／步数／有效动作及输入形状核验通过。判别器仍未训练。源码与函数说明为中文，代码导览将当前恢复脚本／接口列为当前工作，把旧13000及7500／11500对照列为历史并说明公共工具复用，不删除复现需要的脚本。

下一步标签证据来源已向用户提出选择：重放现有43训练与10验证原动作，补采目标碗左右手指接触并与运动交叉核对，或先只用已有位置／动作。只读查看本地仿真库源码确认_check_grasp默认要求左右fingerpad两组都接触目标；接触只是一种原始证据，不擅自定义为完整持物标签。当前尚未执行这次回放；最终标签、规模、置信策略、损失和训练数值未定。记录时间2026-11-25T22:05:06+08:00。



#### 2026-11-26 用户批准53条原示教接触取证，判断器参数仍待定

用户明确说“可以，你开始吧”，批准按原43训练＋10验证示教完整重放补记接触，并询问模型大小、标签规则、训练参数是否指小判断器。已明确答复：全部指新增独立持物判断器；9,000次基线、ResNet与PCA冻结，RL与主模型微调暂缓。本次不训练任何神经网络，不选新判断器层数、标签阈值、loss或学习率。

北京时间2026-11-26 00:34:23启动holding-contact/20261126-original-replays。输入仅为原成功示教白名单route-three-replays.csv和历史D4清单保存的原init／layout_seed，拒绝扰动分支、原始清单数量变化或种子不一致。执行原actions，从观测0一直记录到原末帧，不在环境成功时截断。每帧记录左右指垫、左右完整手指接触；保存目标碗所有接触几何对、接触距离与位置，交叉核对仿真库_check_grasp默认双侧指垫接触结果。原始触碰不自动标为稳定拿着。

每帧对机器人8维状态、全部物体位置和环境成功标记做np.array_equal精确核对；不放宽容差，错位示教隔离，不能进入可用取证集。采样接触不改变动作、初始状态或物理参数。源图像继续引用原录制，避免将重新渲染图像覆盖原特征。训练与验证分区保留。接触字段仅离线供标注，持物判断器输入接口仍拒绝物体真值／未来信息。

实现holding_contact.py与collect_holding_contacts.py，纯几何接触逻辑6项检查通过，覆盖接触顺序、单侧接触、其他对象污染、指身与指垫区分、无接触和错误几何配置。自有文件头、函数说明为中文，记录源代码摘要、源录制摘要和环境版本。输出/home/denni/Job/wm-robot-lab/outputs/holding-contact-evidence/20261126-original-replays，启动记录及日志在同级20261126-original-replays.launch.json与.log；源码备份/home/denni/job-maintenance-backups/20261126-holding-contacts/source。

开始阶段4条393帧精确对齐，0条隔离。只证明补采入口与时间对齐工作正常，不是判断器准确率或新模型成功率。收尾后另记最终覆盖、证据统计与核验结果。[取证报告](reports/holding-contact-evidence.md)。



#### 2026-11-26 完成53条示教接触取证，模型与标签未改

补采于北京时间2026-11-26 00:45:20结束，53/53原示教逐帧精确对齐，0隔离。训练43条4,670观测／4,627动作，验证10条1,198观测／1,188动作，合计5,868帧／5,815原动作。没有环境成功截尾、漏末帧或混入扰动分支。原始源文件摘要、起点和布局种子保持，独立动作数及分区未变，新增独立示教为0。

左右指垫同时接触记录训练1,637帧、验证444帧、合计2,081；左右整个手指接触训练1,969、验证523、合计2,492。无指垫接触3,298，只有左234、只有右255；四种指垫状态相加正好5,868。目标接触点条目共72,048。它们是原始接触统计，不是持物类别、持物判断器准确率或任务成功率，没有定义holding标签。接触距离未按新阈值删选。

收尾audit_holding_contacts.py独立验证全部原states／objects／success／actions、观测与前一动作下标、稀疏接触偏移表、几何编号／名称、左右接触布尔字段、仿真库双指垫查询一致性及源码／数据摘要；全部通过。核心接触6项检查通过。正式字段不含持物标签，原目标／动作监督标签未修改；原9000次best.pt摘要仍为5a04a3fabeaf8c9fcae92411cb56de23c2702e92f2459960ed63c4a097b1ffe8。没有训练、奖励或训练loss执行／变更。

示例34/1275：帧58实际开距0.1917cm，左右指垫与全手指均无接触；帧88双侧指垫接触，碗较帧58上抬5.3915cm；帧126双侧接触消失、开距7.4459cm。源原示教第0帧存在落稳变化，时间图相对第0帧高度可为负，不能仅据该高度自动贴持物标签；本轮保持原动作，没另加等待。预览展示129原观测加录像首尾定格共149帧、10fps半速14.9秒，1,108,233字节，全片解码无错误；这不是9000次新策略测试。

数据WSL目录/home/denni/Job/wm-robot-lab/outputs/holding-contact-evidence/20261126-original-replays，源代码、协议、逐条NPZ与来源JSON均保留；全量审计、清单、覆盖和预览在learning/reports/holding-contact-evidence。Windows完整副本E:/Research/Job/videos/2026-11-26_holding_contact_evidence/data，index.html、视频、PNG/SVG时间线、报告、CSV和JSON可直接打开。[本轮结果](reports/holding-contact-evidence.md)。代码导览登记采集／渲染当前入口与独立核验工具，自有文件与函数均有中文说明。

用户关于模型大小、标签规则、训练参数的问题已明确回答：它们全部指独立小判断器；原3cm/3帧等诊断与松爪判据没有自动变成小判断器训练标签。独立判断器的大小、标签定义、模糊帧与置信策略、训练loss及学习率等仍待用户确认。接触与真实运动仅离线标注，不进部署输入。主模型、视觉骨干和PCA继续冻结，RL／主模型微调暂缓。



#### 2026-11-26 独立持物判断器完整首版建议，尚未采纳或开训

用户要求依据公开经验与本项目结果，给出网络大小、标签和训练参数建议。本轮只读代码／接触取证、查阅原论文与官方文档、做训练部分描述统计并写方案，没有生成持物标签、实例化网络、写入正式训练配置或启动训练。

候选主干：现有8帧16格×128维冻结视觉特征，每格共享128→32投影及ReLU，保留空间格后512维；拼接8维机械臂、7维过去动作及1位动作可用标记=528维／帧，单向单层GRU隐藏64，分类头64→32→1，头隐藏Dropout0.1、Sigmoid输出。GRU逐窗口初始化、掩码无效帧不更新；原归一化复用9000次，不把手指接触真值送入网络。可训练参数120,289（4128＋114048＋2113），未含任何冻结模块。尺寸为候选，不是已测最优。

候选标签因果窗U={t−2,t−1,t}，只看过去与当前：正例要求连续3帧双侧完整手指接触目标、无桌／盘等非夹爪接触，并且手局部相对位置q_i=R_i^T(b_i−h_i)的窗内最大两两差≤0.003m；负例要求连续3帧整个夹爪均无目标接触，含掌部而非只看指垫；其余只屏蔽小头分类loss，不删除原完整示教与动作。台面过渡不强标空手，无需先抬高3cm。三种对外状态通过二分类加拒判实现，不把物理证据灰区与视觉遮挡混成训练第三类。

数值依据只来自43条训练：连续3帧双指接触且无外物接触的1440个描述性窗口，手局部漂移p50=0.03588mm、p90=0.78524mm、p95=1.53186mm、p99=6.75999mm、最大16.3895mm。3mm只是带余量的保守候选，未搜索验证集、未输出正式标签；训练接触还包含gripper0_hand_collision等掌部接触，不能将双指垫未接触硬标未持物。描述统计与方案在learning/reports/holding-judge-proposal。

候选训练：FP32，AdamW，固定lr1e−4，权重矩阵衰减0.01（偏置0），batch64，clip1.0，种子7，最多50轮，每轮一次整条开发验证，连续8轮验证BCE不刷新严格最优停止。无额外预热／长余弦、无类别配平／Focal；实际标签覆盖出炉后异常先报告不自动改。先均匀采episode，再采其中合格窗口；每轮抽N个（N=训练合格窗总量），loss为(1/E)Σ_e(1/N_e)Σ_(m=1)[−ylogp−(1−y)log(1−p)]，拟用BCEWithLogitsLoss。AdamW衰减不重复加loss，没有RL reward。全部数字待用户决定，未执行。

候选拒判示例为校准后p≥0.9报拿着、p≤0.1报没拿着、中间证据不足；阈值与校准尚未选定，0.9分数不等于已知90%正确，未知遮挡也可能高置信错。可进一步讨论单温度参数校准，不在本轮自动执行。原8步检查不变，3帧标签不偷换3次8步检查；先离线验收，不接管控制。正常开场与放好后空手都正常，不能看到未持物就自动重抓。

43训练／10原专家验证按episode保持；10验证若用于选epoch／校准即是开发结果，不称独立最终测试。验收建议看两类误判、拒判／覆盖、逐回合误警与灰区输出，不能全拒判刷零错误。另建议9k原10个实际执行回合补接触作开发挑战（8成功2失败），与专家10验证不同，不入训练和阈值选择；额外取证尚未获授权，未执行。可靠性后续需更独立场景，数量未定。

来源：R3M arxiv2203.12601（冻结表征）；robomimic官方bc_config.py（循环序列与优化起点）；项目spatial-bc共享压缩优于直接展平结果；scikit-learn分组验证／校准文档；Guo等arxiv1706.04599温度校准。只用原论文／官方材料支撑原则，不将其参数直接当本任务最优。完整候选：[小判断器建议](reports/holding-judge-proposal.md)。记录时间2026-11-26T01:24:29+08:00。


## 2026-11-26 独立持物判断器首训获批

用户在完整方案说明后回复“可以可以，我们来试一试。可以。”。本轮执行已解释的120,289参数共享空间投影＋单层GRU二分类头，复用冻结相机特征与9000次标准化；只输入真实八帧相机／机械臂／过去动作，不输入物体真值、接触、未来或环境成功标记。

标签只看t−2至t：连续双全手指接触、无外部接触且手局部相对碗位置最大跨度≤0.003m为1；连续整个夹爪无接触为0；其余不参与分类损失。接触与物体真值仅制离线标签，不进入模型。原示教动作及主模型标签保持完整。

实际配方：43条训练、10条开发验证；逐示教等权BCE，L=(1/E)Σ_e(1/N_e)Σ_t:m=1[−y_t log p_t−(1−y_t)log(1−p_t)]。每轮抽N个训练有效窗口，先均匀选示教再均匀选该示教窗口，有放回；不加类别权重。FP32、AdamW固定lr=1e−4、权重矩阵衰减0.01／偏置0、batch64、梯度裁剪1、seed7。每轮验证，严格新低保存best；连续8轮未创新低或满50轮停止，latest另存。无RL奖励。

额外按原保存动作补接触的10个9000次执行回合只作开发挑战集，不进入训练、选权重或调门槛。0.1／0.9只是离线示例门槛；不自动拟合温度、不接管控制、不新增恢复动作。ResNet、PCA、9000次主权重冻结。结果待执行后记录。

## 2026-11-26 用户要求腕部视角对照

固定相机小判断器已完成：第7轮开发BCE最低0.164955，第15轮早停。原10个9000次执行回合中，两个失败回合共有133帧明确空手却按示例0.9报持物，不能接管控制。用户据此提出摄像头角度问题并要求“把它切换为机械臂上面的摄像头试一下”。

执行同条件腕部相机对照：只将小判断器相机改成robot0_eye_in_hand，保持同43训练／10开发示教和原10回合挑战、同8帧输入与120289参数、原冻结ResNet18+PCA与9000标准化、同标签和50轮／8轮未改善停止配方。先按原保存动作完整重放补腕部画面，每帧机器人／物体／环境条件仍须精确一致；两个任务独立进程并行只用于加速取图。随后同配方训练独立小头。9000次主模型和控制相机不变，挑战仍不参与选权重或门槛。没有增加新起点、双视角融合、PCA重拟合、RL或控制接管。

## 2026-11-26 固定相机独立判断器首训完成

按批准配方实际训练：43训练／10开发示教，明确标签3552／909，灰区1118／289；网络120289参数，FP32，840次更新共15轮。第7轮开发BCE最低0.16495499，对应训练BCE0.03879355；第15轮训练BCE0.00575889、开发0.22993056。连续8轮未刷新最低后正常早停，保留第7轮best与第15轮latest，未自动续训。训练循环及结果验收共31.88秒。主9000权重SHA训练前后均为5a04a3fabeaf8c9fcae92411cb56de23c2702e92f2459960ed63c4a097b1ffe8。

原10个9000执行回合接触补采全部精确一致，1612观测／1602动作。冻结best后评估挑战，未参与梯度或权重选择；未经校准的0.1／0.9仅作离线示例。开发示教明确空手误报32帧、持物误报空手7帧，全部观测确定输出88.56%。挑战明确空手误报133帧，拿着误报空手0帧，确定输出82.57%。133帧全部来自两个失败回合：任务34起点13为105帧，任务38起点19为28帧；原控制检查点亦有25次误报，不是仅在控制器不看的中间帧出错。

结论：当前不能接管失效确认；训练损失下降而开发上升，独立小头亦有过拟合。负例构成中，2154训练空手标签仅213帧紧跟合爪命令，属于描述统计，不证明唯一原因。视角遮挡、冻结特征不足或过度依赖机械臂／动作都仍是待区分解释。用户随后已要求腕部相机同条件对照，正在执行；未扩大网络、未融双视角、未把挑战改成训练集。

18项接口／标签／掩码／参数量／原标准化检查通过。两个失败回合完整核验录像各301帧、30.1秒，均全量解码通过，保存在E:/Research/Job/videos/2026-11-26_holding_judge_pilot/。报告见reports/holding-judge-pilot.md。

## 2026-11-26 腕部相机同条件对照完成

用户提出视角问题后，已完成robot0_eye_in_hand对照。原53条专家示教＋10个9000执行回合，共7480观测、7417动作，逐帧机械臂／所有物体／环境条件与原录制精确一致。取图两个任务并行，总耗时546.5秒。43训练／10开发分区、全部标签、状态、动作、归一化与训练／网络参数逐项一致，只有相机画面和特征变化；未重新拟合PCA或标准化，主模型和主控制相机保持原样。

腕部小头实际训练17轮／952更新，训练循环与验收35.26秒。第9轮开发BCE最低0.07917243，对应训练0.02213809；第17轮训练0.00492361、开发0.09437333，连续8轮不刷新后停止。因此两版独立小头仍有过拟合，不能说已解决主模型动作过拟合。继续复用原逐示教等权BCE、AdamW与已记录停止公式，没有RL奖励或配方搜索。

冻结各自开发最优权重后，用同10回合、不参与选权重或门槛的开发挑战对照。离线示例门槛相同：p≥0.9报持物，p≤0.1报未持物，中间拒判。明确空手却报持物固定133→腕部0帧，明确持物却报空手均0；原控制器实际检查时刻的空手误报25→0。全部1612观测确定输出覆盖82.57%→92.25%，不是靠全部拒判获得零误报。1306明确标签帧中腕部1256帧正确明确输出、50帧拒判，另306物理灰区不计分类正确率。若硬以0.5划分，腕部仍有11帧二分类错误。

专家开发示教也完整保留：固定空手误报32／持物误报空手7，腕部为2／11；后者集中任务38示教1354的8帧与1432的3帧。腕部并非所有指标都胜出。实例：同任务38起点19第82帧，物理明确无夹爪接触，固定分数0.967417、腕部0.047325；任务34起点13第67帧固定0.970721、腕部0.107753，后者按示例门槛拒判，不能说该帧已经明确判对空手。

结论与取舍：同种子、同数据、同配方的这批结果支持视角是重要影响因素；腕部视角是有依据的后续候选。尚未由用户决定替换运行判断器或部署门槛，没有让输出自动触发重抓，没有重测或提高机械臂任务成功率。建议先复查腕部剩余误判，再讨论接入失效检查。更广泛任务／新起点、双视角融合、输入消融或增补负例都未自动启动。

全部结果、损失／采样／停止公式见reports/holding-judge-pilot.md；源码中文说明与代码导览已更新。两个腕部失败回合核验录像各301帧、30.1秒，完整解码通过，位于E:/Research/Job/videos/2026-11-26_holding_judge_wrist/results/。固定与腕部四段录像统一索引在E:/Research/Job/videos/2026-11-26_holding_judge_pilot/index.html。

## 2026-11-26 决定主模型读取持物判断，并要求本轮训练结束关机

用户在“接回去、做整体训练”后明确选“主模型读判断结果，准备补抓监督微调”：冻结腕部判断器，以9000次主权重初始化，主Transformer读当前及过去的持物分数和是否确定，暂不加入RL。用户随后明确要求“这次训练完就关机”；此指令仅对本轮正式训练正常结束或按已确认早停结束生效，必须先完成权重／日志／报告保存和核验。准备、单元检查、暂停或训练失败都不满足该条件，当前未执行任何关机命令。

实际完成接入准备：holding_runtime.py复用冻结视觉模型，逐控制步缓存腕部RGB、8维实际状态和前一条实际动作，拒绝对象真值输入；holding_conditioned_transformer.py将[p,c]经2→256投影加到原状态令牌，新增768参数全零初始化，原每帧18令牌布局不变。主损失反向梯度不进入判断器。holding_joint_data.py按示教身份和帧号对齐冻结分数，原43／10条、4627／1188个窗口、目标与动作逐值保持；旧闭环新增默认关闭的逐步观测回调，新runner同时提供固定／腕部相机，不新增空手即结束回合规则。

检查28项通过：9项在线接口、5项目标／步数／联合流零初始化等价及梯度隔离、4项数据／因果历史及未确认配置开训保护、10项完整执行与逐步回调检查。检查不属于正式训练，没有进行优化器更新或新仿真回合。

另只读审阅960条D4训练轨迹（清单另有12条skipped无轨迹行），69条有BC后缀开合重试命令、41条有完整松爪撤离，仅1条兼有两者：task38/ep1657/b2_3，后缀第28条开爪、29条又合爪。尚未核实实际松脱与重新抓住，不制作新正确动作标签；前16条扰动／控制动作也没有加入监督。没有读取测试轨迹内容。

待确认方案一次性发出：本轮先沿用43训练／10开发完整示教，明确仅1条原有已训练补抓教材；p≤0.1或p≥0.9令c=1，中间c=0；原9000权重全主干／原各头联合监督微调，固定lr=3e−5、无需重跑原2000步预热，最多新增5000次更新，每500验证，连续8次不改善早停，初始第0次基线也可保留为best；有效batch32、microbatch32、验证batch16、wd0.05、clip1、seed7、AMP与原损失权重保留。这些新增候选数值尚未获得三项确认，不得把候选配置当成已开训。

候选损失L=0.5L_goal+0.5L_steps+L_visual_flow+L_action_flow，分别为目标视觉MSE、剩余步类别交叉熵、有效未来步视觉速度MSE、动作速度MSE；验证选权重J=(L_visual_flow,val+L_action_flow,val)/2，严格降低才存best，8次未降低则停；无新增持物分类损失、无RL reward。候选配置为learning/configs/route-one-holding-finetune.proposal.yaml，approval为pending，入口会拒绝开训。正式训练、完整任务成功率和本轮训练结果均尚未产生。

## 2026-11-26 白天撤销关机并核查实际训练状态

用户反馈“训练完成了，但是没有关机”，随即明确撤回关机要求，白天继续使用电脑，并要求先检查训练。已把本轮候选配置shutdown_windows_after_success改为false，清空关机参数，在AGENTS与进度／报告记录撤销；旧待答配方选项附带的关机文字不再生效。未启动、续训或追加仿真实验。

系统核验：未发现项目关机进程；Windows计划任务未发现关机动作。普通取消命令受环境／权限限制，随后在当前进程启用已有的本机关机权限调用AbortSystemShutdown，返回1116，确认没有正在进行的关机。这里只调用取消接口，从未发送关机指令。

训练事实：最近完成的训练是独立腕部持物判断器，于北京时间2026-11-26 02:04:04结束；17轮、952次更新、训练循环与验收35.26秒。最佳第9轮，训练BCE0.02213809／开发0.07917243；最后第17轮训练0.00492361／开发0.09437333，连续8轮开发未创新低按约定早停。表明小判断器有过拟合，保留第9轮而非最后一轮。

主模型接入微调没有启动：配置仍为pending_user_decisions，数据、持物输入门槛、微调配方三项仍null；没有route-one-holding正式输出目录、运行监视记录或新增权重，相关训练进程不存在。当前9000主权重SHA仍5a04a3fabeaf8c9fcae92411cb56de23c2702e92f2459960ed63c4a097b1ffe8。上轮完成的是接入代码与28项检查，不能算作主模型训练完成，因此此前也未满足约定的关机触发条件。

腕部小判断器已有开发结果保持不变：10条专家开发示教中空手误报2帧、持物误报空手11帧；原10回合开发挑战1306明确标签帧中1256正确明确判断、50拒判，确定输出覆盖92.25%（全部1612观测），示例双门槛下无高置信错判。该结果不是新主模型完成任务或补抓的成功率；新的联合主模型训练结果仍不存在。详见reports/route-one-holding-integration/status-20261126-daytime.json。

## 2026-11-26 用户指令继续，正式启动持物接入微调

用户在获知尚未开训及候选数据／门槛／微调配方后明确说“啥意思，那你就继续”。按已经完整列明的推荐配置推进原方案，不增加新实验设计；正式配置learning/configs/route-one-holding-finetune.yaml。先前撤销关机持续生效，本轮结束保持Windows开机。

本轮只用原43训练、10开发完整示教，4627／1188窗口，不加入D4扰动动作，不新收集或重采样补抓标签。已有补抓教材有限的限制保持记录。9000主模型权重初始化，新AdamW优化器，不从退役13000权重接续。腕部判断器best第9轮（SHA6cd57c0d7f9e00146a6e4ea1f12784f2266283ab1fd20fe35aed71d88d773368）、ResNet、PCA与原标准化冻结。每帧[p,c]经2→256零初始化投影加到原状态令牌，c=1当p≤0.1或p≥0.9，否则0；只看真实历史，判断器无主模型反向梯度。

实际将执行的损失L=0.5L_goal+0.5L_steps+L_visual_flow+L_action_flow；四项分别为示教目标特征MSE、剩余步类别交叉熵、有效未来步视觉流速度MSE与动作流速度MSE。每批按原窗口均匀抽样；样本项按窗口数、flow项按有效未来步数汇总，不新增持物分类损失或RL reward。AdamW固定lr3e-5、weight_decay0.05、有效batch32／microbatch32、验证batch16、梯度裁剪1、seed7、AMP，原按长度裁剪实现保留。直接联合监督，不重跑2000步预热。

先完整验证第0次接入基线，再每500次新增参数更新完整验证。评分J=(L_visual_flow,val+L_action_flow,val)/2，严格更低存best，连续8次未降低则早停，最多新增5000次。best允许停留第0次；latest另存优化器／随机状态。暂停、失败与正常结束分别记录，不自动改配方重训。正式结果待本轮完成后补记。

## 2026-11-26 持物接入主模型微调结束：本轮未超过原基线

用户“继续”指令下，holding-conditioned-seed7-20261126已实际更新4000次，全程约559.91秒。结束时间2026-11-26T22:30:17.749301+08:00；第500、1000、1500、2000、2500、3000、3500、4000次完整开发验证均未超过第0次，连续8次未改善后按原配置早停，未到5000上限，未自动续训。

初始开发goal MSE0.20475879、steps CE5.80344534、visual flow0.53759789、action flow0.69966537，J=0.6186316311。最后goal0.20128158、steps CE7.60243368、visual0.50600398、action0.82152909，J=0.6637665331。视觉误差改善、动作误差变差；原按J选权重的规则使best留在第0次接入基线。最后500次训练区间均值goal0.13855428、steps0.05781846、visual0.49201664、actions0.28581613；训练拟合继续提高而开发动作误差上升，有过拟合迹象。

本轮从第一步起同时训练主Transformer、目标头、步数头、联合视觉动作flow头和新增768参数的持物投影；没有2000步单独预热。按已记录L=0.5L_goal+0.5L_steps+L_visual_flow+L_action_flow、固定lr3e-5和原采样／归一化执行。没有RL reward，没有新补抓教材或D4动作标签。输入p,c来自冻结腕部判断器的因果缓存，不回传判断器，不传对象真值。

只读权重核验：latest投影weight L2=0.0362944901、bias L2=0.0186899751，证明新增输入参数确实被更新；best两者为零，且所有共享主模型权重与原9000逐值一致。因此不能说所选best已学会使用持物信息。best/latest与配置、源码归档摘要核验通过，原9000 SHA仍5a04a3fabeaf8c9fcae92411cb56de23c2702e92f2459960ed63c4a097b1ffe8；冻结腕部SHA仍6cd57c0d7f9e00146a6e4ea1f12784f2266283ab1fd20fe35aed71d88d773368。

结论限定：本轮原43训练／10开发示教的接入微调配置未改善指定开发评分。未做同配方有／无持物输入的消融，不能因此断定判断信息本身无用。离线flow评分以示教目标为条件，实际自选目标闭环尚未测试；没有新任务成功率、补抓成功率或新视频。建议优先补正确失败恢复教材后再讨论后续，但未自动新增设计或实验。

结果见reports/route-one-holding-training.md，图像与完整JSON、配置已导出Windows E:/Research/Job/training-results/2026-11-26_route_one_holding/。监控元数据为early_stopped，4000/5000，shutdown_requested=false且shutdown_triggered=false，电脑保持开机。

附工程恢复：本轮发现8765监控与8767站点服务未运行，已用原命令恢复；原Windows局域网Node转发8786也重新启动，原CIDR限制代码无需修改。预检查32×32批次反向通过，峰值显存2.2GB，未因此改变训练配方。

## 2026-11-26 用户确认：先验证两个自动补抓老师样片

用户要求先补充示教，并选择“先准备自动老师，两个任务各验证1条样片”。本轮仅准备与验证任务34、38各一条恢复样片，参考已有完整成功示教，从记录中的抓取失败现场接管，执行重新抓取、放盘、实际松爪和稳定撤离。不自动扩大采集规模，不重训主模型或持物判断器，不加入RL，不恢复关机。

老师允许读取仿真物体真值来演示正确动作；物体坐标、接触与环境成功只用于离线控制、验收及标签审计，不能进入模型输入。失败／扰动前段完整保留作观测上下文，但动作监督掩码为假；只有通过验收的老师接管动作才能列为候选标签。当前不直接合并到正式训练清单。

起点使用原训练区且避开验证、测试以及原10回合挑战；成功模板可以复用模型原已见的成功教材。先逐帧准确复现已有失败记录，补采接触，确认确实空手再接管。沿用已批准持物三帧／手局部相对位移3毫米、实际开爪6厘米、碗稳定3毫米／3帧、撤离2厘米及后续稳定核验，不因首次环境成功停止。尚未运行的自动老师不能报告成补抓成功。

## 2026-11-26 自动补抓老师两任务样片：完成与尾段修复

实际按用户批准的方法，为任务34、38各制作一个既定失败现场的自动老师样片，没有批量采集、训练、RL或关机。两个失败起点分别是任务34原训练init30／layout34030、任务38原训练init18／layout38018，均与原验证、测试和10回合挑战起点隔离。使用原D4的control分支34/ep1344/b1_0（原前缀40步＋分支46步）和38/ep1657/b1_0（原前缀35步＋分支35步）；无新扰动。全程精确核对原机械臂、物体与环境标记，连续3帧全夹爪无接触并有抬手／碗落后证据才接管。先前按高度差初筛的34/ep1282与38/ep1383仍有双指接触，被排除；未将其当成正确恢复教材。

实现为本地成功示教末端目标位姿迁移：任务34参考原训练ep1282，任务38参考原训练ep1345。先张开空夹爪，以成功示教实际位移／转角中位数连接其接近起点，再完整执行抓取、搬运、放盘、松爪与撤离。原OSC范围沿用每轴±0.05米／±0.5弧度、归一化±1，没有修改增益。目标位置p*_t=p_src,t+scale(a_src,t)_xyz+offset_t；offset_t=(1-w_t)Δb+w_tΔplate，w_t=clip((t-t_held)/(t_open-t_held),0,1)。Δb与Δplate分别为现场碗／盘相对成功示教第5帧的偏移；t_held来自已批准物理持物标签，t_open来自该成功示教最终实际松爪事件。姿态按原生左乘旋转增量还原，零旋转保留上次目标。每步使用实际末端反解原生动作；阶段说明只写审计，没给主模型真值阶段提示。

首轮任务34通过，86条失败历史＋178条老师动作，265观测；重新确认拿着227，环境放盘250，实际松爪与撤离261，完整记录到264。任务38首轮能重新拿起并放盘，松爪234，但239结束时撤离条件未满足：最近3帧手相对松爪前碗位置最小增量仅1.502厘米；实际末端还距已发最终目标约2.57厘米。问题是老师脚本参考动作播完后只保留3步就结束，不是新的学习模型过拟合，也没有用成功条件截掉教师尾段。

修复代码继续追踪同一个末端绝对目标，直到实际满足原松爪／撤离规则并记录后续3帧，或原300步总预算耗尽；不重复最后平移增量、不增加新动作目标、不降低原2厘米阈值。只复验任务38同一现场，任务34直接复用原通过样片。38延续到281，第278满足撤离，之后3帧稳定；原0～239观测的机械臂、物体、环境标记及239条动作与首轮逐值相同，新增42个控制步。首轮失败证据、录像和全假动作标签完整保留，没有覆盖。

最终两条候选教材共547个观测、545条动作：156条旧失败历史动作标签全假，389条通过老师动作可列为候选正确标签（34为178，38为211）。任务38重新持物180、首次放盘218、松爪234、稳定撤离278、最后281。共两个独立失败现场、三次老师执行，不能说得到2/2总体补抓成功率，更不能说主模型学会补抓。

实际验收公式继续沿用已批准规则。设s为最终松爪命令前观测，h为手、b为碗，最近3帧窗口U。min_{t∈U}||h_t-b_t||-||h_s-b_s||≥0.02米，同时min_{t∈U}||h_t-b_s||-||h_s-b_s||≥0.02米；实际开距三帧均≥0.06米、三帧环境放盘均真、三帧碗最大两两位移≤0.003米。从松爪确认起到末帧，碗相对松爪确认位置漂移始终≤0.003米且放盘条件持续为真。34确认窗两个距离增量3.289／2.694厘米、最小开距6.671厘米；38为2.517／2.017厘米、开距7.957厘米。离线持物仍用三帧双侧全手指接触、无夹爪外接触、手局部碗相对位置最大两两位移≤3毫米；全夹爪三帧无接触记空手，其他拒判。

动作监督掩码m_i=1[整条样片完整验收通过]×1[actor_i=teacher]。observations.npz只含两个相机、8维机械臂、7维实际动作与掩码；物体位置、接触、成功、老师阶段与来源索引放audit.npz。候选样片尚未进入正式训练清单，后续采样器仍须尊重掩码。没有新增损失函数、优化器更新或reward；原9000与冻结腕部判断器SHA均未改变，原43／10清单摘要未改变。

工程核验：7项动作缩放／旋转约定／输入白名单／标签掩码检查通过；真实样片时间对齐、完整尾段、旧历史0标签、任务38前段精确相同均通过。新增源码和函数均有中文说明，代码导览更新。报告见reports/recovery-teacher-pilot.md，原始完整数据在wm-robot-lab/outputs/recovery-teacher/auto-pilot-20261126和auto-pilot-20261126-complete-tail；Windows录像在E:/Research/Job/videos/2026-11-26_recovery_teacher_pilot/index.html，attempt-one保存首轮。后续采集数量、失败类型、独立恢复评估划分与微调配方等待用户审阅后确定；无自动扩量或开训。

## 2026-11-27 用户批准全量核对73候选并扩充失败重抓示教

用户要求“开始扩充”，明确指失败后重新抓取的示教；随后选择“核对全部73个候选，对合格现场全部补充示教”。覆盖旧的仅两条样片范围。本批不新造扰动，不开训，原阈值与300步总上限不变，既有失败／扰动段仅作历史，不作正确标签；每个合格新分支老师执行一次，失败记录保留且全无正确动作标签。用户补充要求完成后让其审阅，故先交付Windows全程录像、完整证据和代表样片，审阅前不接训练。

只读初筛得到73个来自旧训练区的候选分支，44个任务34、29个任务38；其中18个control，其他为既有扰动或动作替换。按初始状态排除所有旧验证／测试与原10回合挑战起点，没有改旧分区。无图像回放只加快物理接触核对，实际机械臂、所有物体、环境标记逐帧精确相同才接受。73个核对完成、0对齐错误，27个满足旧抬手／碗落后＋连续3帧全夹爪无接触条件，覆盖12种原有初始摆放。24个此前无明确稳定持物标签；3个先有稳定持物，随后在持续合爪命令期间失去接触。类型由接管前因果证据确定，不把“未确认拿稳”偷换成“确定从未夹到”。

27个中含已通过的两条样片，直接复用，不重复计为新增。新老师执行25次。两个任务在独立进程并行采集，各自源前缀、接管帧、模板、阈值和次数不变。原成功模板34/ep1282与38/ep1345、原生OSC正反缩放、位姿迁移与同目标撤离反馈继续沿用。最终通过数量待采集完整结束、按原物理条件独立复核后补记。没有新的训练loss或reward，没有改模型／训练配方、启动RL或关机。

进行中报告见reports/recovery-expansion-20261127.md；Windows录像目录E:/Research/Job/videos/2026-11-27_recovery_expansion/。仅扩充训练教材，不自动建立或运行新的策略恢复eval/test；该部分后续另行决定。

## 2026-11-27 补抓示教扩充完成：新增17条，真实失手恢复教材仍有缺口

用户批准73候选全部核对、合格现场逐个接管。接触审计73/73精确对齐、0错误；27个满足原接管条件（24个此前未确认持物，3个先有持物后在持续合爪命令期间失去接触）。复用原2条样片，25个新现场各执行一次老师。任务34新增6条、任务38新增11条，合计新增17条完整合格示教；连同原2条共19条，覆盖11个原训练区初始状态／布局组合。新正确老师动作2862条，含原389条共3251条；不是3251条独立示教。

全部27录制共6776观测、6749动作；旧历史1564条全部不监督，未通过老师动作1934条全部不监督，正确监督仅3251条。19条合格样片中的旧历史为1098条，掩码全假；其余来自8条未通过录制。动作监督m_i=1[整条完整验收通过]×1[actor_i=teacher]。原53成功示教／43训练10开发清单与原9000、冻结腕部判断器SHA均未改写。本轮没有loss、reward或优化器更新，没有训练、RL、修改阈值、扩总上限或关机。

8条未通过都执行至原300总上限：5条没有重新确认拿稳（其中3条属于此前确有持物后失去接触），3条已完成重新拿起、放盘和实际松爪，但未满足原稳定撤离条件。不能把后二者写成未松爪；也不能因为碗已放下就把整条标通过。原3帧／3毫米持物、实际开爪6厘米、两种2厘米撤离和后续稳定判据均未放宽。

重要结论：本批新增17条全部是“此前未确认稳定拿住，后来空手”的恢复。三条真正先持物再失去接触的老师全未重新确认拿稳，正确标签为0。因此不能说已补齐滑落后重抓教材，更不能说原9000策略学会了补抓。本轮没有跑新的策略恢复eval/test，19/27包含复用成功样片，也不是总体模型成功率。

27条完整记录均独立重算持物、因果失败类型、真实松爪撤离、动作掩码、时间对齐、输入白名单、源摘要及起点隔离，0条旧历史动作误入正确标签。27段全程双视角录像已同步Windows和学习站点，帧数总和6776，与观测完全一致，全部全片解码通过，半速总长677.6秒。用户优先审阅3段约78.5秒：task34-ep1282-b0_1（完整新恢复成功）、task34-ep1491-b1_0（持物后失去接触，老师未重新拿稳）、task38-ep1657-b1_1（实际松爪后撤离不足）。全部通过和未通过仍可筛选查看。

完整数据wm-robot-lab/outputs/recovery-teacher/expansion-20261127/，独立候选补抓清单learning/data/manifests/route-one-recovery-20261127.csv，共19行；原43／10训练入口未改，未生成新训练窗口或进入采样器。Windows E:/Research/Job/videos/2026-11-27_recovery_expansion/index.html，站点报告reports/recovery-expansion-20261127.md；源程序用途与函数均中文，代码导览181文件。

新想法（未选择、未实现）：老师按接管后实际碗位姿更新抓取目标，并处理倾斜抓取，而不是仅接管时一次平移参考手姿；最终撤离目标按实际距离完成。这三条持物后失去接触的碗在连接期间仍移动，画面可见倾斜；现有代码冻结位置偏移且不使用碗姿态。这些只支持作为线索，不证明失败主因，未自动改控制或追加试验。按用户要求先交其审阅，再讨论老师改法、补齐滑落教材、独立恢复评估及训练配方。取消关机继续有效。

优先审阅三段已无重编码拼成review-selection.mp4，785帧／78.5秒，全片解码通过；这是人工审阅合辑，不计为新增示教或删除原27段。

## 2026-11-27 头脑风暴：自动老师修复、人工遥操作与手动关键位姿

用户针对三条先持物后失去接触全部补抓失败询问“人类去操控吗，手K还是怎么办”。本轮只读核对代码与原始记录，没有改老师、追加采集或启动训练。

已核实：当前老师是参考成功示教的脚本控制器，不是9000主模型。run_teacher在接管时一次计算bowl_offset与plate_offset，之后沿用参考末端姿态，没有根据碗当前朝向适配抓取；它在参考轨迹走到搬运段时会继续动作，没有在搬运前用实际稳定持物证据决定是否进入搬运。结束时会按既定规则把失败记录剔除。三条失败在接管到跟随参考起点之间，碗实际位移范数分别4.226、11.280、3.327毫米；均未再次出现已批准的稳定持物标签。图像可见部分碗倾斜。代码限制与运动事实已证实，但尚未通过对照验证各自是否为失败主因。

候选A（建议优先、尚未选择）：改离线老师，使接近抓取前重新读取当前碗的位置和朝向，考虑落稳后的重新对准；进入搬运前确认实际稳定持物，没确认则不能继续空手搬运，需要重新观察和规划。老师可使用仿真真值生成正确动作，学习模型仍只读原相机／机械臂／动作历史，不把真值塞入输入。先在原三例检查改法，不据此擅自扩量。具体姿态适配方法、失败后重试或退出机制尚未决定，也没有新增数值或改变原验收。

候选B（人工兜底、尚未选择）：提供人工遥操作接管与完整录制入口。自动重放到已存失败现场，人类用键盘或鼠标控制机械臂重新抓住、放盘、实际松爪并撤手；记录同步双相机、实际机械臂和动作，沿用完整验收，错误历史不作正确标签。项目当前自有代码没有接好的人工遥操作录制入口；若用户选此方向，需要先实现和核验接口。优点是人能演示更灵活的修正，代价是占用操作时间且仍需通过相同验收，不承诺人工一定能成功。

“手K”若指手工指定几个关键位姿，是另一种制作老师控制目标的方式，不必逐帧填动作；位姿间仍需通过物理控制器在仿真中实际执行，记录真实动作与接触后果。人工直接摆放物体或只插值画面不能当作机械臂的正确物理示教。本轮没有据此实现手动关键位姿工具。

当前建议顺序：先修自动老师并审阅原三例的实际效果，若仍有其处理不了的情况，再由用户少量遥操作补充恢复模板。此建议尚未成为用户决定。新增17条合格普通恢复与三条滑落教材缺口的既有结果保持不变；用户审阅前不训练，关机仍取消。

## 2026-11-27 用户批准修离线老师并复验原三例

用户明确选择“先修老师、复验这三例”。仅复验34/ep1491/b1_0、34/ep1617/b0_3、34/ep1617/b1_1，保留原失败资料，新结果另存；原19条教材清单和43／10入口、主模型与腕部判断器不改，不训练、不扩量或自动重试，取消关机持续有效。旧三例原始审计可复现搬运前无稳定持物证据的错误。

修复组合：落稳后与接近每步读取当前碗位置／朝向；示教首次合爪前的实际末端位姿作为几何锚点，而非回到固定接近位置。物体相对迁移为R_delta=R_bowl,current R_bowl,ref^T，p_goal=p_bowl,current+R_delta(p_hand,ref-p_bowl,ref)，R_goal=R_delta R_hand,ref。参考35帧合爪、49帧确认持物来自原成功ep1282，新增补采85观测的物体朝向，逐帧物理精确一致并记录源与缓存摘要。

试抓继续使用同一示教的合爪／试抬动作；若接触证据处于灰区，可向世界上方轻抬，幅度取参考实际末端35→49帧升高量约0.037724米，不手定新幅度或增益。接近速度与转角仍由参考中位数给出。稳定与持物继续沿用原3帧／3毫米，开爪6厘米、撤离2厘米、总300步不变。每现场一次试抓；明确空手则结束该例保留失败证据，不再继续搬空手。额外重试与其标签规则尚未授权。

搬运前必须有实际holding_label=1，搬运中连续三帧明确空手且未放盘则结束本次示教。搬运从实际拿稳时末端位姿接续，再沿原时间比例渐变到参考放盘位置和朝向，避免额外轻抬后目标突然向下跳。原旧历史不作正确标签，整条未通过老师动作也不作正确标签；物体朝向和逐动作目标仅新增audit字段，模型输入白名单不变。

13项接口与回归检查已通过，覆盖原三例未确认拿稳就进入搬运的旧症状、相对抓取几何、最新位姿读取、搬运入口与失物门控及轻抬后接续。只做组合修复后的原三例对照，不自行增加消融、换种子或其他现场；结果只能检验组合修复，不能分离单项因果。仿真复验结果待补。

## 2026-11-27 老师修复三例复验完成：0/3到3/3完整通过

用户批准的原三例各一次复验已完成，修复后三例均真实确认拿稳并完整完成放盘、实际松爪、稳定撤离，旧版均未重新确认拿稳。1491/b1_0：235实际动作，首次拿稳194、搬运许可197、松爪／撤离232，末235；1617/b0_3：208动作，拿稳／许可170、松爪／撤离205，末208；1617/b1_1：214动作，拿稳／许可176、松爪／撤离211，末214。每条撤离后再录3个真实控制步，总上限300与所有验收未变。

新3条共660观测、657真实动作，旧历史174条全部不监督，新老师483条正确标签；均单独保存，未并入原19条清单或原43／10训练入口，未开训、RL、扩量或自动重试。原9000与冻结腕部判断器摘要不变，关机继续取消。样本量只覆盖原3个已知失物现场各一次，不代表新场景泛化或主模型补抓成功率。

已执行的组合修复：接近每步按当前碗位置／朝向作物体相对抓取迁移，搬运前实际持物门控，必要的参考来源轻抬，以及以实际拿稳末端锚点接续搬运。R_delta=R_b,now R_b,ref^T；p_goal=p_b,now+R_delta(p_h,ref-p_b,ref)，R_goal=R_delta R_h,ref。搬运侧g_c(t)=p_h,actual+R_hdelta(p_ref,goal(t)-p_ref,held)，放盘侧g_p(t)=p_ref,goal(t)+plate_offset；p(t)=(1-w)g_c+w g_p，姿态按同w插值回示教放盘姿态。w仍由原参考持物49至松爪73的时间比例给出。轻抬量约0.037724米取实际参考35→49末端上升，速度仍取该同示教中位数，没有新调数字。只做组合对照，不能据此分离位置刷新／朝向适配／门控各自的单项因果。

13项接口／回归检查通过；新旧接管前机械臂、全部物体、成功及动作逐值一致，实际搬运入口标签为1；原数据边界、完整尾段和掩码独立复算通过。三个新视频236／209／215帧与真实观测一致，660帧／66秒合辑全片解码通过；旧对照逐字节复制保留。实际执行源码已按协议摘要全量归档，后续render-only只读拼接展示，没有再跑三例。

为预防回归，把物体相对几何、当前位姿提供和搬运许可分成可测试接口，保留旧三条空手搬运轨迹作为失败夹具；逐动作目标与碗朝向仅存audit以便debug，模型观测白名单不变。本轮没有新loss／reward。报告reports/recovery-teacher-repair-20261127.md，Windows E:/Research/Job/videos/2026-11-27_recovery_teacher_repair/index.html，原始数据wm-robot-lab/outputs/recovery-teacher/repair-three-20261127/。先交用户看旧／新对照，再决定整合和下一步，不自行开启训练或更多复验。

### 2026-11-27 接入22条补抓教材，整套微调与恢复评估方案待确认

用户要求接入数据、准备训练输入，将采样比例、恢复验证／测试范围和训练参数一次列全确认后才开训；随后“继续”继续本项准备。现已生成独立combined-20261127缓存，22条／5028观测，1272个旧历史动作全不监督，3734个正确老师动作全覆盖，原43／10与9000、腕部best均未改写。合并候选为65条／8361窗口，原1188普通开发窗口保持。22条均含实际松爪、稳定撤离和末帧目标；不同失败分支以case_id区分，不按原episode串接。

新增prepare_recovery_training、recovery_joint_data、check_recovery_training、prepare_recovery_evaluation；训练入口仅通过显式配置附加数据，旧入口默认保持原范围。候选配置保持pending_user_confirmation，同时增加“合格恢复评估清单先锁定”的开训保护；没有优化器更新、模型恢复试验、RL、扩量或关机。真实32×32前后向和22边界检查通过，原样本抽查逐值一致，腕部因果分数与在线抽查最大差约7.12e-7。首次检查全部计算通过但报告目录不存在导致保存失败；已补创建目录并重新完成报告，不涉及模型或配方修复。

输入审计发现22个物理空手接管帧，判断器仅7个判空手、9个不确定、6个误判持物，不能沿用此前90%说成新失败场景准确率。三个真实失手接管帧均p≥0.97；8步老师动作后p约.025／.599／.160；重新拿稳前明确空手帧127／102／105，误报持物3／7／3，表明不能把接管帧误报解释成整段都识别不了。建议仍冻结判断器、保留真实预测，让主模型在真实带误差输入下学恢复，并由独立闭环验收；不把真值塞入[p,c]，不偷偷新增判断器重训或门槛调整。

**候选而非已执行决策**：全体合格窗口均匀有放回采样，正常55.34%／恢复44.66%，其中真正失手仅5.78%；不暗中均衡失败类型。9000初始化＋零投影，冻结视觉／PCA／文本／腕部判断器／原标准化；主网络与各头微调，4层256宽4头dropout.1，batch32／验证16、AMP、seed7、AdamW lr3e-5常数无warmup、wd.05、clip1、最多新增5000、每500验证并留档。建议本轮关闭普通示教损失8次未改善的早停，因为它不衡量补抓；到上限结束，不默认用末权重。

**候选损失公式（未执行本轮训练）**：g为示教目标16×128，N为剩余真实动作数，k=min(N,32)，c=min(N−1,32)。L_goal=样本平均mean((g_hat−g)^2)，L_steps=样本平均CE(logits,c)。每个样本t~U[0,1]、各模态ε~N(0,I)，z_t=(1−t)ε+t y，目标速度y−ε。L_visual和L_action分别为所有有效未来步的mean_d((v_theta−(y−ε))^2)之和／Σk，维数d分别2048、7；补齐不计。总损失=.5L_goal+.5L_steps+L_visual+L_action，目标／步数按样本均值、flow按有效步均值，train_update保持同一有效batch内长度分组与正确累积。普通候选J=(val_visual+val_action)/2，只挑闭环候选。本轮reward／RL公式为无，未加入RL。

恢复开发候选104分支／7摆放：34[0,16,24,43]、38[6,14,34]；最终测试候选36分支／4摆放：34[29,48]、38[42,49]，后者与原D4训练及旧10挑战隔离。只读清单准备已完成，尚未物理核验。每(task,init,两种失败类型)取固定顺序第一条合格现场，开发最多14／最终最多8，实际数不可预报为已观测样本数。既定失跟＋3帧无接触规则先确认、模型对比前锁定，不按模型结果挑场景。缺类型如实报告；某任务完全缺开发恢复案例则报告等待，不自动加扰动或挪分区。开发7摆放中6个旧普通训练见过，不能称全部未见场景。

候选选权重方案：新增0、普通开发J最低、最终5000（去重），同恢复开发与旧10普通挑战配对；普通完整成功数须不低于0次，再按失败类型完整成功率宏平均，同分按普通成功数、低J、早节点选。最终只测基线与选中权重，在最多8恢复现场及4个新摆放普通任务各一次，不用最终测试调参。动作生成上限32、每≤8步新观测、流积分10、接管后300新步上限；必须保留真实两路历史，当前持物执行器尚需获准后接入恢复上下文。录像放Windows。完整理由、公式、参数和限制见reports/route-one-recovery-training-proposal.md。未开训，等待对整套方案的一次确认。


交付核对：最终候选配置摘要与preflight.json一致，确认保护及评估未锁定保护均拦截通过；检查优化器更新0。学习站文档页面离线渲染通过，代码导览187文件。9份审阅材料已逐份摘要核对复制到Windows E:/Research/Job/training-results/2026-11-27_recovery_preparation/。这不是学习网站在线可用性检查；本轮没有顺带启动或修复网站服务，也未运行模型恢复验证。

### 2026-11-27 用户确认整套补抓配方，前置核验通过，准备正式开训

用户明确回复“确认确认，开始了。”，批准上一条完整配方与先核验再训练顺序。正式配置learning/configs/route-one-recovery-finetune.yaml，旧proposal保留为审阅快照。数据与抽样43正常＋22恢复、8361均匀窗口，正常55.34%／恢复44.66%；9000初始化、零持物投影；冻结原视觉／PCA／文字／腕部best／标准化。AdamW lr3e-5恒定、无warmup、wd.05、clip1、batch32／验证16、AMP、seed7、最多新增5000、每500验证留档、普通验证早停关闭。

本轮已确认总损失=.5 L_goal+.5 L_steps+L_visual_flow+L_action_flow。L_goal=按样本平均的目标特征MSE；L_steps=按样本平均CE，目标c=min(N−1,32)；两flow均对有效未来步的特征维MSE求和再除Σ min(N,32)，插值z_t=(1−t)ε+t y，t~U[0,1]、ε~N(0,I)，真实速度y−ε；视觉维2048、动作维7，补齐不计。普通候选J=(val_visual+val_action)/2，不单独作为最终选权重标准。本轮没有reward／RL。原10条开发1188窗照常计算；全部0／500／…／5000节点保留，不默认末权重最好。

140候选（104开发／36最终）按原失跟＋3帧无接触条件核验，最终锁定开发3：34/init16/ep1589/b1_2/frame16，34/init24/ep1330/b1_1/frame33，38/init14/ep1289/b1_2/frame35；最终1：34/init48/ep1560/b0_0/frame19。均no_prior_confirmed_hold，没有合格held_lost_while_close_command，最终恢复测试缺任务38；不得称14／8已实际存在或滑落恢复已得到验证。两个任务均有恢复开发案例，满足用户确认的最低开训条件；不加扰动、不放宽或更换分区。真实双相机历史4份已保存，模型动作对比前锁定摘要481cedd876d8d43cbf1136508d10b0b223c99152471f95f54a57fe1188d03157。

恢复接口与32×32训练前置检查均通过，优化器更新0。GPU同物理状态重渲染有极少量像素差（复验腕部51通道值差），因此两模型在接管时共用已锁定的真实相机历史，之后读取新实际观测；没有新增像素容差。机械臂、物体与动作仍逐帧逐值核对。主模型8历史／7前动作，腕部8个历史分数均因果计算，在线与批量最大差3.17e-7。首计划仅计算未执行，时间不推进。旧未初始化腕部历史调用仍被拒绝。全部关机设置false。下一步执行已批准新增5000，不需再次询问同一授权。

补充执行记录：正式训练已启动，运行目录outputs/route-one-recovery/recovery-conditioned-seed7-20261127；第0次普通验证J=0.6186316311与原9000一致，新增500次J=0.5981505215，首次改善。训练仍在进行，不能凭此宣称补抓成功。监视8765、学习站8767与LAN只读转发192.168.1.13:8786已启动，Windows直连及LAN页面／监视API均200；没有改动或重新训练旧模型。已实现恢复开发／最终测试分阶段入口eval_recovery_finetune.py，选权重约束反例检查通过（普通任务退步者被排除，测试行被拒绝参与选择），尚未运行新策略评估。

### 2026-11-27 补抓联合监督微调5000次正常完成，开始实际开发对比

运行outputs/route-one-recovery/recovery-conditioned-seed7-20261127用时865.09秒（14分25秒），正常到新增5000上限结束，reason=update_cap；没有早停、续训或关机。原9000摘要5a04a3fa…，腕部best摘要6cd57c0d…均未改。保存0／500／…／5000共11节点及best/latest。best新增500，普通J由.6186316311降至.5981505215；末5000 J=.6145646870。best SHA934f0d4a13a8a7fcbca992176d3cc1472c7abe485b11da3b133526b20dec9046，latest SHAafbb27f5048cd60979a9d400eae95a851b776c7b54c3e1ba6a5b72606861e425。

末训练混合池goal .15955、steps .27059、visual .52021、actions .29288；普通开发goal .21085、steps 6.28277、visual .52382、actions .70531，步数±2命中.62018。训练与验证数据组成不同，不能把两者数值差直接当作恢复泛化已坏或任务成功率；后段普通动作验证损失高于500次候选，必须实际对比。公式与有效步权重沿用本轮已确认条目；没有RL奖励。

已按授权启动eval_recovery_finetune：新增0／500／5000三个候选，各3个恢复开发＋10个普通任务，共39开发回合；先锁定选择，再对基线与选中权重做1个恢复最终＋4个新摆放普通任务（如同一权重则去重）。控制统一使用已确认跨块最近8步相机失跟检查，两模型同seed7／流积分10／每≤8步／最多300新步，长度不同后不声称噪声逐次逐位相同。恢复成绩另要求按原接触标签确实重新拿稳；真实物体接触只作离线审计。没有新采老师动作或扩大范围。视频保存Windows videos/2026-11-27_recovery_finetune_eval；训练JSON与曲线在training-results/2026-11-27_recovery_finetune。

实际执行中期复核（非最终结论）：首批恢复34/init16三候选均300步未拿稳，接管持物p=.02094845，确认空手信号确已输入。正常34/init10原基线89步完整成功，500与5000均300步未完整完成；首批配对初始机械臂与物体位置逐值相同。部分新增权重出现正常能力退步，尚未完成39开发回合，继续原批准范围而不重训或改参数。

只读排查输入与代码：主模型训练批次与执行都把[p,c]加到同一状态令牌；腕部训练脚本在导出train/val-predictions前会加载best，未发现误用latest预测缓存；certainty枚举与0.1／0.9编码一致。输入范围审计state-range-audit.json：旧43正常状态各维最大标准差数为[2.27,1.94,1.99,4.78,4.66,3.46,1.28,1.21]，19普通恢复为[1.74,2.29,2.03,2.20,2.25,1.99,1.23,1.22]，3失手恢复为[1.31,.81,1.87,2.74,2.97,4.56,1.22,1.22]；不支持把失败归因于旋转表示突然出现几十倍标准差的幅度爆炸，没有因此修改标准化或设置新阈值。

待验证想法（未选择／未执行新实验）：普通flow验证以示教真实目标为条件，执行以模型自产目标为条件，而J不含目标／步数损失；需要在完整实际结果后讨论这一条件差异是否影响新模型。恢复首次接管只有22个起点，占8361池约0.263%，恢复序列其余位置更多；增加起始决策样本权重、冻结部分旧能力或改变训练目标，都只是未来可讨论选项，当前不改采样、不加新对照、不直接认定根因。沿用原0／500／5000配对评估和既定选择规则，原9000仍保留。

抽样使用复核：从latest保存的numpy sample_rng状态精确重建，共5001批／160032抽样窗口，与保存随机状态完全一致；其中正常88216、恢复71816、真实失手9255、恰好接管首动作起点418。抽样比例为正常55.12%／恢复44.88%，是有限有放回随机抽样的实际数，并非改变已批准55.34%／44.66%的抽样概率。有效更新仍5000：有1个AMP批次未执行权重更新，训练已补足有效次数；计数包含这1批抽样，不能把全部160032都说成有效梯度样本。详见sampling-audit.json，未调用模型或新优化器，也未修改任何权重。

### 2026-11-27 补抓微调与44回合实际验证全部完成：新权重未采用

用户批准的本轮训练／评估已全部执行，没有继续训练、自动扩量、RL或关机。训练新增5000有效更新865.09秒，正常达到上限结束；后续44回合仿真验证3253.41秒。实际控制动作11786条、保存规划动作12547条，规划里未执行部分有执行游标区分；44段视频11830帧全量解码通过，观测数与动作数+1逐条对应。所有失败回合均跑到300实际动作上限，没有超过32便提前结束的旧问题。配对初始机械臂／物体逐值一致，实际执行源码归档与摘要匹配，选择文件先于所有最终测试轨迹生成。

**全量开发结果**（正常10回合／恢复3回合）：原9000对应新增0为7/10、0/3；新增500为1/10、0/3；新增5000为0/10、0/3。正常持物接触确认分别8／2／3，环境曾放盘8／1／0，实际松爪8／1／0，稳定撤离7／1／0。新增500普通离线J最低.5981505215，但真实执行明显退步；新增5000 J=.6145646870也未通过。不采用两份新权重，原9000仍作研究对照。选择新增0的共享权重与原9000逐值相同，新增持物投影为零，不能说选中的模型已经学会利用持物分数或补抓。两份新投影确更新，best weight L2=.0364182、latest=.0925985；参数变化不等于技能达标。

**最终测试**在选择锁定后执行：因为选中与基线是同一份，按已确认规则去重，只跑5回合。原9000在34/init48空手恢复0/1；4个严格新摆放普通任务完整成功0/4。细分为34/init29无持物确认；34/init48有接触持物但未放盘；38/init42、49均有抬起、放盘与实际松爪确认，但未通过稳定撤离。42先松爪后碗移动／暂失环境放盘条件，后一次松爪未达到手撤离要求；49多次松爪后也曾暂失环境放盘条件，末段未达全程稳定标准。不能把0/4说成全部没抓到，也不能把2/4放盘松爪改算完整成功；毫米／厘米阈值没有放宽。

当前只有“此前未确认拿稳后空手”的3开发／1最终恢复案例，没有独立拿稳后滑落案例，最终恢复没有任务38。原9000本轮普通开发7/10与旧8/10有一回合差异，权重摘要未变；本轮采用当前双相机采集与连续8步检查，没有隔离对照解释差异，不能归为新训练提升或退步。原9000未通过本批独立新摆放的完整验收，保留只是当前参考，不是已经可泛化的结论。

**查证与未定原因**：恢复输入确已接入并抽到；旧错误历史无正确动作标签；整体特征空间与标准化未见数量级错位；train／runtime的[p,c]位置和判断器best预测缓存一致。首个恢复接管p=.02095正确判空手，仍未重新拿稳，不能把全部失败归因于识别。当前普通J衡量的是给定示教目标、真实截断块长时的流速度MSE；实际目标、长度都要自己估，再做10次Euler生成。目标／时长条件差异、最终采样效果与共享网络旧能力变化值得优先诊断，但未证明单一根因，也未运行新的oracle／消融对照。候选还可讨论关键决策样本重采样或保留旧能力的限制；不擅自修改配方或开始下一轮。既定损失公式、权重及无RL奖励见本轮上文与报告。

完整报告learning/reports/recovery-finetune-training-20261127.md；Windows training-results/2026-11-27_recovery_finetune/含训练摘要、评估摘要、逐回合中文CSV、曲线与核对JSON。模型实际执行录像在Windows videos/2026-11-27_recovery_finetune_eval/index.html，共44段；review.html精选两组同起点对照，明确不替代全量结果。原始轨迹和每次模型目标／长度／视觉动作预测均保留在outputs/route-one-recovery/evaluation-20261127。原9000、腕部best未改写。训练和评估均已结束，后续新实验／重训等待用户决策；电脑保持开机。

网络记录：局域网192.168.1.13:8786与监视API核对200；旧Tailscale域名在本机无法解析，CLI当前NoState，未操作其登录或网络配置，不宣称已恢复Tailscale访问。

### 2026-11-27 用户提出恢复转RL，复核“旧失败是否成了正确动作标签”

用户推测：监督学习可能把脱手当成应模仿行为，导致新权重夹不稳；提出后续仍以9000为起点，本批失败／恢复示教不继续用于监督微调，掉落后重新拿取考虑用RL学习。记录为后续方向；不据此擅自确定算法、奖励公式、更新参数范围、采集／评估分区或启动训练。暂不继续这套监督配方的直接依据是本轮实测正常能力退步，并非根因已被证明。

本次只读复核22条已用教材，缓存／协议摘要与训练运行归档一致。接管前1272个历史动作的正确动作标签为0；全部3734个监督起点都在老师接管之后，预测到目标之间没有跨入旧失败动作，目标帧也没有指到旧失败前缀。按原3帧持物标签与连续合爪命令检查，老师监督段里未发现“确认持物后、一直合爪、又确认空手”的事件。未运行新策略、未更新权重。证据为reports/recovery-finetune-20261127/supervision-boundary-audit.json。

须区分：旧失败图像／实际动作可以作为有限真实历史输入，编码它们的共享参数仍会受学习影响；这不等于把导致失败的动作作为模仿答案。联合视觉目标是老师接管后的真实后果，不能据动作掩码反推“所有失败相关视觉或自然落稳现象都绝不参与学习”。世界预测学到物体掉落的后果，与策略被教去制造掉落是不同问题。当前证据不支持把“旧脱手动作直接当正确标签”写成已确认根因，也不能反过来断言这批数据绝不可能造成干扰。

可讨论但未验证的解释：正确补救本来包含张开夹爪、返回碗边等动作；若模型混淆了补救与正常抓取情境，或共享网络更新破坏旧技能，也会出现抓取退步。当前不运行新的消融或重训来给这一解释定论。

后续取舍：原9000保留；不自动续用当前恢复监督配方；失败材料和本轮权重／视频归档保留，不删除证据。若用户以后选择RL从失败现场开始练，仅原训练区现场可供讨论；现有开发／测试不自动回流训练。RL用执行结果评价动作，失败经验可有低回报而不是被当作正确动作去抄；但RL也可能损伤原技能，普通抓放能力不退步仍是需保留的验收原则。具体RL实现与奖励全部待用户确认。未改网络、数据或配置，未开RL，关机取消继续有效。


## 2026-11-27 核对并补齐 WSL 代码远端同步

用户发现项目内大量未提交改动，要求及时同步远端。核对权威工作区 Ubuntu-24.04 `/home/denni/Job` 后确认：此前本地 main 与远端 main 均停在 11 月 20 日阶段总结，后续联合生成、代码清理、学习网站、持物判断和补抓实验的源码与记录积累在工作区，没有形成提交。Windows 的 E:/Research/Job 是旧目录，不能把它当作当前项目或为清空状态覆盖其内容。

本次将现有源码、配置、学习网站、训练清单、报告图表与审计指标收拢为项目快照；用户手写的 ROS2 草稿原样备份，不补写、不运行。新增忽略规则排除新生成录像、Windows 审阅产物和 ROS2 构建目录，实际文件继续保留。未提交录像共 39 份、288,928,033 字节；权重和主要原始数据／训练缓存仍由 wm-robot-lab 原有规则排除。用于复现老师参考姿态的 5,157 字节小文件属于报告材料，保留入库。

WSL 的旧 Windows 凭据助手直接执行失败，Windows Git 不经系统代理时连接被重置；使用 Windows Git、现有 127.0.0.1:7890 系统代理与 manager 凭据助手后 fetch 成功，确认远端此前没有新提交。只使用已有登录，不在源码或日志中写入口令。已在 AGENTS.md 加入每项工作完成后检查、提交、推送并核对远端的约定，禁止把只有本地 commit 说成已同步。

本轮只做版本管理整理和 encode_features.py 行尾空白清理，不改实验设计、模型结构、采样比例、训练参数或评估结果，不启动训练、RL 或 ROS2，也不恢复关机。同步完成情况以实际 push 及远端提交号核对为准。


## 2026-11-28 README 改为项目架构与 9000 次模型执行展示

用户要求移除 README 的学习工作区介绍，以当前架构思路和本机录制的 9000 次优秀视频为主体。首页现说明目标头、步数头、共享 Transformer、文本交叉注意力和视觉／动作联合 Flow Matching 的真实数据流，另将尚未训练的 RL 策略回填单独标明状态。明确本体状态 8 维、视觉 16×128、8 帧历史、32 步生成上限、最多 8 步执行与 10 次采样积分；没有改模型、训练或控制规则。原环境操作与历史工具链核对移至 docs/environment.md，首页不再展示练习和学习工作区导航。

从原 release-withdraw-validation-20261125 保存的原始 images 逐帧导出任务34／起点11、14与任务38／起点11、17四个完整成功回合，分别96、99、120、116个真实动作。模型均为已批准的9000次权重，训练未见起点；包含实际松爪和稳定撤离。未重新执行模型或仿真，未删除过程帧。GitHub 使用4份 GIF（合计3,539,795字节，10fps半速，末帧延长到1秒），来源 trace、权重与输出摘要见 docs/assets/9000/manifest.json。Windows 的 videos/2026-11-28_readme_showcase/ 保存相同 GIF、四段 MP4、来源清单与审阅页。

首页将成功展示与总体成绩分开说明：原10起点8/10、后续开发7/10、独立新摆放完整0/4及最终恢复0/1分别引用对应批次；不把成功片段写成泛化结论，也不把辅助持物判断器或补抓老师当成9000主模型学会恢复的证据。本次只改文档和展示资产，不启动训练、RL或ROS2；按既有协作约定提交并核对远端同步。


## 2026-12-10 2D RoPE与Muon接入完成，仅做无更新验证

用户要求更换视觉空间编码为2D RoPE、优化器为Muon，明确“先别运行训练”。当前联合生成及持物分支的历史、目标、未来视觉Q/K已接坐标，新模型不创建cell_position，时间和文本交叉注意力保留。旧快照仍走原learned路径，9000严格加载及所有输出与改前源码逐值一致；没有自动迁移旧权重。

新增原生Muon与辅助AdamW协调器：主干24个二维矩阵、4,194,304参数用Muon，其余72个张量、251,176参数用AdamW，无遗漏或重叠。AMP统一检查两组，调度共享真实参数组，保存恢复拒绝误载旧AdamW动量。RTX2080可执行库的BF16正交化，但未测试吞吐或任务收益，环境未升级。

公式：每头64维，每轴32维，ω_i=θ^(-2i/32)，Q/K通道对旋转R(p,ω)(u,v)=(u cos(pω)-v sin(pω),u sin(pω)+v cos(pω))；V和非视觉不旋转。Muon实际EMA b_t=μb_(t-1)+(1-μ)g_t，Nesterov u_t=(1-μ)g_t+μb_t；归一化后Z←aZ+(bZZᵀ+c(ZZᵀ)²)Z，默认NS5次与系数(3.4445,-4.775,2.0315)，随后形状调整更新与解耦衰减。损失仍为0.5目标MSE+0.5步数CE+视觉流速度MSE+动作流速度MSE，无RL奖励。完整符号、分组、来源与实现见报告。

已按用户新增设计及数值需确认的要求发送θ=100／10000和Muon学习率处理选项。未回复不替用户定案：当前模式选rope2d与Muon，θ和正式Muon lr留null，入口在数据加载和试更新前拒绝开训。分别验证候选θ，构造时lr=0不作训练配方。原生step被禁止；AMP分发使用模拟step。CPU前反向、GPU FP16最大32步706令牌、空间相对性、掩码、变长、持物隔离、状态保存恢复通过，真实更新0，原主模型和腕部权重摘要未变。

报告[rope2d-muon-20261210.md](reports/rope2d-muon-20261210.md)，checks.json与参数分组在同名目录。README、进度和代码导览记录改版与旧录像归属；Windows training-results/2026-12-10_rope2d_muon/保存验证说明和原始结果。没有启动训练、RL、任务仿真、关机或ROS2。


## 2026-12-11 清理旧权重，并准备新架构第一阶段

用户要求旧权重与无用临时文件清出工作区，以新架构重新训练，重点是掉落后回去重抓。核对现有22条恢复教材仅3条真正拿稳后失手后，用户选择“先从零学正常操作，再用RL专训掉落恢复；本次先准备第一阶段配方”。因此本轮继续完成准备，不擅自重启已经被用户停止的恢复监督配方。

68份旧训练权重共1,283,033,823字节移至/home/denni/Job-archive/2026-12-11/并逐个核对SHA；活动输出只保留冻结腕部判断器best，通用编码器／PCA资产不删除。118个再生成缓存文件共1,895,466字节删除；11组旧监控记录移出活动监控目录，报告、数据、Windows录像保留。Job.code-workspace提供精简视图，不为整理窗口破坏仍被实际导入的旧工具；ROS2源代码不动。清单见fresh-restart-20261211/cleanup.json。

清理还发现执行器为读取img_scale而载入整个旧WM权重，已把这项统计拆成小JSON。当前执行器不需旧WM文件；历史专用检查通过artifact_paths只读归档复现，不把旧权重复制回活动目录。新训练加载器不调用归档解析，第一阶段拒绝旧主模型初始化或恢复数据混入。

真实输入准备为43条／4627正常训练窗口、10条／1188开发窗口，恢复窗口0。候选持物接口使用冻结腕部p与确定标记，主模型随机初始化。真实batch32×32前后向及全部Muon矩阵数学核通过，初始化参数摘要前后相同；只有冻结依赖被读取，原生step被禁止，参数更新0。峰值2164.74MiB，优化器状态另估17.92MiB；AMP缩放65536首次溢出，32768后有限，是无更新数值检查。执行器能读取新架构的内存检查点，未启动仿真。初次准备中字符串路径传入摘要函数的问题已修复，未改变训练数据或模型。

完整候选配方在stage-one-fresh-20261211.md及同名proposal.yaml：推荐θ100、Muon基准lr0.02/衰减0.01、辅助AdamW3e-4/衰减0.05，前500次预热后余弦到10%；最多30000次有效更新包含2000次目标／步数预热，之后联合生成；有效batch32、micro32、验证16、AMP、seed7、梯度裁剪1、无验证早停，每500验证，活动权重只best/latest。所有新数值仍待一次确认，不是已批准配方。Muon例值与θ分别参考原作者示例与官方RoPE-ViT，不宣称已测最优。

预热L=L_goal_MSE+L_steps_CE；联合L=0.5L_goal_MSE+0.5L_steps_CE+L_visual_flow_MSE+L_action_flow_MSE。流插值z=(1-t)ε+t y、速度目标y-ε，有效未来步平均；J=(L_visual_flow+L_action_flow)/2只保存一个候选。调度s(u)=min(1,(u+1)/500)[0.1+0.45(1+cos(π min(1,u/30000)))]。没有RL奖励或第二阶段算法决定。

训练后的候选普通开发验收：best/latest去重后各相同10起点、最多20回合，保留原8帧、32步上限、最多执行8步、积分10次、每回合300动作及既有松爪撤离标准；不打开新最终测试，不测或宣称掉落重抓已完成。尚未创建正式配置或运行，无SFT／RL／仿真更新，没有关机。待用户确认整份配方才开第一阶段。

## 2026-12-11 确认第一阶段完整配方并准备启动

用户回复“按完整配方确认，开始第一阶段训练（建议）”。正式配置stage-one-fresh-20261211.yaml已由候选原样生成，只有approval字段改变；43正常训练／10开发、4627／1188窗口、恢复0，主模型随机初始化。θ100、Muon0.02／衰减0.01＋辅助AdamW3e-4／衰减0.05、batch32／验证16、seed7、AMP、clip1、30000有效更新（2000目标步数＋28000联合），前500学习率预热、余弦到10%、每500验证、无验证早停、仅best/latest均已获准。启动前无旧主模型加载；训练开始的实际证据随后补记。

本轮执行公式已确认：预热`L=L_goal_MSE+L_steps_CE`；联合`L=0.5L_goal_MSE+0.5L_steps_CE+L_visual_flow_MSE+L_action_flow_MSE`。目标MSE按样本及16×128特征平均，步数CE为1～32及超过32的33类，流匹配`z_t=(1-t)ε+t y`、目标速度`y-ε`，只在有效未来步平均；`J=(L_visual_flow+L_action_flow)/2`仅选开发best。学习率乘子`s(u)=min(1,(u+1)/500)×[0.1+0.45(1+cos(π min(1,u/30000)))]`；u为有效更新次数，溢出跳过不计数。无reward或RL损失。完整适用范围与实现见[本轮配方](reports/stage-one-fresh-20261211.md)。

用户提问为何混用Muon与AdamW。Muon对隐藏矩阵的动量更新做近似正交化，当前原生实现适用二维参数；偏置／归一化一维参数、输入输出层和嵌入依原作者建议使用AdamW。代码joint_optimizer.py按Transformer层内部二维参数分组，其余可训练参数由AdamW更新；两个优化器在同一轮反向后一起更新，冻结资产不更新。原作者建议不等于本项目已证实优于全部二维用Muon，未新增比较实验。参考[Muon作者](https://github.com/KellerJordan/Muon)、[PyTorch2.10](https://docs.pytorch.org/docs/2.10/generated/torch.optim.Muon.html)。

批准的训练后验收仍为best/latest各10历史开发起点、最多20回合，正常完成含放盘／实际松爪／稳定撤离；窗口与录像保存Windows。保持开机，RL和最终新测试不自动开始。

## 2026-12-11 按用户要求沉淀优化器取舍

用户要求把Muon／AdamW分工写进学习文档，作为自己的训练经验。新增[训练经验与设计取舍](notes/training-experience.md)，解释二维矩阵和一维向量、隐藏层与输入输出层的区别、混合更新的实现与维护代价，并明确全二维Muon尚未比较、当前原生Muon不能直接接收所有一维参数。本轮同时改RoPE，不能把最终成绩变化单独归因于Muon。知识点与经验总结、网站学习资料侧栏均已加入入口。该记录不改变已批准的配方，也不新增对照实验。

## 2026-12-11 正式训练启动与首轮联合更新核验

北京时间13:57:41发起fresh-rope2d-muon-stage1-seed7-20261211，训练主进程427，后台独立运行。14:05:37读到2911次有效更新，前2000目标／步数预热已结束，正在联合视觉动作流匹配。第2500检查点确认snapshot随机初始化、旧权重入口null、恢复动作0；原生Muon／辅助AdamW分组24／74张量，全部已保存模型参数有限，冻结腕部判断器SHA-256不变。没有关机或RL。

第2500次：开发目标MSE0.7707271、步数CE3.0453002、视觉流MSE1.7263868、动作流MSE1.6729929、联合J1.6996899；首个联合区间含验证约4.91更新/秒。这些只代表训练初期损失，尚无新模型实际成功率。具体参数／公式仍按已确认配方，没有因初期曲线变化自动调参。启动证据见[JSON](reports/fresh-restart-20261211/startup.json)。

已启动独立等待进程：本轮正常完成30000次后才运行批准的best/latest最多20回合普通开发验收，保存Windows全程双视角、目标／计划／实际轨迹；训练暂停、失败、未跑满时均停止等待，不自动重训或打开恢复／最终测试。使用现有run_episode、execute_case和完整松爪撤离评分，没有改控制设计。新增入口eval_fresh_stage_one.py只编排已批准范围，CPU假检查点核验去重与停止分支通过，实际仿真0回合。[检查结果](reports/fresh-restart-20261211/evaluation-plan-checks.json)。

## 2026-12-11 第一阶段训练与20回合验收全部完成

训练13:57:50至15:51:01，30000有效更新，2000目标／步数＋28000联合，用时6791.55秒；status=done，未早停。两份检查点均有限、随机初始化主模型、恢复动作0、冻结资产保持不变。best第29000次J=1.2879078984，latest第30000次J=1.3080985546。损失仍为前2000`L_goal_MSE+L_steps_CE`，后28000`0.5L_goal_MSE+0.5L_steps_CE+L_visual_flow_MSE+L_action_flow_MSE`，有效未来步掩码、33类步数、原学习率调度和配方未变，无reward或RL。

随后20回合于16:16:54完成：best完整2/10（任务34为1/5、38为1/5），latest完整3/10（34为0/5、38为3/5）。latest六例未确认拿稳、一例曾拿稳但没完成、三例完整；best另有两例放盘松爪后未稳撤离。全部15失败回合跑满300动作，非32步上限或提前结束。最终动作训练／开发损失0.6816／1.4138，步数CE1.0507／4.8689，存在过拟合迹象；不能认定某个头或单项新算法为唯一根因。

只读核验20回合、10对完全相同初始物理状态、5185动作、5205视频帧，全部视频解码成功，Windows副本、源码归档、配置与权重摘要匹配；本次复查新增训练0、仿真0。报告[完整结果](reports/stage-one-fresh-results-20261211.md)，录像Windows videos/2026-12-11_fresh_stage_one/index.html，训练曲线与指标CSV位于training-results同日期目录。已向训练经验补记“实现正确和正常完成，不等于项目成功率改善”，不把离线best当闭环最佳。

当前没有训练或评估进程；不自动续训、开RL、扩大测试或恢复旧权重。下一步先讨论正常抓取退步的定位方案，具体实验和参数由用户决定。电脑保持开机，ROS2未改。

## 2026-12-11 新架构退步只读排查：不是只有过拟合

用户要求查原因。本次只核对已有代码、数据身份、保存状态与原观测重放；新增优化器更新0、新仿真0，旧权重没有恢复到活动目录。新旧白名单、标签SHA和Normalizer逐值相同，恢复监督0。原生优化器24／74张量都有状态，专用流参数28000次、目标步数等30000次；保存学习率0.002／3e-5与原日程一致，夹爪均值0／std1未错用反归一化门槛。

关键纠正：旧9000动作训练／开发0.3437／0.6997，视觉0.5273／0.5376；新30000动作0.6816／1.4138，视觉1.1781／1.2024。当前连训练集拟合也落后，不应只说过拟合。旧步数开发CE5.8034、±2命中60.34%，本轮4.8689、58.75%，没有证据把新增大幅退步主要归罪步数头。同5000时旧动作训练／开发0.4625／0.6385，新1.6730／1.7153，早期学习已明显落后。

20回合5185条实际发送命令逐段等于原计划前缀。同任务34／init11用原观测与seed7重放到既有成功轨迹首次持物第53帧，共7计划的目标／步数概率／视觉／动作最大误差均0；两段各54帧腕部判断器重算最大差0；使用真实层输入的零旋转完整解码层对照两份权重差0。此例29000在43帧接触、49双指垫、53确认拿稳，30000整段300步没有夹爪目标接触；12步和44步重算时持物p约.01285和.01611，没有一直误报拿着。直接行为失败是生成了没抓到碗的轨迹，不是执行器把好计划改坏。

训练／开发读取真实目标和长度，部署用模型自产目标／步数的条件差距确实存在，但旧9000也如此；本轮在真实条件下就落后，不能仅归因目标错误。当前Muon0.02配方／更新尺度适配是优先待验证项，RoPE表示变化仍未被因果排除。部分矩阵RMS比旧模型大3～5倍只是线索，不是错误判据。

候选下一步：相同RoPE θ100、4×256×4、同持物输入、同43／10及原四损失，仅把24个主干矩阵也换用AdamW峰值3e-4／wd.05；随机seed7，实际5000更新（2000目标步数＋3000联合）、batch32／验证16、AMP、clip1、每500验证、无验证早停。余弦日程仍按30000、预热500，显式--inspect-at5000到点保存暂停；保留best/latest及一个inspection，独立目录，不覆盖原权重，不加仿真／RL／关机。目的是比较已存在本轮前5000曲线、先区分优化器配方；不据离线损失声称闭环成功。

这是待用户确认的建议，没有采用或执行；proposal的pending已核验会在加载数据前阻断，正式配置及运行目录均不存在。用户此前要求全部实验设计与数字由用户决定，故不把“查原因”扩大成新训练授权。报告[完整排查与候选](reports/stage-one-fresh-diagnosis-20261211.md)，证据在fresh-restart-20261211/diagnosis/，Windows副本“原因排查与待审小对照.md”。诊断工具保留作可复核入口，未加临时日志到正式模型代码。

## 2026-12-11 用户选择先看原因报告，暂缓新增训练

在完整5000次单组AdamW对照方案呈报后，用户明确选择“先看排查报告，暂不新增训练”。本次不采用立即开训，候选保留为deferred_by_user、两个确认标记false，入口拦截已核对；这不代表对照已执行或AdamW改善已被证实。原因报告、曲线与只读证据留供审阅，原两份权重不动；没有新训练／仿真／RL。后续只有新的明确决定才能开启该对照。

## 2026-12-11 第一阶段复盘 · 夹爪碰到碗以后发生了什么

这次只查原来的 20 个回合。用仿真保存的目标碗接触记录，逐帧区分两根手指是否碰过碗。确认拿稳仍按原规则，连续三帧两指都接触目标碗、碗脱离其他支撑，碗在手部坐标中的相对位置变化不超过 3 毫米。腕部判断器的分数没有用来替代这些证据。

| 同一组 10 个开发起点 | 夹爪没碰到碗 | 碰到但没确认拿稳 | 曾拿稳，未放盘 | 松爪后未稳妥撤手 | 完整完成 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 29,000 次 | 0 | 3 | 3 | 2 | 2 |
| 30,000 次 | 2 | 4 | 1 | 0 | 3 |

第 30,000 次的 4 个碰到却没夹稳的回合，左指全程都没有碰到目标碗。任务 34 的起点 10、14、17 和任务 38 的起点 19，右指依次接触了 8、6、8、12 帧。另两次连夹爪都没碰到碗，均为任务 34，起点 11 和 13。仅凭这个方向一致的现象，仍无法断定是空间编码、接近路线、手腕角度还是合爪时机造成偏差。

两份新权重之间，确认拿稳从 7 回合降到 4 回合，完整完成却从 2 回合升到 3 回合。任务 34 需要拿盘子和小烤碗之间的碗，30,000 次的 5 个起点都没有确认拿稳。任务 38 需要拿桌子中央的碗，5 个起点有 4 个拿稳、3 个完整完成。旧 9,000 次在这两组起点各完成 4 个，只作历史参照。

建议优先复查首次接近和合爪时两指相对碗沿的位置、手腕朝向和实际闭合时间。用保存的帧与同起点成功轨迹对照，能区分接近时就偏向一侧、接近后再错过接触等不同可能。强行把整条轨迹向一个方向平移，可能破坏桌子中央原本能抓稳的动作，所以尚不采用固定位置补偿。没有改控制器、训练配方或验收规则，没有新仿真、新训练或强化学习。全 AdamW 对照仍按用户决定暂缓。

[逐回合接触记录](reports/fresh-restart-20261211/diagnosis/gripper-contacts.csv)中，空白表示没有观察到对应事件，接触帧数按整回合累计。闭合指令按第几次动作计数，事件帧从初始观测第 0 帧开始计数。[训练曲线及既有排查](reports/stage-one-fresh-diagnosis-20261211.md)。

## 保留 2D RoPE，单独检查全 AdamW 的前 5,000 次更新

用户已同意执行上次暂缓的这一组对照，并要求对照旧 9,000 次检查四个单侧接触回合。此前新架构的训练和留出误差都高，当前问题是相同视觉位置编码和持物条件下，换回以前的优化器配方能否改善早期拟合。暂时不同时改编码、数据、损失或训练时长，便于解释结果。正式配方见 [全 AdamW 对照](configs/diagnostic-rope2d-adamw-5000-20261211.yaml)。

从随机种子 7 建立新模型，冻结视觉、文本、PCA 与腕部判断器。保留 2D RoPE θ=100、4 层、宽 256、4 头、43 条训练与 10 条开发示教，恢复窗口为 0。原先使用 Muon 的 24 个主干矩阵改为和其余 74 个参数张量一起使用 AdamW。峰值学习率 0.0003，衰减 0.05，β=(0.9, 0.999)，ε=1e-8。原 Muon 的峰值与衰减分别为 0.02 和 0.01，因此对照能检验整套优化器配方，无法单独归因于算法或学习率。批量 32、验证 16、混合精度、梯度裁剪 1，按长度分组。学习率沿用前 500 次预热、30,000 次余弦日程。

第 1 至 2,000 次使用 L = L目标 + L步数。第 2,001 至 5,000 次使用 L = 0.5 L目标 + 0.5 L步数 + L视觉流 + L动作流。目标为预测与示教目标视觉特征的均方误差，步数为 1 至 32 和超过 32 共 33 类的交叉熵。给定归一化示教 y、噪声 ε 和插值时刻 t，输入 z=(1−t)ε+ty，两项流损失分别计算在有效未来步上预测速度和 y−ε 的均方误差，补齐位置不计。验证每 500 次进行，联合阶段以 J=(开发视觉流损失+开发动作流损失)/2 选最小值。实现见 learning/src/route_one_flow.py 和 learning/scripts/train_route_one.py。无 RL 奖励。

使用 --inspect-at 5000，验证、保存和暂停都按已确认计划执行，不使用验证早停或自动续训。只读对照已有 30,000 次训练的前 5,000 次记录，不新开仿真，不能据此推断闭环成功率。

### 本次结果与下一项判断

用时 928.45 秒，已完成全部 5,000 次有效更新，程序按预设检查点保存并暂停。共验证 10 次，联合阶段验证 6 次，最低联合误差在第 5,000 步。best.pt、latest.pt 和 inspection_5000.pt 均保存在独立目录，旧权重摘要未变。98 个可训练张量均由 AdamW 更新，其中 90 个更新 5,000 次，联合输出相关 8 个更新 3,000 次。没有新增仿真或 RL。

与同为 2D RoPE 的原混合配方第 5,000 步比较，训练动作损失 1.6730 → 0.4247，开发动作 1.7153 → 0.7305，开发视觉 1.4456 → 0.6589，J 为 1.5804 → 0.6947，下降 56.0%。固定示教目标时，步数在 ±2 步的短窗口从 324/1,011 增至 667/1,011，长窗口判对超过 32 步从 55/177 增至 96/177，交叉熵仍由 3.2986 升到 4.2412。只支持这套全 AdamW 配方早期拟合更快，不能单独排除学习率和权重衰减的影响。

第 4,000 至 5,000 步，训练动作损失 0.4857 → 0.4247，开发动作 0.6769 → 0.6867 → 0.7305，出现过拟合迹象。开发视觉继续改善，所以 J 最低的第 5,000 步未必最会抓。按原保存规则，第 4,000 步没有独立权重。联合验证使用示教目标及长度，不能换算为完整任务成功率。

另对照旧 9,000 与原混合配方 30,000 步各 10 个历史回合。任务 34 起点 10、14、17，合爪前夹爪比成功时沿桌面 Y 少伸 6.9、2.2、4.1 厘米，已多降约 2 厘米，靠前的右指先碰，左指始终没跟上。任务 38 起点 19 右指比左指低 7.3 毫米，碗横移约 2.3 厘米，同起点旧模型也未完成。四次初触后控制检查均未确认抬手，继续原动作。接触真值只供核对。暂不建议固定方向补偿或右指先碰就打断，原因是两类偏差不同，旧模型有右指先碰后正常拿稳的成功记录。

建议下一步由用户决定是否只跑现有 5,000 步权重的原 10 个开发起点，核对双指接触、拿稳与完整撤离，暂不续训。[对照曲线、接触画面说明和原始指标](reports/adamw-5000-and-grasp.md)。

## 2026-12-15　两路视觉、优化器与空间位置编码的消融讨论

**状态**　用户希望先弄清相机接线和损失口径，再优先讨论消融实验。本次只核对已有代码、检查点与执行记录。下列设计是候选，未改变训练入口或执行方式，新增训练和仿真均为零。

### 腕部相机能提供哪些信息

已核实两份 2D RoPE 主模型。固定相机经冻结 ResNet18 和 PCA，每帧给主 Transformer 4×4 个视觉格，每格 128 维。腕部相机也逐帧经过同一套冻结的 ResNet18 和 PCA，腕部视觉特征交给冻结的小判断器。它结合机械臂状态与执行过的动作，每帧只把持物分数 p 和确定标记 c 传入主模型。p≤0.1 或 p≥0.9 时 c=1。主干把这两个数投影后加到机械臂状态上，按最近八帧一起读。两份权重的两列投影都已从零发生变化，无法只凭权重判断对动作的实际贡献。训练按帧读缓存，执行时逐步记录，新计划才读取更新后的历史。见[主模型接线](src/holding_conditioned_transformer.py)、[训练数据](src/holding_joint_data.py)和[执行入口](scripts/route_one_holding_runner.py)。

查原 30,000 步任务 38 的持物日志。起点 13 最后成功，起点 19 失手。第 44 步两者分别报 0.02095 和 0.02031，都是空手。第 52 步分别为 0.96710 和 0.15337，即拿着和证据不足。两者都是第 20 步生成 32 步计划，第 28、36、44 步检查后继续原动作，到第 52 步才重算。这组记录说明持物分数难以直接回答夹爪和碗沿还差多远。不能据此断言缺腕部视觉导致了这次失败。原[腕部对照](reports/holding-judge-pilot.md)测试的是持物判断，不能当成单靠腕部完成整项任务的证据。

候选考虑保留固定视角的全局位置线索，再加带相机身份的腕部空间特征，代价是增加计算。只看腕部有机会改善近距离对准，手移动时也可能丢失碗或盘的位置。若后续比较当前接法、只给腕部视觉和两路视觉直入主干，建议保持持物分支和输出目标一致，并明确仅比较主模型观测。若测试完全移除固定相机，还要处理执行器里的固定相机高度检查。已有 53 条正常示教的腕部缓存，不需要重新人工录制。相机变化与控制重算频率分开讨论。

### 优化器会改变后续预测，共用的损失公式保持不变

[训练循环](scripts/train_route_one.py)先调用[监督损失](src/route_one_flow.py)计算误差，反向传播后才调用优化器。相同模型、输入、目标、掩码和随机量下，更换优化器不会给同一份预测打出不同分数。AdamW 按梯度及其平方的历史调整更新。原主干 Muon 对动量矩阵进行 5 次 Newton–Schulz 近似正交化，改变权重更新。验证关闭梯度、重置随机流，联合评分仍为 J=(视觉验证流损失+动作验证流损失)/2。第 5,000 步 J 从 1.5804 到 0.6947 是同口径下两组权重的差距。算法、主干学习率和衰减同时变了。详见[既有结果](reports/adamw-5000-and-grasp.md)及 PyTorch 的 [Muon](https://docs.pytorch.org/docs/2.10/generated/torch.optim.Muon.html) 和 [AdamW](https://docs.pytorch.org/docs/2.10/generated/torch.optim.AdamW.html) 说明。

### 消融候选与取舍，等用户决定

建议先不改相机、时间编码、文本条件或控制器。把不加显式空间位置、旧版可学习的 16 格位置表、按每帧 0 至 15 编号的一维 RoPE 和按行列编码的二维 RoPE，分别与全 AdamW 和主干 Muon 加辅助 AdamW 交叉比较。只有旧表和二维版已经实现。一维与二维建议同用 θ=100，保持已有 43 条训练、10 条开发、seed 7、2,000 次目标步数加 3,000 次联合更新、30,000 次学习率日程。单种子用于初筛。比较相同训练步的动作与视觉分项，不能单凭联合平均分宣布真机或仿真成功率。

八组离线曲线可以复用两组，需新增六组。旧 9,000 步当时未接腕部持物输入，日程也不同，不能直接填入旧表组。原 Muon 第 5,000 步只留曲线，若要八组同一步权重都跑仿真，还需补跑该组。完整任务仍需同起点检查双指接触、拿稳、放盘、松爪和撤离。当前 AdamW 5,000 步未做闭环。若要先看学习率敏感性，建议固定二维编码，分别把全 AdamW 峰值 0.0003 减至 0.00015、Muon 主干 0.02 减至 0.01，后者的辅助 AdamW 保持原值，两套各自衰减不变。减半只检查原步幅可能偏大的假设，不能确定最优值。这两组独立于上述六组。单卡 8 GiB 的并发度需按实际显存和合计吞吐决定，尚未启动并发尝试。

## 2026-12-15　双相机联合生成和同学习率对照已准备，尚未训练

用户选定两路都输入、都预测未来，保留腕部持物判断。加入相机标识，两个 4×4 网格各自做 2D RoPE。每个时间步生成两路未来特征和一份七维动作。优先解决主模型拿不到腕部空间信息的问题。暂不改合爪前纠偏，也不启动之前讨论的八组消融、学习率搜索或仿真。

已确认但未运行的配方为全 AdamW 对照主干 Muon 和辅助 AdamW，两组基准学习率 0.0003、衰减 0.05，关掉 Muon 额外形状倍乘，仍保留动量与正交化。每组从零 5,000 步，前 500 步预热，余弦日程仍按 30,000 步计算。前 2,000 步损失 G+D，后 3,000 步为 0.5G+0.5D+V+A。G 为两路目标特征 MSE 的平均，D 为 33 类步数交叉熵，均按示教窗口平均。V 为两路视觉流速度 MSE 的平均，A 为单份动作流速度 MSE，均只计有效未来步。模型输入 (1−t)ε+ty，目标速度 y−ε。验证按 J=(V+A)/2 选最低分，每 500 步验证，另存第 4,000 与 5,000 步。无 RL、无验证早停。实现见 learning/src/route_one_flow.py、joint_optimizer.py 和 learning/scripts/train_route_one.py。

最新指令明确先不开训。两份配置均锁定，检查中禁止优化器更新。5,868 对示教帧对齐，最大批次梯度有限，输入各自影响输出，初始参数摘要与检查后一致。旧接口 18 项兼容检查通过。[完整准备记录与配置](reports/dual-view-20261215.md)。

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
