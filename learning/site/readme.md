# 世界模型学习网站

在 WSL 终端运行：

~~~bash
cd ~/Job/wm-robot-lab
bash scripts/run.sh python ../learning/site/serve.py
~~~

用 Windows 浏览器打开 [学习网站](http://127.0.0.1:8767/)。服务使用项目环境中的 markdown-it-py，只监听本机。关闭进程或重启 WSL 后，重新运行以上命令即可启动。

## 维护内容

- 架构总览的页面在 `index.html`。节点摘要、连线和各节点的章节链接在 `graph-data.js`。
- `topics/` 下每个 Markdown 文件对应一个独立章节。增删章节时同步更新 `serve.py` 里的侧栏目录。
- W6 的曲线直接读取 `wm-robot-lab/outputs/wm-v1/curves/diffusion_seed*.csv`。
- 侧栏「学习资料」直接渲染仓库的进度、设计、笔记和报告。更新原文后刷新网页即可看到。
- 侧栏「训练监视」通过本站的 `/monitor/` 查看队列、运行和曲线。原监视服务在 WSL 的 8765 端口提供数据。本机需要暂停或恢复训练时，打开[本机训练控制台](http://127.0.0.1:8765/)。

## 从其他设备访问

WSL 里的站点继续监听 `127.0.0.1:8767`。启动命令可多次加 `--allow-host`，分别写入 Windows 的局域网 IPv4、Tailscale IPv4 和 Tailscale 主机名。训练监视服务用 `bash ~/Job/learning/scripts/monitor.sh` 启动。

- 局域网使用 Windows 主机的 IPv4 和 8786 端口。在 Windows PowerShell 中运行 `node.exe <lan-proxy.mjs 的 WSL UNC 路径> <局域网 IPv4> <网络前缀长度>`，例如掩码为 255.255.255.0 时填写 24。转发只监听指定地址，并只接受同一子网的访问。
- Tailscale 登录后，在 Windows 运行 `tailscale.exe serve --bg --http=8766 http://127.0.0.1:8767`。同一尾网的设备使用命令显示的站点地址。

两个入口都打开同一个学习站点，远程训练监视提供只读数据和曲线。局域网转发进程、WSL 的学习网站和训练监视服务都需要保持运行。

## 代码导览维护

侧栏的「代码导览」按当前路线、探测、历史实验、练习、网站和环境分组。每个文件列出中文用途、直接依赖及函数说明，源码可以从对应页面打开。

新增代码或修改文件头、函数说明后，在项目环境运行：

~~~bash
cd ~/Job/wm-robot-lab
bash scripts/run.sh python ../learning/scripts/build_code_guide.py
~~~

生成器只解析文本与语法树，不导入训练模块，不启动训练或仿真。生成内容在 site/code，删除与保留说明由 cleanup.md 单独维护。

当前后端使用 8767，外部 Tailscale 地址仍使用 8766。Windows 的 Tailscale 在镜像网络下占用 8766 时，WSL 再绑定同号端口会失败，因此后端与外部入口分开使用端口。局域网入口继续使用 8786。
