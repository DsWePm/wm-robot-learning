# 学习网站与训练监视

[返回代码导览](overview.md)

这些文件维护学习站点、架构图、历史训练曲线和监视服务。网站读取已有文档和指标；打开页面本身不会启动训练。

## build_code_guide.py

位置：`learning/scripts/build_code_guide.py`。

生成学习网站的代码导览，列出用途、依赖、函数入口和清理记录。

[查看代码原文](../../scripts/build_code_guide.py)

函数入口：

- `code_files`：枚举自己维护的代码，排除数据、输出、第三方依赖与缓存。
- `group_for`：按位置和实际用途选择分组，不改变代码存放路径。
- `describe`：从中文文件头提取用途，保留 Python 语法树以读取函数说明。
- `imported_modules`：读取项目内部直接导入关系，不执行被分析的模块。
- `function_rows`：列出公开函数和类方法说明，省略内部注册的嵌套检查函数。
- `source_link`：生成相对于导览的源码链接，由网站转换为可访问的原文地址。
- `make_group`：生成一组代码的逐文件说明、直接依赖和关键函数列表。
- `main`：扫描代码并更新侧栏所引用的导览，同时保存覆盖清单。

## monitor_page.html

位置：`learning/scripts/monitor_page.html`。

显示训练队列、运行状态和曲线；本机允许既有训练控制，远程代理展示只读页面。

[查看代码原文](../../scripts/monitor_page.html)

## monitor_server.py

位置：`learning/scripts/monitor_server.py`。

提供本机训练监视接口，读取指标、检查进程并处理已有的暂停与恢复控制。

[查看代码原文](../../scripts/monitor_server.py)

直接依赖：`learning/src/run_monitor.py`。

函数入口：

- `pid_alive`：回收已结束子进程，并检查给定进程编号是否仍存在。
- `read_metrics`：读取某次运行的 JSONL 曲线，忽略尚未写完整的记录。
- `gpu_info`：读取显卡名称、利用率和显存信息，失败时返回可展示的缺省状态。
- `state`：汇总现有运行、队列、进程和 GPU 信息为监视页面的数据响应。
- `control`：返回 (HTTP 状态码, 给网页看的说明)。
- `Handler.do_POST`：校验本机控制请求及令牌，执行既有暂停或恢复操作。
- `Handler.do_GET`：提供监视页面、运行状态和单次运行曲线。
- `Handler.log_message`：抑制高频轮询产生的默认 HTTP 访问日志。
- `import_wm_log`：把 train_wm.py 接入记录器之前的文本日志转成监视数据（一次性）。
- `main`：组织本文件执行流程：提供本机训练监视接口，读取指标、检查进程并处理已有的暂停与恢复控制。

## curves.js

位置：`learning/site/curves.js`。

读取历史扩散训练曲线，绘制种子切换、全程与末段放大视图。

[查看代码原文](../curves.js)

## graph-data.js

位置：`learning/site/graph-data.js`。

保存两条当前路线的节点、连线、布局和说明文字，供架构交互页面读取。

[查看代码原文](../graph-data.js)

## index.html

位置：`learning/site/index.html`。

架构总览的页面片段，提供路线切换、节点图画布、播放按钮和说明区域。

[查看代码原文](../index.html)

## lan-proxy.mjs

位置：`learning/site/lan-proxy.mjs`。

在 Windows 上把指定局域网地址的只读请求转发给 WSL 学习网站，限制来源子网。

[查看代码原文](../lan-proxy.mjs)

## layout.html

位置：`learning/site/layout.html`。

学习网站的公共页面模板，由服务端填入标题、侧栏、正文和脚本。

[查看代码原文](../layout.html)

## navigation.js

位置：`learning/site/navigation.js`。

管理响应式侧栏的展开状态，并兼容旧页面锚点。

[查看代码原文](../navigation.js)

## serve.py

位置：`learning/site/serve.py`。

提供学习网站、Markdown 文档、代码原文和只读训练监视代理。

[查看代码原文](../serve.py)

函数入口：

- `source_path`：解析并校验仓库资源路径，只返回白名单目录中允许公开的文件。
- `source_url`：把 Markdown 相对链接转换为本站文档或原文地址，保留外部链接和锚点。
- `render_link`：渲染 Markdown 超链接前，按当前文件位置修正目标路径。
- `render_image`：渲染 Markdown 图片前，把相对图片路径改为本站资源地址。
- `render_markdown`：读取 Markdown，生成标题锚点、表格和可导航的 HTML 正文。
- `nav_link`：生成一个侧栏链接，并在当前页面链接上标记选中状态。
- `nav_group`：生成可展开的侧栏分组，按当前页面决定是否展开。
- `sidebar`：组织架构、课程、代码导览和资料入口，保持当前分组可见。
- `page`：把正文和侧栏填入共用页面模板，返回 UTF-8 网页字节。
- `document_page`：把独立章节或仓库笔记渲染为完整网页，添加路径导航。
- `diffusion_curves`：读取历史扩散 CSV 曲线并转换为前端绘图所需的数据。
- `StudyHandler.respond`：发送带长度、编码类型和缓存约定的 HTTP 成功响应。
- `StudyHandler.serve_file`：读取允许的文件并发送匹配的内容类型。
- `StudyHandler.serve_monitor_data`：代理本机监视服务的只读数据，移除远程页面不需要的队列命令信息。
- `StudyHandler.do_GET`：按主机白名单和路由处理页面、资源与只读监视请求。

## site.css

位置：`learning/site/site.css`。

定义学习网站的统一配色、侧栏、文档、架构图与移动端布局。

[查看代码原文](../site.css)

## site.js

位置：`learning/site/site.js`。

绘制学习网站的架构节点与连线，控制逐步播放、路线切换和节点详情。

[查看代码原文](../site.js)

## svg.js

位置：`learning/site/svg.js`。

创建带命名空间和属性的 SVG 元素，供架构图与训练曲线共用。

[查看代码原文](../svg.js)
