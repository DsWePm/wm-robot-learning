"""提供学习网站、Markdown 文档、代码原文和只读训练监视代理。"""
import argparse
import csv
import html
import json
import mimetypes
import re
from collections import Counter
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit

from markdown_it import MarkdownIt

SITE = Path(__file__).resolve().parent
ROOT = SITE.parents[1]
MONITOR_PAGE = ROOT / "learning/scripts/monitor_page.html"
CURVES = ROOT / "wm-robot-lab/outputs/wm-v1/curves"
ASSETS = {"site.css", "site.js", "curves.js", "navigation.js", "graph-data.js", "svg.js", "mark.svg"}
SOURCE_TYPES = {".py", ".md", ".sh", ".ps1", ".toml", ".yaml", ".json", ".csv",
                ".png", ".jpg", ".jpeg", ".webp", ".svg", ".mp4", ".js", ".mjs", ".html", ".css"}
SOURCE_FOLDERS = ("learning/", "wm-robot-lab/reports/", "wm-robot-lab/scripts/")

TOPIC_GROUPS = (
    ("routes", "当前开发路线", (
        ("route-3", "", "联合生成"),
        ("policy-loop", "", "RL 策略回填"),
    )),
    ("world-model", "世界模型学习笔记", (
        ("w1", "W1", "序列与注意力"),
        ("w2", "W2", "视觉特征与 PCA"),
        ("w3", "W3", "前瞻的时间尺度"),
        ("w4", "W4", "共享 Transformer"),
        ("w5", "W5", "意图头"),
        ("w6", "W6", "动力学与画面解码"),
        ("w7", "W7", "联合训练与早停"),
        ("w8", "W8", "教师强制与滚动"),
        ("w9", "W9", "预测可信度"),
    )),
    ("control", "策略与控制", (
        ("policy", "", "前瞻策略与动作块（历史设计）"),
        ("execution", "", "机械臂闭环"),
        ("bc", "", "行为克隆基线"),
        ("rl", "", "强化学习与奖励"),
    )),
    ("experiments", "数据与实验", (
        ("data", "", "示教与扰动分支"),
        ("evaluation", "", "世界模型离线评估"),
        ("comparison", "", "策略闭环对照"),
    )),
)
TOPIC_SECTIONS = {
    slug: (group_id, group_title)
    for group_id, group_title, topics in TOPIC_GROUPS
    for slug, _, _ in topics
}
LIBRARY = (
    ("notes/training-experience.md", "训练经验与设计取舍"),
    ("reports/stage-one-fresh-20261211.md", "当前从零训练：完整已确认配方"),
    ("reports/recovery-finetune-training-20261127.md", "补抓微调训练与实际执行结果"),
    ("reports/route-one-recovery-training-proposal.md", "补抓微调：已确认配方与评估范围"),
    ("reports/recovery-teacher-repair-20261127.md", "修复老师：原三例旧新对照"),
    ("reports/recovery-expansion-20261127.md", "失败重抓示教扩充与审阅"),
    ("reports/recovery-teacher-pilot.md", "自动补抓老师：两个任务样片"),
    ("reports/route-one-release-subgoals.md", "松爪与安全撤离关键点"),
    ("reports/route-one-placement-diagnosis.md", "7500 与 11500 失败调查"),
    ("progress.md", "项目进度"),
    ("reports/wm-design-overview.md", "WM v1 设计总览"),
    ("reports/wm-design-draft.md", "WM v1 设计草案"),
    ("exercises/notes/wm-v1.md", "WM v1 训练笔记"),
    ("reports/wm-v1.md", "WM v1 实验报告"),
    ("exercises/notes/knowledge-summary.md", "知识点与经验总结"),
    ("exercises/README.md", "学习地图与练习"),
    ("exercises/notes/concept-flow-matching.md", "Flow Matching 讲解与练习"),
    ("exercises/notes/concept-dreamzero-keypoints.md", "DreamZero、动作块与关键点"),
    ("logbook.md", "实验日志"),
)
CODE_GUIDES = (
    ("overview", "代码目录总览"), ("current", "当前训练与执行"),
    ("diagnostics", "探测与数据检查"), ("history", "历史实验复现"),
    ("exercises", "练习文件怎么用"), ("website", "学习网站与监视"),
    ("environment", "启动与环境"), ("cleanup", "本轮删除与保留"),
)

DIFFUSION_CHART = """<figure class="curve-panel" aria-labelledby="curve-caption">
  <figcaption id="curve-caption">三个扩散种子的验证去噪损失</figcaption>
  <div id="curve" class="curve" aria-busy="true"><p>正在读取 WSL 的训练曲线…</p></div>
  <p class="curve-note">每 500 步记录一次。缩放到训练末段时，纵轴随所选范围调整。</p>
</figure>"""


def source_path(relative):
    """解析并校验仓库资源路径，只返回白名单目录中允许公开的文件。"""
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        return None
    name = path.relative_to(ROOT).as_posix()
    if any(part.startswith(".") for part in Path(name).parts):
        return None
    if name in {"README.md", "world-model-roadmap.html", "start-wm-lab.ps1", "wm-robot-lab/pyproject.toml"}:
        return path
    if name.startswith(SOURCE_FOLDERS) and path.suffix in SOURCE_TYPES:
        return path
    return None


def source_url(current, value):
    """把 Markdown 相对链接转换为本站文档或原文地址，保留外部链接和锚点。"""
    link = urlsplit(value)
    if not link.path or link.scheme or link.netloc:
        return value
    path = (current.parent / unquote(link.path)).resolve()
    if not path.is_relative_to(ROOT):
        return value
    relative = path.relative_to(ROOT).as_posix()
    if not source_path(relative):
        return value
    route = "/docs/" if path.suffix == ".md" else "/source/"
    suffix = ("?" + link.query if link.query else "") + ("#" + link.fragment if link.fragment else "")
    return route + quote(relative) + suffix


def render_link(renderer, tokens, idx, options, env):
    """渲染 Markdown 超链接前，按当前文件位置修正目标路径。"""
    token = tokens[idx]
    token.attrSet("href", source_url(env["path"], token.attrGet("href")))
    return renderer.renderToken(tokens, idx, options, env)


def render_image(renderer, tokens, idx, options, env):
    """渲染 Markdown 图片前，把相对图片路径改为本站资源地址。"""
    token = tokens[idx]
    token.attrSet("src", source_url(env["path"], token.attrGet("src")))
    return renderer.image(tokens, idx, options, env)


def render_markdown(path):
    """读取 Markdown，生成标题锚点、表格和可导航的 HTML 正文。"""
    parser = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])
    parser.add_render_rule("link_open", render_link)
    parser.add_render_rule("image", render_image)
    env = {"path": path}
    tokens = parser.parse(path.read_text(encoding="utf-8"), env)
    title = path.stem
    slugs = Counter()
    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            label = tokens[index + 1].content
            if token.tag == "h1":
                title = label
            slug = re.sub(r"[^\w\s-]", "", label.lower())
            slug = re.sub(r"\s+", "-", slug.strip())
            count = slugs[slug]
            slugs[slug] += 1
            token.attrSet("id", f"{slug}-{count}" if count else slug)
        elif token.type == "table_open":
            token.attrSet("class", "doc-table")
    content = parser.renderer.render(tokens, parser.options, env)
    content = content.replace('<table class="doc-table">', '<div class="table-scroll"><table>').replace("</table>", "</table></div>")
    return title, content


def nav_link(href, label, current, code=""):
    """生成一个侧栏链接，并在当前页面链接上标记选中状态。"""
    active = ' aria-current="page"' if href == current else ""
    prefix = f'<span class="nav-code">{html.escape(code)}</span>' if code else ""
    return f'<a class="nav-link" href="{html.escape(href)}"{active}>{prefix}<span>{html.escape(label)}</span></a>'


def nav_group(group_id, title, links, expanded):
    """生成可展开的侧栏分组，按当前页面决定是否展开。"""
    open_attr = " open" if expanded else ""
    return (f'<details class="nav-group" id="{group_id}"{open_attr}>'
            f'<summary>{html.escape(title)}</summary><div class="nav-items">{"".join(links)}</div></details>')


def sidebar(current, section):
    """组织架构、课程、代码导览和资料入口，保持当前分组可见。"""
    groups = [
        nav_link("/#architecture", "架构总览", current),
    ]
    for group_id, title, topics in TOPIC_GROUPS:
        links = [nav_link(f"/learn/{slug}/", label, current, code) for slug, code, label in topics]
        groups.append(nav_group(group_id, title, links, section == group_id or (section == "overview" and group_id == "routes")))
    code_links = [nav_link("/docs/learning/site/code/" + slug + ".md", title, current)
                  for slug, title in CODE_GUIDES]
    groups.append(nav_group("code-guide", "代码导览", code_links, section == "code"))
    library = [nav_link("/docs/learning/" + file, label, current) for file, label in LIBRARY]
    library.append(nav_link("/monitor/", "训练监视", current))
    groups.append(nav_group("library", "学习资料", library, section in {"overview", "library"}))
    return "\n".join(groups)


def page(title, path, section, content, *, page_class="document", module=None):
    """把正文和侧栏填入共用页面模板，返回 UTF-8 网页字节。"""
    scripts = f'<script type="module" src="/assets/{module}"></script>' if module else ""
    layout = Template((SITE / "layout.html").read_text(encoding="utf-8"))
    return layout.substitute(
        title=html.escape(title) + " · 世界模型学习手册",
        scripts=scripts,
        sidebar=sidebar(path, section),
        page_class=page_class,
        content=content,
    ).encode("utf-8")


def document_page(path, route, *, topic=None):
    """把独立章节或仓库笔记渲染为完整网页，添加路径导航。"""
    title, content = render_markdown(path)
    if topic:
        section, label = TOPIC_SECTIONS[topic]
        crumb = f'<p class="breadcrumb"><a href="/#architecture">架构总览</a> <span aria-hidden="true">/</span> {html.escape(label)}</p>'
    else:
        section = "code" if path.is_relative_to(SITE / "code") else "library"
        raw_url = quote(path.relative_to(ROOT).as_posix())
        parent_url = "/docs/learning/site/code/overview.md" if section == "code" else "/#library"
        parent_label = "代码导览" if section == "code" else "学习资料"
        crumb = (f'<p class="breadcrumb"><a href="{parent_url}">{parent_label}</a> <span aria-hidden="true">/</span> '
                 f'<a href="/source/{raw_url}">Markdown 原文</a></p>')
    if topic == "w6":
        content = content.replace("<p>{{diffusion-curves}}</p>", DIFFUSION_CHART)
    return page(title, route, section, crumb + f'<article class="prose">{content}</article>',
                module="curves.js" if topic == "w6" else None)


def diffusion_curves():
    """读取历史扩散 CSV 曲线并转换为前端绘图所需的数据。"""
    curves = []
    for seed in range(3):
        path = CURVES / f"diffusion_seed{seed}.csv"
        if path.is_file():
            with path.open(newline="", encoding="utf-8") as stream:
                points = [[int(row["step"]), float(row["val_img"])] for row in csv.DictReader(stream)]
            if points:
                curves.append({"seed": seed, "points": points})
    return {"curves": curves}


class StudyHandler(BaseHTTPRequestHandler):
    def respond(self, body, content_type):
        """发送带长度、编码类型和缓存约定的 HTTP 成功响应。"""
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def serve_file(self, path):
        """读取允许的文件并发送匹配的内容类型。"""
        content_type = mimetypes.guess_type(path.name)[0]
        if path.suffix in {".md", ".py", ".sh", ".ps1", ".yaml", ".toml"}:
            content_type = "text/plain"
        if path.suffix == ".js":
            content_type = "text/javascript"
        if content_type and content_type.startswith("text/"):
            content_type += "; charset=utf-8"
        self.respond(path.read_bytes(), content_type or "application/octet-stream")

    def serve_monitor_data(self, route, query):
        """代理本机监视服务的只读数据，移除远程页面不需要的队列命令信息。"""
        upstream = route.removeprefix("/monitor")
        if upstream == "/api/metrics":
            run = parse_qs(query).get("run", [""])[0]
            upstream += "?" + urlencode({"run": run})

        connection = HTTPConnection("127.0.0.1", 8765, timeout=8)
        try:
            connection.request("GET", upstream)
            response = connection.getresponse()
            if response.status != 200:
                self.send_error(response.status)
                return
            body = response.read()
            if upstream == "/api/state":
                state = json.loads(body)
                for queue in state["queues"]:
                    queue.pop("cmd", None)
                    queue.pop("cwd", None)
                body = json.dumps(state, ensure_ascii=False).encode("utf-8")
        except (OSError, HTTPException, ValueError):
            self.send_error(503, "Training monitor unavailable")
            return
        finally:
            connection.close()
        self.respond(body, "application/json; charset=utf-8")

    def do_GET(self):
        """按主机白名单和路由处理页面、资源与只读监视请求。"""
        host = self.headers.get("Host", "").partition(":")[0].lower().rstrip(".")
        if host not in self.server.allowed_hosts:
            self.send_error(403)
            return
        url = urlsplit(self.path)
        route = unquote(url.path)
        if route == "/":
            body = (SITE / "index.html").read_text(encoding="utf-8")
            content = page("架构与数据流", "/#architecture", "overview", body, page_class="architecture", module="site.js")
            self.respond(content, "text/html; charset=utf-8")
        elif route == "/monitor":
            self.send_response(308)
            self.send_header("Location", "/monitor/")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif route == "/monitor/":
            content = MONITOR_PAGE.read_text(encoding="utf-8").replace("__MONITOR_TOKEN__", "")
            self.respond(content.encode("utf-8"), "text/html; charset=utf-8")
        elif route in {"/monitor/api/state", "/monitor/api/metrics"}:
            self.serve_monitor_data(route, url.query)
        elif route.startswith("/assets/") and route[8:] in ASSETS:
            self.serve_file(SITE / route[8:])
        elif route == "/api/diffusion-curves":
            body = json.dumps(diffusion_curves(), allow_nan=False).encode("utf-8")
            self.respond(body, "application/json")
        elif route.startswith("/learn/"):
            topic = route[7:].rstrip("/")
            if topic not in TOPIC_SECTIONS:
                self.send_error(404)
                return
            path = SITE / "topics" / f"{topic}.md"
            self.respond(document_page(path, f"/learn/{topic}/", topic=topic), "text/html; charset=utf-8")
        elif route.startswith(("/docs/", "/source/")):
            _, prefix, relative = route.split("/", 2)
            path = source_path(relative)
            if not path:
                self.send_error(404)
            elif prefix == "docs" and path.suffix == ".md":
                self.respond(document_page(path, route), "text/html; charset=utf-8")
            elif prefix == "source":
                self.serve_file(path)
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    do_HEAD = do_GET


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8767)
    cli.add_argument("--allow-host", action="append", default=[], help="Allow a specific proxy hostname or IP.")
    options = cli.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", options.port), StudyHandler) as server:
        server.allowed_hosts = {"127.0.0.1", "localhost"} | {
            host.lower().rstrip(".") for host in options.allow_host
        }
        print(f"学习网站：http://127.0.0.1:{options.port}", flush=True)
        server.serve_forever()
