"""生成学习网站的代码导览，列出用途、依赖、函数入口和清理记录。

只读取文档字符串与导入语句，不导入或执行训练、仿真和练习。
在项目环境运行：python ../learning/scripts/build_code_guide.py。
输出位于 learning/site/code；新增代码后重新生成即可更新说明。
"""
import ast
import json
import os
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "learning/site/code"
GROUPS = {
    "current": "当前路线一与公共依赖",
    "diagnostics": "环境、数据与模型探测",
    "history": "历史实验的复现代码",
    "exercises": "练习、检查器与参考答案",
    "website": "学习网站与训练监视",
    "environment": "启动与环境维护",
}
DIAGNOSTICS = {
    "diagnose_fresh_stage_one", "audit_right_finger", "right_finger_review", "summarize_optimizer_control",
    "prepare_fresh_stage_one",
    "check_rope2d_muon", "check_dual_view",
    "qualify_recovery_evaluation", "check_recovery_execution",
    "check_recovery_training", "prepare_recovery_evaluation",
    "audit_recovery_expansion", "verify_recovery_expansion", "check_recovery_teacher", "analyze_action_effect", "analyze_branches", "analyze_closed_loop", "analyze_route_one_failures", "audit_episode",
    "audit_init_match_determinism", "audit_replay_alignment", "bench_render",
    "build_task_manifest", "check_baselines", "check_bc", "check_bc_baseline",
    "check_bc_overfit", "check_diffusion_sampler", "check_features", "check_splits",
    "check_wm", "check_wm_resume", "check_route_one_complete_execution", "check_holding_observation", "check_holding_contact", "check_holding_judge", "audit_holding_wrist_data", "check_holding_runtime", "check_holding_conditioned_transformer", "check_holding_joint_data", "audit_recovery_sources", "preflight_route_one_holding", "audit_holding_contacts", "check_route_one_subgoal_coverage", "check_route_one_release_subgoals", "compare_render", "diag_diffusion_rollout",
    "diagnose_closed_loop_failures", "download_assets", "fetch_meta", "gl_probe",
    "make_splits", "probe_object_position", "verify_episode_video", "view_live", "view_tasks",
}
CURRENT = {
    "eval_fresh_stage_one",
    "artifact_paths",
    "rotary_spatial", "joint_optimizer",
    "eval_recovery_finetune",
    "recovery_joint_data", "prepare_recovery_training",
    "reactive_recovery_teacher", "retest_recovery_teacher", "collect_recovery_expansion", "render_recovery_expansion", "recovery_teacher", "collect_recovery_teacher_pilot", "render_recovery_teacher_pilot",
    "instruction", "joint_data", "joint_transformer", "route_one_flow", "route_one_subgoals",
    "holding_observation", "holding_contact", "holding_runtime", "holding_conditioned_transformer", "holding_joint_data",
    "finetune_route_one_holding", "route_one_holding_runner", "summarize_holding_finetune", "holding_labels", "holding_judge", "holding_data", "holding_metrics",
    "prepare_holding_labels", "train_holding_judge", "eval_holding_judge", "collect_holding_challenge",
    "collect_holding_wrist_views", "prepare_holding_wrist_features", "render_holding_judge_report", "build_holding_judge_report", "collect_holding_contacts", "render_holding_contact_evidence", "prepare_route_one_recovery_review", "eval_route_one_closed_loop",
    "closed_loop", "wm_data", "world_model", "encode_features", "run_monitor",
    "encode_wm_features", "prepare_route_one_subgoals", "prepare_route_three_data", "train_route_one",
}
SHARED_HISTORY = {
    "eval_route_one_complete_tasks": "重现已完成的9000／13000次20回合；13000现已退役，不作为新评估默认入口。当前检查仍复用其JSON写入工具。",
    "eval_route_one_paired_grasp": "历史7500／11500抓取对照；当前闭环仍复用抬起阈值与统计函数。",
    "eval_route_one_placement_loop": "历史7500／11500放盘接续录像，不是当前9000次补抓方案。",
    "eval_route_one_placement_goals": "历史7500／11500目标来源对照，保留复现。",
    "eval_route_one_placement_duration": "历史7500／11500长度对照；当前录像仍复用字体和帧率常量。",
    "eval_route_one_grasp_hold": "历史抓取末尾保持观察对照，保留已有报告复现。",

    "collect_branches": "当前评估仍复用 Recorder 和 step；其采集扰动的主程序属于历史实验。",
    "eval_wm": "当前评估仍复用 probe_z 读取相机位置探针；WM v1 评估主流程属于历史实验。",
    "run_grasp_policy_pilot": "当前评估仍复用 Observer 编码相机；路线 A 策略训练主流程属于历史实验。",
}
NOTES = {
    "current": "这里包含当前联合生成训练、目标标签制作、反馈执行及其公共依赖。文件名中的 route_three、route-3 是早期命名，当前对应路线一，不表示另开了第三条训练路线。",
    "diagnostics": "这些脚本供排查数据、GPU、渲染、对齐和模型接口时手动运行。没有被训练脚本直接导入，不代表没有用途；运行入口请先看文件头，其中一些会写报告或启动仿真。",
    "history": "这些代码保留用于复现已有实验与检查结论，不是当前正在执行的训练方案。个别文件包含当前评估复用的公共工具，下面逐个标明。历史训练和数据采集应在明确任务后手动运行。",
    "exercises": "这是独立学习材料，不进入正式训练。题目让你手写，check_ 开头的检查器核对结果，_answers 结尾的文件提供参考实现。未完成题目的 NotImplementedError 是练习占位，不能当成项目故障或自动补成答案。notes/ 是知识点正文，不是执行代码。",
    "website": "这些文件维护学习站点、架构图、历史训练曲线和监视服务。网站读取已有文档和指标；打开页面本身不会启动训练。",
    "environment": "这些入口负责选择 WSL、加载项目环境、准备依赖或启动服务。当前项目的 ROS 2 接入由用户手写，本次整理没有创建 ROS 节点或改动 ROS 环境。",
}


def code_files():
    """枚举自己维护的代码，排除数据、输出、第三方依赖与缓存。"""
    files = []
    for relative in ("learning/src", "learning/scripts", "learning/exercises", "learning/site", "wm-robot-lab/scripts"):
        folder = ROOT / relative
        files.extend(p for p in folder.iterdir() if p.is_file() and p.suffix in {
            ".py", ".js", ".mjs", ".html", ".css", ".sh", ".ps1",
        })
    files.extend(ROOT / name for name in ("start-wm-lab.ps1", "world-model-roadmap.html"))
    return sorted(set(files))


def group_for(path):
    """按位置和实际用途选择分组，不改变代码存放路径。"""
    relative = path.relative_to(ROOT).as_posix()
    if relative.startswith("learning/exercises/"):
        return "exercises"
    if relative.startswith("learning/site/") or path.stem in {"monitor_server", "monitor_page", "build_code_guide"}:
        return "website"
    if path.suffix in {".sh", ".ps1"} or relative.startswith("wm-robot-lab/scripts/"):
        return "environment"
    if path.stem in CURRENT:
        return "current"
    return "diagnostics" if path.stem in DIAGNOSTICS else "history"


def describe(path):
    """从中文文件头提取用途，保留 Python 语法树以读取函数说明。"""
    source = path.read_text(encoding="utf-8")
    if path.suffix == ".py":
        tree = ast.parse(source)
        return (ast.get_docstring(tree) or "").split("\n")[0], tree
    if path.suffix in {".js", ".mjs", ".css"}:
        match = re.search(r"/\*\*\s*(.*?)\s*\*/", source, re.S)
    elif path.suffix == ".html":
        match = re.search(r"<!--\s*(.*?)\s*-->", source, re.S)
    else:
        match = re.search(r"^#\s*(?:作用[：:]\s*)?([^!\n][^\n]+)", source, re.M)
    if not match:
        raise ValueError(f"文件缺少用途说明：{path}")
    return match.group(1).strip(), None


def imported_modules(tree, known):
    """读取项目内部直接导入关系，不执行被分析的模块。"""
    result = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            name = node.module.split(".")[0]
            if name in known:
                result.add(name)
        elif isinstance(node, ast.Import):
            result.update(alias.name for alias in node.names if alias.name in known)
    return result


def function_rows(tree):
    """列出公开函数和类方法说明，省略内部注册的嵌套检查函数。"""
    result = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                result.append((node.name, (ast.get_docstring(node) or "").split("\n")[0]))
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    not child.name.startswith("_") or child.name == "__init__"
                ):
                    result.append((node.name + "." + child.name, (ast.get_docstring(child) or "").split("\n")[0]))
    return result


def source_link(path, page):
    """生成相对于导览的源码链接，由网站转换为可访问的原文地址。"""
    return Path(os.path.relpath(path, page.parent)).as_posix()


def make_group(group, entries, incoming, by_name):
    """生成一组代码的逐文件说明、直接依赖和关键函数列表。"""
    page = OUTPUT / f"{group}.md"
    lines = [f"# {GROUPS[group]}", "", "[返回代码导览](overview.md)", "", NOTES[group], ""]
    if group == "exercises":
        lines += [
            "例如 Flow Matching 这一组：", "",
            "- `flow_matching_basics.py`：你要填写的六道题，练插值、目标速度、Euler 积分、时序配对、动作前缀和抬起确认。",
            "- `check_flow_matching_basics.py`：运行既有边界用例，检查你的实现；不会拿这些题目训练机械臂。",
            "- `flow_matching_basics_answers.py`：相同函数名的参考实现，可在自己完成后对照。",
            "- `notes/concept-flow-matching.md`：解释知识点和计算过程的学习笔记。", "",
        ]
    for path, description, tree, dependencies in entries:
        relative = path.relative_to(ROOT).as_posix()
        lines += [f"## {path.name}", "", f"位置：`{relative}`。", "", description, "",
                  f"[查看代码原文]({source_link(path, page)})", ""]
        if path.stem in SHARED_HISTORY:
            lines += ["保留原因：" + SHARED_HISTORY[path.stem], ""]
        elif group == "diagnostics":
            lines += ["保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。", ""]
        elif group == "history":
            lines += ["保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。", ""]
        if tree is not None:
            labels = [f"`{by_name[name].relative_to(ROOT).as_posix()}`" for name in sorted(dependencies)]
            if labels:
                lines += ["直接依赖：" + "、".join(labels) + "。", ""]
            callers = sorted(incoming.get(path.stem, set()))
            if callers:
                lines += ["被这些项目模块导入：" + "、".join(f"`{x}`" for x in callers) + "。", ""]
            rows = function_rows(tree)
            if rows:
                lines += ["函数入口：", ""]
                lines += [f"- `{name}`：{doc}" for name, doc in rows]
                lines.append("")
    return "\n".join(lines)


def main():
    """扫描代码并更新侧栏所引用的导览，同时保存覆盖清单。"""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = code_files()
    by_name = {path.stem: path for path in files if path.suffix == ".py"}
    groups = defaultdict(list)
    incoming = defaultdict(set)
    records = []
    for path in files:
        description, tree = describe(path)
        dependencies = imported_modules(tree, by_name) if tree is not None else set()
        for dependency in dependencies:
            incoming[dependency].add(path.relative_to(ROOT).as_posix())
        group = group_for(path)
        groups[group].append((path, description, tree, dependencies))
        records.append({"path": path.relative_to(ROOT).as_posix(), "group": group, "purpose": description})
    for group in GROUPS:
        (OUTPUT / f"{group}.md").write_text(make_group(group, groups[group], incoming, by_name), encoding="utf-8")
    overview = [
        "# 代码导览", "",
        "当前工作目录是 Ubuntu-24.04 中的 `/home/denni/Job`。E 盘旧源码不作为当前开发入口，测试录像按用户要求保存在 Windows。", "",
        "这份导览解释每份代码的用途和调用关系。训练配置、数据划分和实验阈值没有因为整理而修改。", "",
        "| 分组 | 文件数 | 内容 |", "| --- | ---: | --- |",
    ]
    for group, title in GROUPS.items():
        overview.append(f"| [{title}]({group}.md) | {len(groups[group])} | {NOTES[group].split('。')[0]}。 |")
    overview += [
        "", "## 想看当前模型怎么接收信息", "",
        "建议依次阅读 `joint_data.py`、`joint_transformer.py`、`route_one_flow.py`、`eval_route_one_closed_loop.py`。第一份组装数据，第二份连接网络，第三份计算损失与生成动作，第四份把动作真正交给仿真并读取新观测。", "",
        "八帧历史是模型实际看到的过去，三十二步是一次生成上限，最多执行八步再检查是控制器读取现场的节奏。Flow Matching 的积分次数属于生成计算，不能与机械臂动作步数混为一谈。", "",
        "## 哪些内容没有被当作无用代码删除", "",
        "独立练习、仍有报告需要复现的历史实验、环境与数据探测，以及被当前执行复用的旧文件都保留。`run_grasp_policy_pilot.py`、`collect_branches.py`、`eval_wm.py` 虽有历史主程序，其中的工具仍被当前评估导入。", "",
        "[本轮删除与保留说明](cleanup.md)", "",
        "## 后续维护", "",
        "文件开头说明用途，Python 函数使用中文文档字符串。新增或修改代码后，在项目环境运行 `python ../learning/scripts/build_code_guide.py` 更新导览；生成器只解析代码，不执行训练或仿真。", "",
    ]
    (OUTPUT / "overview.md").write_text("\n".join(overview), encoding="utf-8")
    (OUTPUT / "manifest.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"code_files": len(files), "groups": {k: len(v) for k, v in groups.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
