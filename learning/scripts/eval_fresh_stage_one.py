"""等待已批准的从零训练正常完成，再对best/latest执行同十个普通开发起点；不训练、不打开最终测试。"""

import argparse
import hashlib
import html
import json
import shutil
import sys
import time
from pathlib import Path

import yaml

LEARNING = Path(__file__).resolve().parents[1]
LAB = LEARNING.parent / "wm-robot-lab"
sys.path.insert(0, str(LEARNING / "src"))


def write_json(path, value):
    """原子写入运行证据，避免网页或其他进程读到半份JSON。"""
    draft = path.with_suffix(path.suffix + ".tmp")
    draft.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    draft.replace(path)


def approved_plan(config_path):
    """只读取已确认正常监督配方，返回固定十起点及运行路径；不接触模型或仿真。"""
    config = yaml.safe_load(config_path.read_text())
    if config["approval"]["status"] != "confirmed_by_user" or not config["approval"]["stage_one_recipe"]:
        raise ValueError("整份第一阶段配方尚未确认。")
    if config["run"]["stage"] != "normal_supervised" or config["data"]["include_recovery"]:
        raise ValueError("本入口只验收已批准的正常操作阶段。")
    starts = {int(task): list(values) for task, values in config["evaluation"]["normal_development_inits"].items()}
    expected = {34: [10, 11, 13, 14, 17], 38: [11, 13, 16, 17, 19]}
    if starts != expected or config["evaluation"]["checkpoints"] != ["best", "latest"]:
        raise ValueError("评估范围与本次用户确认的best/latest和十起点不一致。")
    if config["completion"]["shutdown_windows_after_success"] or config["completion"]["start_rl_automatically"]:
        raise ValueError("本轮不得自动关机或启动RL。")
    return config, starts, LAB / "outputs/route-one" / config["run"]["name"]


def wait_for_training(config, run_dir, wait):
    """仅在训练正常达到预算后继续；暂停、失败、进程消失均停止，不自动续训或扩大实验。"""
    from run_monitor import PAUSE_EXIT, pause_requested
    meta_path = LAB / "outputs/monitor/route-one" / run_dir.name / "meta.json"
    while True:
        metadata = json.loads(meta_path.read_text())
        status = metadata["status"]
        if status == "done":
            if metadata["current"] != config["train"]["max_steps"]:
                raise ValueError("训练结束但没有达到已批准的总更新次数。")
            if pause_requested() in {"now", "after_current"}:
                raise SystemExit(PAUSE_EXIT)
            return
        if status != "running":
            raise RuntimeError(f"训练状态为{status}，不启动后续评估。")
        if not wait:
            raise RuntimeError("训练尚未完成；需要等待，不能评估中途权重。")
        if not Path(f"/proc/{metadata['pid']}").exists():
            raise RuntimeError("训练进程已消失，保留证据，不自动重启。")
        if pause_requested() == "now":
            raise SystemExit(PAUSE_EXIT)
        time.sleep(10)


def checkpoint_candidates(run_dir, config):
    """核对新架构来源并按完整主模型张量摘要去重；不按任务结果选择候选。"""
    import torch
    candidates = {}
    for role in config["evaluation"]["checkpoints"]:
        path = run_dir / f"{role}.pt"
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["snapshot"]["config"] != config or state["snapshot"]["initialization"] != "random":
            raise ValueError("候选不是本次已确认、从零初始化的运行。")
        digest = hashlib.sha256()
        for name, tensor in sorted(state["model"].items()):
            digest.update(name.encode())
            digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        model_hash = digest.hexdigest()
        existing = next((value for value in candidates.values() if value["model_sha256"] == model_hash), None)
        if existing is not None:
            existing["roles"].append(role)
        else:
            step = int(state["step"])
            candidates[f"update-{step}"] = {
                "roles": [role], "step": step, "checkpoint": str(path),
                "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "model_sha256": model_hash,
            }
        del state
    return candidates


def write_review(directory, rows):
    """提供完整成功和失败录像入口；所有更新次数从本次随机初始化起算，不涉及旧9000微调。"""
    pieces = ["<!doctype html><meta charset='utf-8'><title>新架构第一阶段验收</title>",
              "<style>body{font:17px system-ui;max-width:1100px;margin:30px auto;background:#f2f1ed;color:#20221f}td,th{padding:10px;border-bottom:1px solid #ccc;text-align:left}a{color:#246151}</style>",
              "<h1>新架构从零训练：普通操作开发验收</h1><p>更新次数从本轮随机初始化0次起算。相同十起点比较best/latest；完整完成须放盘、实际松爪、稳定撤离。未测试人为掉落或最终新任务。</p>",
              "<table><tr><th>任务／起点</th><th>权重角色／更新</th><th>完整完成</th><th>录像</th></tr>"]
    for row in rows:
        pieces.append(f"<tr><td>{row['task']} / {row['init']}</td><td>{html.escape(','.join(row['roles']))} / {row['additional_step']}</td>"
                      f"<td>{'是' if row['full_task_success'] else '否'}</td><td><a href='{html.escape(Path(row['video']).name)}'>全程双视角</a></td></tr>")
    (directory / "index.html").write_text("".join(pieces) + "</table>", encoding="utf-8")


def evaluate_normal(config_path, config, starts, run_dir, output, videos, evidence):
    """复用已核验的普通控制及松爪撤离验收，每起点恢复同一初始物理状态，完整保存Windows证据。"""
    import numpy as np
    import torch
    from eval_recovery_finetune import execute_case
    from eval_route_one_closed_loop import training_start_ids
    from instruction import InstructionFeatures, encode_instructions
    from route_one_holding_runner import RouteOneHoldingRunner, make_holding_env
    from route_one_subgoals import ReleaseCriteria
    from run_monitor import RunLogger, PAUSE_EXIT, pause_requested

    candidates = checkpoint_candidates(run_dir, config)
    seen = training_start_ids()
    if any((task, init) in seen for task, values in starts.items() for init in values):
        raise ValueError("已批准的开发起点出现训练重叠，不擅自替换。")
    for directory in (output, videos, evidence):
        directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    tasks = list(starts)
    task_config = yaml.safe_load((LEARNING / "configs/tasks.yaml").read_text())["tasks"]
    text = encode_instructions([task_config[task]["language_dataset"] for task in tasks])
    criteria = ReleaseCriteria(**yaml.safe_load((LEARNING / "configs/route-one-release-subgoals.yaml").read_text())["release"])
    runners = {key: RouteOneHoldingRunner(torch.load(value["checkpoint"], map_location="cpu", weights_only=False),
                                         text.tokens.shape[-1], "cuda", over_32="cap") for key, value in candidates.items()}
    protocol = {"approved_config": config, "approved_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                "candidates": candidates, "normal_starts": starts, "carry_check": "continuous", "seed": 7,
                "maximum_control_actions": 300, "flow_iterations": 10, "control_steps_per_check": 8,
                "training_or_rl_updates": 0, "final_test_opened": False, "recovery_tested": False,
                "privileged_state": "仅用于离线验收，不提供给目标、长度、动作或相机重算判断",
                "paired_noise": "每回合从同seed7开始，模型选长不同后不声称后续噪声消耗完全一致",
                "video_update_unit": "本次从随机初始化开始的总有效参数更新次数"}
    write_json(output / "protocol.json", protocol)
    for source in (config_path, Path(__file__), LEARNING / "scripts/eval_recovery_finetune.py",
                   LEARNING / "scripts/route_one_holding_runner.py", LEARNING / "scripts/eval_route_one_closed_loop.py"):
        shutil.copy2(source, output / source.name)
    for path in output.iterdir():
        if path.is_file():
            shutil.copy2(path, evidence / path.name)
    monitor = RunLogger("route-one/" + output.name, len(candidates) * 10, unit="回合", group="从零第一阶段普通验收",
                        meta={"output": str(output), "video": str(videos), "normal_starts": starts})
    rows = []
    started = time.perf_counter()
    try:
        for task in tasks:
            env, initials = make_holding_env(task)
            try:
                task_index = tasks.index(task)
                instruction = InstructionFeatures(text.tokens[task_index:task_index + 1].cuda(), text.mask[task_index:task_index + 1].cuda())
                for init in starts[task]:
                    first = None
                    for key, candidate in candidates.items():
                        if pause_requested() == "now":
                            monitor.finish("paused", summary={"completed": len(rows)})
                            raise SystemExit(PAUSE_EXIT)
                        row = execute_case(env, initials, runners[key], instruction, candidate,
                                           {"task": task, "initial_state": init, "seen_in_normal_training": False},
                                           "development_normal", output, videos, criteria, monitor)
                        with np.load(output / row["trace"], allow_pickle=False) as trace:
                            current = (trace["states"][0].copy(), trace["objects"][0].copy())
                            if bool(trace["success"][0]):
                                raise ValueError("起点已满足环境成功，不把它算作新完成。")
                        if first is None:
                            first = current
                        else:
                            for original, actual in zip(first, current):
                                np.testing.assert_array_equal(original, actual)
                        row.update(candidate=key, roles=candidate["roles"])
                        rows.append(row)
                        write_json(output / "episodes.json", rows)
                        write_review(videos, rows)
                        for path in [*output.glob(Path(row["trace"]).stem + "*"), output / "episodes.json"]:
                            if path.is_file():
                                shutil.copy2(path, evidence / path.name)
                        monitor.log(len(rows), {"full_task_success": row["full_task_success"], "steps": row["steps"]}, note=key + f" task{task}-init{init}")
            finally:
                env.close()
        scores = {key: {"roles": value["roles"], "step": value["step"],
                        "successes": sum(row["full_task_success"] for row in rows if row["candidate"] == key),
                        "episodes": sum(row["candidate"] == key for row in rows)} for key, value in candidates.items()}
        summary = {"status": "done", "seconds": time.perf_counter() - started, "episodes": len(rows),
                   "scores": scores, "video_directory": str(videos), "windows_evidence": str(evidence),
                   "new_training_updates": 0, "final_test_opened": False, "recovery_tested": False, "shutdown_requested": False}
        write_json(output / "summary.json", summary)
        for path in (output / "summary.json", output / "episodes.json"):
            shutil.copy2(path, evidence / path.name)
        shutil.copy2(output / "summary.json", videos / "summary.json")
        monitor.finish("done", summary=summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    except BaseException as error:
        if not isinstance(error, SystemExit):
            monitor.finish("failed", summary={"error": str(error), "completed": len(rows)})
        write_json(output / "error.json", {"error": str(error), "completed": len(rows), "new_training_updates": 0})
        shutil.copy2(output / "error.json", evidence / "error.json")
        raise


def main():
    """可先只核对计划；正式模式可等待训练，不重启训练，不改权重，不运行恢复实验。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--wait-for-training", action="store_true")
    parser.add_argument("--check-plan", action="store_true")
    args = parser.parse_args()
    config, starts, run_dir = approved_plan(args.config)
    if args.check_plan:
        print(json.dumps({"approved": True, "cases_per_checkpoint": 10, "maximum_episodes": 20,
                          "starts": starts, "recovery_tested": False, "training_updates": 0}, ensure_ascii=False))
        return
    if args.wait_for_training:
        print("等待本轮训练正常完成30000次后再验收；暂停或失败不会自动重启。", flush=True)
    wait_for_training(config, run_dir, args.wait_for_training)
    evaluate_normal(args.config, config, starts, run_dir,
                    LAB / "outputs/route-one/evaluation-fresh-stage-one-20261211",
                    Path("/mnt/e/Research/Job/videos/2026-12-11_fresh_stage_one"),
                    Path("/mnt/e/Research/Job/training-results/2026-12-11_fresh_stage_one/evaluation"))


if __name__ == "__main__":
    main()
