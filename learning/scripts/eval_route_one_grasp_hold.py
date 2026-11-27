"""复查抓取动作块结尾的抬起证据，在末端姿态保持期间确认碗是否持续抬起。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from eval_route_one_paired_grasp import (
    LAB,
    LIFT_CONFIRM_STEPS,
    LIFT_HEIGHT_M,
    REPLAY_ROOT,
    ReplayCase,
    RunLogger,
    cl,
    csv_rows,
    execute_block,
    hold_terminal_pose,
)

PAIRED_RUN = LAB / "outputs/route-one/paired-grasp-duration"
HOLD_STEPS = LIFT_CONFIRM_STEPS - 1


def replay_and_hold(env, inits, case, row, paired_run, out):
    """重放已保存抓取动作后保持末端位姿，检查原动作块末尾来不及确认的抬起证据。"""
    with np.load(REPLAY_ROOT / case.replay, allow_pickle=False) as recorded_demo:
        rest_height = float(recorded_demo["objects"][case.height_reference, 0, 2])
        with np.load(paired_run / row["trace"], allow_pickle=False) as prior:
            actions = prior["actions"]
            recorder = execute_block(env, inits, case, recorded_demo, actions)
            replay_arrays = (*recorder.arrays(), np.asarray(recorder.act))
            replay_keys = ("states", "objects", "success", "actions")
            if not all(np.array_equal(actual, prior[key]) for actual, key in zip(replay_arrays, replay_keys)):
                raise RuntimeError(f"Original rollout changed while replaying {row['trace']}.")

    end = len(actions)
    contacts = hold_terminal_pose(env, recorder, HOLD_STEPS)
    states, objects, _ = recorder.arrays()
    heights = objects[:, 0, 2] - rest_height
    first_confirmation = next((
        index for index in range(end + 1, len(heights))
        if np.all(heights[index - LIFT_CONFIRM_STEPS + 1:index + 1] >= LIFT_HEIGHT_M)
    ), None)
    hold_displacement_mm = np.linalg.norm(states[end + 1:, :3] - states[end, :3], axis=1) * 1000
    recorder.save(
        out / row["trace"], original_steps=end, bowl_rest_height_m=rest_height,
        action_modes=["delta"] * end + ["absolute_pose"] * HOLD_STEPS,
        two_finger_contact_from_original_end=contacts, control_hz=env.env.control_freq,
    )
    result = {
        "task": case.task, "episode": case.episode, "checkpoint": row["checkpoint"],
        "condition": row["condition"], "original_steps": end, "hold_steps": HOLD_STEPS,
        "last_gripper_command": float(actions[-1, 6]),
        "original_final_lift_cm": float(heights[end] * 100),
        "hold_lift_cm": json.dumps((heights[end + 1:] * 100).tolist()),
        "first_confirmed_lift_step": first_confirmation,
        "bowl_stayed_above_threshold": int(np.all(heights[end + 1:] >= LIFT_HEIGHT_M)),
        "two_finger_contact_from_original_end": json.dumps(contacts),
        "max_hand_displacement_mm": float(hold_displacement_mm.max()),
        "trace": row["trace"],
    }
    return result, (case.task, case.episode, actions.shape, actions.tobytes())


def main():
    """读取既有配对抓取结果，逐案例复查保持阶段并写出报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-run", default=PAIRED_RUN, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    cases = {
        (item["task"], item["episode"]): ReplayCase(**item)
        for item in json.loads((args.paired_run / "cases.json").read_text(encoding="utf-8"))["cases"]
    }
    selected = [
        row for row in csv_rows(args.paired_run / "results.csv")
        if row["checkpoint"] != "demonstration"
        and row["replay_lift_confirmed"] == "0"
        and float(row["final_bowl_lift_cm"]) >= LIFT_HEIGHT_M * 100
    ]
    if not selected:
        raise ValueError("There are no late lifts to replay.")
    args.out.mkdir(parents=True, exist_ok=False)
    monitor = RunLogger(
        "route-one/terminal-grasp-hold", total=len(selected), unit="段",
        group="路线一评估", meta={
            "source": str(args.paired_run), "output": str(args.out), "hold_steps": HOLD_STEPS,
        },
    )

    env, inits, task = None, None, None
    results, distinct = [], set()
    try:
        with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = None
            for row in selected:
                case = cases[int(row["task"]), int(row["episode"])]
                if case.task != task:
                    if env is not None:
                        env.close()
                    env, inits = cl.make_env(case.task)
                    task = case.task
                result, rollout_key = replay_and_hold(env, inits, case, row, args.paired_run, args.out)
                distinct.add(rollout_key)
                results.append(result)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(result))
                    writer.writeheader()
                writer.writerow(result)
                stream.flush()
                monitor.progress(len(results), force=True)
                print(
                    f"{result['trace']}: "
                    f"end={result['original_final_lift_cm']:.2f} cm, hold={result['hold_lift_cm']}, "
                    f"confirmation={result['first_confirmed_lift_step']}, "
                    f"finger contacts={result['two_finger_contact_from_original_end']}",
                    flush=True,
                )
        summary = {
            "paired_run": str(args.paired_run),
            "rows": len(results),
            "distinct_action_rollouts": len(distinct),
            "demonstration_starts": len({(row["task"], row["episode"]) for row in results}),
            "hold_steps": HOLD_STEPS,
            "lift_rule_cm": LIFT_HEIGHT_M * 100,
            "lift_rule_consecutive_frames": LIFT_CONFIRM_STEPS,
            "confirmed_lifts": sum(row["first_confirmed_lift_step"] is not None for row in results),
            "stayed_above_threshold": sum(row["bowl_stayed_above_threshold"] for row in results),
            "two_finger_contact_at_end_of_hold": sum(
                json.loads(row["two_finger_contact_from_original_end"])[-1] for row in results
            ),
            "max_hand_displacement_mm": max(row["max_hand_displacement_mm"] for row in results),
        }
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        monitor.finish("done", summary=summary)
        print(json.dumps(summary, indent=2), flush=True)
    except BaseException as error:
        monitor.finish("failed", summary={"completed_rows": len(results), "error": str(error)})
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
