"""检查 Flow Matching 与 DreamZero 练习，支持按题号和 --file 选择。"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def check_interpolation(exercise):
    """核对流匹配插值的端点、广播和中间时刻结果。"""
    noise = np.zeros((2, 2, 3))
    clean = np.full_like(noise, 4.0)
    got = exercise.f01_interpolate(noise, clean, np.array([0.25, 0.75]))
    expected = np.stack((np.ones((2, 3)), np.full((2, 3), 3.0)))
    np.testing.assert_allclose(got, expected, err_msg="每条样本使用自己的 t，并广播到每个特征。")
    got = exercise.f01_interpolate(noise, clean, np.array([0.0, 1.0]))
    np.testing.assert_allclose(got, np.stack((noise[0], clean[1])), err_msg="检查噪声端和示教端。")


def check_velocity(exercise):
    """核对数据减噪声的目标速度及输入不被修改。"""
    got = exercise.f02_target_velocity(np.array([0.0, 4.0, -2.0]), np.array([4.0, 1.0, 4.0]))
    np.testing.assert_array_equal(got, [4.0, -3.0, 6.0], err_msg="从噪声出发，沿着终点减起点。")


def check_euler(exercise):
    """用已知速度场核对 Euler 采样更新和积分次数。"""
    noise = np.array([0.0, 1.0])
    got = exercise.f03_euler_sample(noise, 4, lambda x, t: np.array([4.0 + t, -2.0]))
    np.testing.assert_allclose(got, [4.375, -1.0], err_msg="使用 0、0.25、0.5、0.75 时刻并乘以各自的 dt。")
    np.testing.assert_array_equal(noise, [0.0, 1.0], err_msg="采样保留起点数组。")


def check_pairing(exercise):
    """核对未来动作与执行后观测的配对和回合边界。"""
    frames = np.arange(8) * 10
    actions = np.arange(7) * 100
    future_frames, future_actions = exercise.d01_future_pairs(frames, actions, 3, 4)
    np.testing.assert_array_equal(future_frames, [30, 40, 50, 60], err_msg="第 3 帧是第一张未来帧。")
    np.testing.assert_array_equal(future_actions, [200, 300, 400, 500], err_msg="第 2 个动作产生第 3 帧。")


def check_prefix(exercise):
    """核对只执行动作块前缀时的长度和边界处理。"""
    planned = np.arange(16 * 7).reshape(16, 7)
    got = exercise.d02_action_prefix(planned, 8)
    np.testing.assert_array_equal(got, planned[:8], err_msg="执行前缀上的 8 个连续动作。")
    np.testing.assert_array_equal(exercise.d02_action_prefix(planned, 16), planned)


def check_lift(exercise):
    """核对手先抬起、碗跟随及连续确认的练习判定。"""
    bowl = np.zeros((7, 3))
    bowl[:, 2] = np.array([0.900, 0.912, 0.928, 0.934, 0.941, 0.951, 0.952])
    wrist = bowl + np.array([0.01, 0.00, 0.05])
    assert exercise.d03_confirm_lift(bowl, wrist, 0.9, 0.004) == 5, "返回第 3 个持续满足条件的观测下标。"
    slipped = bowl.copy()
    slipped[4:, 0] += np.array([0.01, 0.02, 0.03])
    assert exercise.d03_confirm_lift(slipped, wrist, 0.9, 0.004) is None, "碗相对手持续滑动时，试抬还没确认。"
    fixed_wrist = np.repeat(wrist[:1], len(wrist), axis=0)
    assert exercise.d03_confirm_lift(bowl, fixed_wrist, 0.9, 0.004) is None, "要核对真实的手部抬升。"


CHECKS = (
    ("F01", "直线路径插值", check_interpolation),
    ("F02", "监督速度方向", check_velocity),
    ("F03", "Euler 采样", check_euler),
    ("D01", "动作与未来帧对齐", check_pairing),
    ("D02", "只执行动作块前缀", check_prefix),
    ("D03", "试抬的真实观测证据", check_lift),
)


def main():
    """加载指定练习实现，运行所选检查并返回整体通过状态。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", type=int, nargs="*", help="只检查指定题号，1 至 6")
    parser.add_argument("--file", type=Path, default=HERE / "flow_matching_basics.py")
    args = parser.parse_args()
    if any(number < 1 or number > len(CHECKS) for number in args.numbers):
        parser.error("题号为 1 至 6。")

    spec = importlib.util.spec_from_file_location("exercise", args.file.resolve())
    exercise = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exercise)

    failed = 0
    for number, (code, title, check) in enumerate(CHECKS, start=1):
        if args.numbers and number not in args.numbers:
            continue
        try:
            check(exercise)
        except NotImplementedError:
            print(f"{code} {title} — 尚未做")
        except (AssertionError, AttributeError, TypeError, ValueError, IndexError) as exc:
            failed += 1
            print(f"{code} {title} — 需要再检查\n{exc}")
        else:
            print(f"{code} {title} — 通过")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
