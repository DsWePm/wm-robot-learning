"""检查 closed_loop_basics.py 里的练习题，并告诉你没过的原因。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/exercises/check_closed_loop_basics.py          # 检查全部
    bash scripts/run.sh python ~/Job/learning/exercises/check_closed_loop_basics.py 1 3      # 只检查 V01、V03
    bash scripts/run.sh python ~/Job/learning/exercises/check_closed_loop_basics.py --file 别的文件.py   # 检查别的文件（如参考答案）

还没做的题显示"尚未做"，不影响其他题。被检查的题全部通过，退出码为 0。
"""
import argparse
import hashlib
import importlib.util
import math
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("numbers", nargs="*", type=int, help="只检查这些题号（如 1 3）；不写就检查全部")
ap.add_argument("--file", default=str(HERE / "closed_loop_basics.py"), help="要检查的练习文件，默认是你的 closed_loop_basics.py")
args = ap.parse_args()
FILE = str(Path(args.file).expanduser().resolve())
spec = importlib.util.spec_from_file_location("exercise_module", FILE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

EXERCISES = []
current = {"ok": True}


def exercise(num, title):
    """登记练习编号和标题，返回注册对应检查函数的装饰器。"""
    def deco(fn):
        """把检查函数加入练习列表并原样返回，保持原函数行为。"""
        EXERCISES.append((num, title, fn))
        return fn
    return deco


def check(name, ok, hint=""):
    """记录当前题的一项检查及提示；失败会影响该题最终结果。"""
    current["ok"] = current["ok"] and bool(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f"\n          提示：{hint}"))


def info(msg):
    """打印辅助说明，不改变当前题的通过状态。"""
    print(f"  （信息）{msg}")


def _quat(axis, angle):
    """绕单位轴 axis 转 angle 弧度的四元数，robosuite 顺序 (x, y, z, w)。"""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.r_[axis * math.sin(angle / 2), math.cos(angle / 2)]


# ---------------------------------------------------------------- V01 - V06
@exercise(1, "四元数 → 轴角（robosuite 约定）")
def _():
    """检查第 1 题：四元数 → 轴角（robosuite 约定），包含既有的边界和反向用例。"""
    r = np.asarray(mod.v01_quat_to_axisangle([0, 0, 0, 1.0]), float)
    check("不旋转 (0,0,0,1) → [0,0,0]", r.shape == (3,) and np.allclose(r, 0), f"实际 {r!r}；den≈0 时返回零向量")
    r = np.asarray(mod.v01_quat_to_axisangle(_quat([0, 0, 1], math.pi / 2)), float)
    check("绕 z 转 90° → [0, 0, π/2]", np.allclose(r, [0, 0, math.pi / 2]), f"实际 {r!r}")
    r = np.asarray(mod.v01_quat_to_axisangle(_quat([1, 0, 0], 1.0)), float)
    check("绕 x 转 1 rad → [1, 0, 0]（w 在最后，不是第 0 个）", np.allclose(r, [1, 0, 0]),
          f"实际 {r!r}；robosuite 的顺序是 (x, y, z, w)，w = q[3]")
    r = np.asarray(mod.v01_quat_to_axisangle(_quat([0, 0, 1], 3.3)), float)
    check("转角大于 π（w < 0）时照样给出 3.3，不折回", np.allclose(r, [0, 0, 3.3]),
          f"实际 {r!r}；直接用 2·acos(w)，数据集第 4 维就跨过了 π")
    try:
        r = np.asarray(mod.v01_quat_to_axisangle([0, 0, 0, 1 + 1e-12]), float)
        ok = np.allclose(r, 0)
    except ValueError:
        ok = False
    check("w 因数值误差略大于 1 时不报错、返回零向量", ok, "先把 w 截到 [-1, 1]，否则 sqrt(1-w²) 或 acos(w) 会出错")
    rng = np.random.default_rng(0)
    ok = True
    for _ in range(20):
        ax, ang = rng.normal(size=3), rng.uniform(0.05, 6.2)
        r = np.asarray(mod.v01_quat_to_axisangle(_quat(ax, ang)), float)
        ok &= np.allclose(r, ax / np.linalg.norm(ax) * ang)
    check("20 个随机旋转：轴 × 角都对", ok, "公式是 (x,y,z) × 2·acos(w) / sqrt(1-w²)")


@exercise(2, "夹爪二值化")
def _():
    """检查第 2 题：夹爪二值化，包含既有的边界和反向用例。"""
    r = np.asarray(mod.v02_binarize_gripper([0.3, -0.2, 0.0, 1e-9]))
    check("[0.3, -0.2, 0.0, 1e-9] → [1, -1, -1, 1]", r.shape == (4,) and np.array_equal(r, [1, -1, -1, 1]),
          f"实际 {r!r}；> 0 才是 +1，0 算张开（−1），不能用 np.sign")
    check("返回浮点数组", np.issubdtype(r.dtype, np.floating), f"dtype 是 {r.dtype}；用 1.0 / -1.0")
    r = np.asarray(mod.v02_binarize_gripper(-0.7))
    check("标量 -0.7 → -1.0", r.shape == () and float(r) == -1.0, f"实际 {r!r}")


@exercise(3, "成功率的 Wilson 置信区间")
def _():
    """检查第 3 题：成功率的 Wilson 置信区间，包含既有的边界和反向用例。"""
    r = mod.v03_wilson_interval(50, 100)
    check("50/100 → (0.5, 约 0.4038, 约 0.5962)", len(r) == 3 and abs(r[0] - 0.5) < 1e-12 and abs(r[1] - 0.40383) < 1e-4 and abs(r[2] - 0.59617) < 1e-4,
          f"实际 {r!r}")
    check("返回 Python float", all(type(x) is float for x in r), f"类型 {[type(x).__name__ for x in r]}")
    r = mod.v03_wilson_interval(0, 50)
    check("0/50 → 下界 0、上界约 0.0713（不是长度为 0 的区间）", abs(r[1]) < 1e-9 and abs(r[2] - 0.07135) < 1e-4,
          f"实际 {r!r}；p ± 1.96·sqrt(p(1−p)/n) 在 p=0 时宽度为 0，这正是要用 Wilson 的原因")
    r = mod.v03_wilson_interval(1, 50)
    check("1/50 → 下界大于 0（普通公式会给负数）", r[1] > 0 and abs(r[1] - 0.003539) < 1e-4, f"实际 {r!r}")
    r = mod.v03_wilson_interval(62, 300)
    check("62/300（E1 第一次评估中 pooled 的总数）→ 约 (0.207, 0.165, 0.256)", abs(r[1] - 0.16474) < 1e-4 and abs(r[2] - 0.25610) < 1e-4,
          f"实际 {r!r}")
    try:
        mod.v03_wilson_interval(0, 0)
        ok = False
    except ValueError:
        ok = True
    check("n = 0 → ValueError", ok, "n <= 0 时 raise ValueError")


@exercise(4, "种子间的均值与标准差")
def _():
    """检查第 4 题：种子间的均值与标准差，包含既有的边界和反向用例。"""
    r = mod.v04_mean_std_over_seeds([0.62, 0.55, 0.70])
    check("[0.62, 0.55, 0.70] → (0.6233, 0.0613)", abs(r[0] - 0.623333) < 1e-5 and abs(r[1] - np.std([0.62, 0.55, 0.70])) < 1e-9,
          f"实际 {r!r}；标准差用 ddof=0（总体标准差）；ddof=1 会得到 0.0751")
    check("返回 Python float", all(type(x) is float for x in r), f"类型 {[type(x).__name__ for x in r]}")
    r = mod.v04_mean_std_over_seeds([0.3])
    check("只有一个种子 → 标准差 0.0", r == (0.3, 0.0) or (abs(r[0] - 0.3) < 1e-12 and r[1] == 0.0), f"实际 {r!r}；ddof=1 在只有一个值时会得到 nan")


@exercise(5, "成功所需步数：只在成功回合里算")
def _():
    """检查第 5 题：成功所需步数：只在成功回合里算，包含既有的边界和反向用例。"""
    r = mod.v05_median_steps_success([220, 90, 100, 220], [0, 1, 1, 0])
    check("[220,90,100,220] 与 [0,1,1,0] → 95.0", r == 95.0, f"实际 {r!r}；失败回合（停在上限 220）不能算进去")
    r = mod.v05_median_steps_success([80, 220, 120], [True, False, True])
    check("success 用 True/False 也行 → 100.0", r == 100.0, f"实际 {r!r}")
    check("返回 Python float", type(r) is float, f"类型 {type(r).__name__}")
    r = mod.v05_median_steps_success([220, 220], [0, 0])
    check("没有成功 → None", r is None, f"实际 {r!r}")


@exercise(6, "配对比较：McNemar 精确检验")
def _():
    """检查第 6 题：配对比较：McNemar 精确检验，包含既有的边界和反向用例。"""
    r = mod.v06_mcnemar_p([1, 1, 0, 0, 1], [1, 0, 1, 0, 0])
    check("例子 → (2, 1, 1.0)", tuple(r[:2]) == (2, 1) and abs(r[2] - 1.0) < 1e-12,
          f"实际 {r!r}；b = A 成功 B 失败 = 2，c = A 失败 B 成功 = 1；m=3，2·(C(3,0)+C(3,1))/8 = 1.0")
    a, b = [1] * 10 + [0] * 5, [0] * 10 + [0] * 5
    r = mod.v06_mcnemar_p(a, b)
    check("A 赢 10 次、B 赢 0 次 → p = 2/1024 ≈ 0.00195", tuple(r[:2]) == (10, 0) and abs(r[2] - 2 / 1024) < 1e-12,
          f"实际 {r!r}；忘了乘 2（双侧）会得到 0.00098")
    a = [1, 1, 1, 0, 0, 0, 1, 1, 0, 0]
    b = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0]
    r = mod.v06_mcnemar_p(a, b)
    check("3 比 3 → p = 1.0（不能超过 1）", tuple(r[:2]) == (3, 3) and r[2] == 1.0, f"实际 {r!r}；用 min(1.0, 2·tail)")
    r = mod.v06_mcnemar_p([1, 1, 0, 0] + [1] * 40, [1, 0, 1, 0] + [1] * 40)
    check("“都成功”“都失败”的配对不影响结果 → (1, 1, 1.0)", tuple(r[:2]) == (1, 1) and r[2] == 1.0,
          f"实际 {r!r}；只数结果不同的配对")
    r = mod.v06_mcnemar_p([0, 0, 1], [0, 0, 1])
    check("完全一样 → (0, 0, 1.0)", tuple(r[:2]) == (0, 0) and r[2] == 1.0, f"实际 {r!r}；m = 0 时 p = 1.0")
    r = mod.v06_mcnemar_p([True] * 37 + [False] * 62, [False] * 37 + [True] * 62)
    check("37 比 62（E1 第一次评估 pooled 对 conv1x1 的不一致配对）→ p ≈ 0.0154",
          tuple(r[:2]) == (37, 62) and abs(r[2] - 0.015403) < 1e-4, f"实际 {r!r}")
    check("b、c 是 Python int，p 是 float", type(r[0]) is int and type(r[1]) is int and type(r[2]) is float,
          f"类型 {[type(x).__name__ for x in r]}")


# ---------------------------------------------------------------- V07
_KEYS = {"q1": "227effd0f0211c62", "q2": "3d9c97ee45947882", "q3": "74fe5019edcd7810", "q4": "b634a8333266441f", "q5": "efeafc86344da0b5", "q6": "621f4cab9e29d186", "q7": "242d38a9a6e8adda", "q8": "85b91a1895880ced", "q9": "b25dce13077091b1", "q10": "c69a9867de9de4cc"}
_WHY = {
    "q1": ('配对检验支持“这 3 对网络里 conv1x1 赢得多”，且任务 34 上没有差别；方法层面要看种子，3 个种子里有 1 个反过来。', '任务 34 上的 p 值是多少？“方法更好”需要看哪一层的差别？'),
    "q2": ('同一个初始状态上两者都成功或都失败，说明不了谁更好；只看结果不同的配对，就去掉了初始状态难易的影响。', '配对数据里，哪些配对能说明“谁更好”？'),
    "q3": ('p = 0 时 p(1−p) = 0，区间宽度为 0；Wilson 区间在 0 和 1 附近仍然合理。', '把 p = 0 代进公式算算宽度。'),
    "q4": ('排查顺序：网络逐位相同 → 机械臂轨迹逐位相同但画面不同 → 逐个比物体位置，柜子和炉子挪了 1–2 cm；读代码确认它们由全局 np.random 摆放、不在初始状态里。', '排查时，物理和网络都被证明是确定的；画面不同是因为什么变了？'),
    "q5": ('D1 只比了末端轨迹；机械臂轨迹确实逐位相同，但画面里的柜子和炉子每次 reset 位置不同。', 'D1 比较的是哪个量？策略实际看到的是哪个量？'),
    "q6": ('若结果稳定，翻转比例应接近 0；实测 22–27%，更接近“两次完全独立”的 35–43%。', '如果策略很稳，换个无关的摆放，翻转比例应该是多少？'),
    "q7": ('物理逐位确定，开环重放的轨迹不受渲染影响；渲染噪声只是个别帧的几个像素。', '渲染差异会不会改变事先定好的动作产生的物理轨迹？'),
    "q8": ('相关的方向与预期一致，但 n = 6、p = 0.08，不足以下结论。', '6 个点、p = 0.08 的相关能说明多少？'),
    "q9": ('回合层面的 p 值只说明这几个网络之间的差别；方法层面要看训练种子之间的差别，需要更多种子。', '“方法更好”是关于哪一层随机性的结论？'),
    "q10": ('固定摆放 + 物理确定，回放就能复现大多数回合；GPU 渲染噪声在闭环里会被放大，所以必须核对并报告对不上的回合。', '本次实测：两个不同进程跑同样的回合，结果都一样吗？'),
}


@exercise(7, "选择题：E1 的结论与“不能这么说”（填 QUIZ_CLOSED_LOOP）")
def _():
    """检查第 7 题：选择题：E1 的结论与“不能这么说”（填 QUIZ_CLOSED_LOOP），包含既有的边界和反向用例。"""
    quiz = mod.QUIZ_CLOSED_LOOP
    if not _KEYS or all(v is None for v in quiz.values()):
        raise NotImplementedError
    for q in _KEYS:
        ans = quiz.get(q)
        if ans is None:
            check(f"{q}", False, "还没有填答案")
            continue
        letter = str(ans).strip().upper()
        if hashlib.sha256(f"{q}:{letter}".encode()).hexdigest()[:16] == _KEYS[q]:
            check(f"{q}（你选 {letter}）", True)
            info(f"{q} 解释：{_WHY[q][0]}")
        else:
            check(f"{q}（你选 {letter}）", False, _WHY[q][1])


# ---------------------------------------------------------------- 运行
status = {}
for num, title, fn in EXERCISES:
    if args.numbers and num not in args.numbers:
        continue
    print(f"\n== V{num:02d} {title}")
    current["ok"] = True
    try:
        fn()
        status[num] = "pass" if current["ok"] else "fail"
    except NotImplementedError:
        status[num] = "todo"
        print("  [----] 尚未做（还是 NotImplementedError / 还没填答案）")
    except Exception as e:
        status[num] = "fail"
        print(f"  [FAIL] 运行时出错：{type(e).__name__}: {e}")
        frames = [f for f in traceback.extract_tb(e.__traceback__) if Path(f.filename).resolve() == Path(FILE)]
        if frames:
            print(f"          出错位置：{Path(FILE).name} 第 {frames[-1].lineno} 行  {frames[-1].line}")

n_pass = sum(s == "pass" for s in status.values())
todo = [f"V{n:02d}" for n, s in status.items() if s == "todo"]
fail = [f"V{n:02d}" for n, s in status.items() if s == "fail"]
print(f"\n== 汇总：{n_pass}/{len(status)} 题通过" + (f"；未通过：{' '.join(fail)}" if fail else "") + (f"；尚未做：{' '.join(todo)}" if todo else ""))
raise SystemExit(0 if n_pass == len(status) else 1)
