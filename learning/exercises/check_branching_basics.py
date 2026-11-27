"""检查 branching_basics.py 里的练习题，并告诉你没过的原因。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/exercises/check_branching_basics.py          # 检查全部
    bash scripts/run.sh python ~/Job/learning/exercises/check_branching_basics.py 1 5      # 只检查 K01、K05
    bash scripts/run.sh python ~/Job/learning/exercises/check_branching_basics.py --file 别的文件.py   # 检查别的文件（如参考答案）

还没做的题显示"尚未做"，不影响其他题。被检查的题全部通过，退出码为 0。
"""
import argparse
import hashlib
import importlib.util
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("numbers", nargs="*", type=int, help="只检查这些题号（如 1 5）；不写就检查全部")
ap.add_argument("--file", default=str(HERE / "branching_basics.py"), help="要检查的练习文件，默认是你的 branching_basics.py")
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


def _acts(grip):
    """按给定夹爪序列构造七维动作数组，其余控制量置零。"""
    A = np.zeros((len(grip), 7))
    A[:, 6] = grip
    return A


# ---------------------------------------------------------------- K01 - K06
@exercise(1, "从示教动作里找抓取、松开时刻")
def _():
    """检查第 1 题：从示教动作里找抓取、松开时刻，包含既有的边界和反向用例。"""
    r = mod.k01_gripper_keypoints(_acts([-1, -1, 1, 1, -1]))
    check("[-1,-1,1,1,-1] → (2, 4)", tuple(r) == (2, 4), f"实际 {r!r}；np.diff 的结果比原数组短 1，下标要 +1")
    r = mod.k01_gripper_keypoints(_acts([-1, 1, -1, 1, 1, -1, -1]))
    check("反复抓：[-1,1,-1,1,1,-1,-1] → (1, 5)（第一次抓、最后一次放）", tuple(r) == (1, 5), f"实际 {r!r}；松开要取 grasp 之后的最后一次")
    r = mod.k01_gripper_keypoints(_acts([1, 1, -1, -1]))
    check("一开始就闭合：[1,1,-1,-1] → (0, 2)", tuple(r) == (0, 2), f"实际 {r!r}")
    r = mod.k01_gripper_keypoints(_acts([-1, -1, 1, 1]))
    check("只闭合不松开 → (2, None)", tuple(r) == (2, None), f"实际 {r!r}")
    r = mod.k01_gripper_keypoints(_acts([-1, -1, -1]))
    check("从没闭合 → (None, None)", tuple(r) == (None, None), f"实际 {r!r}")
    r = mod.k01_gripper_keypoints(_acts([-1, 1, -1, -1, 1, 1]))
    check("先松开再抓：[-1,1,-1,-1,1,1] → (1, 2)", tuple(r) == (1, 2), f"实际 {r!r}")
    r = mod.k01_gripper_keypoints(_acts([1, -1, -1, 1, -1]))
    check("开头闭合、中途松开又抓又放：[1,-1,-1,1,-1] → (0, 4)", tuple(r) == (0, 4), f"实际 {r!r}")
    r = mod.k01_gripper_keypoints(_acts([-1, 1, 1, -1, -1]))
    check("返回 Python int", all(type(x) is int for x in r), f"类型 {[type(x).__name__ for x in r]}；用 int() 转")


@exercise(2, "平移偏置：动作要加多少")
def _():
    """检查第 2 题：平移偏置：动作要加多少，包含既有的边界和反向用例。"""
    r = np.asarray(mod.k02_translate_bias(1.78, (1, 0, 0)), float)
    check("1.78 cm 沿 x → [0.1, 0, 0]", r.shape == (3,) and np.allclose(r, [0.1, 0, 0]), f"实际 {r!r}；厘米 ÷ 增益（厘米/动作单位）")
    r = np.asarray(mod.k02_translate_bias(5.0, (3, 4, 0)), float)
    check("方向 (3,4,0) 先归一化成 (0.6,0.8,0)", np.allclose(r, [5 * 0.6 / 17.8, 5 * 0.8 / 19.7, 0]), f"实际 {r!r}")
    r = np.asarray(mod.k02_translate_bias(2.0, (0, 0, 1), gain_cm_per_unit=(10, 10, 20)), float)
    check("用传进来的增益：2 cm 沿 z、增益 20 → 0.1", np.allclose(r, [0, 0, 0.1]), f"实际 {r!r}")
    r = np.asarray(mod.k02_translate_bias(2.0, (1, 1, 0)), float)
    disp = r * np.array([17.8, 19.7, 19.4])
    check("换回厘米后，偏移的长度正好是 2 cm", abs(np.linalg.norm(disp) - 2.0) < 1e-9, f"实际偏移 {np.linalg.norm(disp):.4f} cm")


@exercise(3, "夹爪翻转窗口")
def _():
    """检查第 3 题：夹爪翻转窗口，包含既有的边界和反向用例。"""
    base = np.zeros((16, 7)); base[:, 6] = -1; base[:, 0] = 0.3
    keep = base.copy()
    r = np.asarray(mod.k03_flip_window(base, 4, 3), float)
    exp = keep.copy(); exp[4:7, 6] = 1
    check("第 4–6 步夹爪 -1 → +1，其余不变", r.shape == (16, 7) and np.array_equal(r, exp), "只改下标 6 这一维、只改窗口里的步")
    check("没有修改传进来的数组", np.array_equal(base, keep), "先复制：np.array(chunk, copy=True)")
    r = np.asarray(mod.k03_flip_window(exp, 4, 3), float)
    check("再翻一次就回到原样", np.array_equal(r, keep), "")


@exercise(4, "噪声累积：独立 vs 整块")
def _():
    """检查第 4 题：噪声累积：独立 vs 整块，包含既有的边界和反向用例。"""
    a, b = mod.k04_cumulative_std(0.1, 16, False), mod.k04_cumulative_std(0.1, 16, True)
    check("σ=0.1、n=16：独立 0.4、整块 1.6", abs(a - 0.4) < 1e-12 and abs(b - 1.6) < 1e-12, f"实际 {a!r}, {b!r}")
    check("返回 Python float", type(a) is float and type(b) is float, f"类型 {type(a).__name__}, {type(b).__name__}")
    rng = np.random.default_rng(0)
    sim_iid = rng.normal(0, 0.1, (20000, 16)).sum(1).std()
    check("与模拟一致：独立噪声 16 步累积的标准差 ≈ 0.4", abs(mod.k04_cumulative_std(0.1, 16, False) - sim_iid) < 0.01, f"模拟值 {sim_iid:.3f}")


@exercise(5, "分支点前缀检查（基准取落稳之后）")
def _():
    """检查第 5 题：分支点前缀检查（基准取落稳之后），包含既有的边界和反向用例。"""
    T = 40
    bowl = np.tile([0.0, 0.2, 0.898], (T, 1)); bowl[0, 2], bowl[1, 2], bowl[2, 2] = 0.970, 0.959, 0.925    # 开头下落约 7 cm
    eef = np.tile([0.0, 0.0, 1.10], (T, 1))
    succ = np.zeros(T, bool)
    check("碗只是开头下落、之后没动 → grasp 合理", mod.k05_prefix_ok("grasp", 20, bowl, eef, succ, rest=5) is True,
          "基准要用 bowl[rest]（落稳之后），不能用 bowl[0]")
    b2 = bowl.copy(); b2[15:, 0] += 0.02
    check("碗被碰动 2 cm → grasp 不合理", mod.k05_prefix_ok("grasp", 20, b2, eef, succ, rest=5) is False, "三维距离 ≥ 1 cm 就不合理")
    b3 = bowl.copy(); b3[25:, 2] = 0.95; e3 = eef.copy(); e3[25:] = b3[25:] + [0, 0, 0.06]
    check("碗被抬高 5 cm、离末端 6 cm → release 合理", mod.k05_prefix_ok("release", 30, b3, e3, succ, rest=5) is True, "")
    e4 = eef.copy(); e4[25:] = b3[25:] + [0, 0, 0.12]
    check("碗抬着但离末端 12 cm → release 不合理", mod.k05_prefix_ok("release", 30, b3, e4, succ, rest=5) is False, "还要检查碗与末端距离 < 8 cm")
    s5 = succ.copy(); s5[20] = True
    check("已经成功 → 不合理（任何类型）", mod.k05_prefix_ok("uniform", 20, bowl, eef, s5, rest=5) is False, "先判断 success[t]")
    check("其他类型、没成功 → 合理", mod.k05_prefix_ok("uniform", 20, bowl, eef, succ, rest=5) is True, "")


@exercise(6, "抬起高度的基准")
def _():
    """检查第 6 题：抬起高度的基准，包含既有的边界和反向用例。"""
    z = np.array([0.968, 0.966, 0.950, 0.930, 0.905, 0.899])        # 松开前的分支：一开始就抬着，然后放下
    m, lifted = mod.k06_lift_outcome(z, 0.898)
    check("相对桌面（z_rest=0.898）：最大抬起 7.0 cm、lifted=True", abs(m - 7.0) < 1e-6 and lifted is True,
          f"实际 {m!r}, {lifted!r}；基准用 z_rest，不能用分支第一帧")
    m, lifted = mod.k06_lift_outcome(np.array([0.898, 0.899, 0.910]), 0.898)
    check("只抬了 1.2 cm → lifted=False", abs(m - 1.2) < 1e-6 and lifted is False, f"实际 {m!r}, {lifted!r}")
    check("类型：float、bool", type(m) is float and type(lifted) is bool, f"类型 {type(m).__name__}, {type(lifted).__name__}")


# ---------------------------------------------------------------- K07
_KEYS = {"q1": "2ed998b1c344f5ae", "q2": "a198764dd93a2468", "q3": "d5f422b11cb8ed07", "q4": "a6a6f68440a92e3f", "q5": "e9553ba3f8392957", "q6": "677f08c5828077d7", "q7": "c3517a560386cbb8", "q8": "ed667e46575cf9cf", "q9": "5a550ad9dae9fbe6", "q10": "0aee29e1a42fd42c"}
_WHY = {
    "q1": ('官方初始状态里物体悬在空中，碗在开头约 3 步从 0.970 落到 0.898（实测）；第 0 步不是碗在桌上的位置。', '看 D4 冒烟测试：碗在第 1–3 步发生了什么？'),
    "q2": ('在决定之前换动作，才有“抓住／抓空”的分叉；碗已被夹住后，多数动作的后果差不多。', '分支的目的是什么？什么时候换动作后果差别最大？'),
    "q3": ('独立噪声的累积标准差 σ√n，整块偏置 σn；16 步时相差 4 倍。', '做一下 K04。'),
    "q4": ('物理逐位确定：reset 后按记录的动作重放，到达的状态与记录逐位相同。', 'prefix_bitexact 比较的是哪两个东西？'),
    "q5": ('延迟出现的后果要多跑几步才看得到；分支长度要 ≥ k；动作被记录，所以谁控制都是有效数据。', '抓空在哪一步才看得出来？k 和分支长度什么关系？'),
    "q6": ('避免“画面来源”和“是否扰动”完全相关，变成新的捷径。', '如果只有扰动分支用我们的渲染，WM 能靠什么分辨它们？'),
    "q7": ('意图头学的是“专家会怎么做”，只有示教动作才是这个标签；扰动和 BC 的动作要掩掉。', '意图头要学的是谁的动作？'),
    "q8": ('数据的价值在于“这些动作 → 这些真实后果”，记录本身是真的；只是闭环部分重跑时不逐位一样。', '这条分支记录的动作和后果是真的吗？'),
    "q9": ('后果不随扰动变化的阶段，反事实信息少；信息集中在后果容易被改变的阶段（例如抓取前）。', '“和对照一样”说明扰动改变了什么？'),
    "q10": ('测试分区的示教 WM 从没见过，用它的分支检验 WM 是否学会“动作 → 后果”。', '为什么要按示教划分，而不是按分支随机划分？'),
}


@exercise(7, "选择题：D4 的做法与理由（填 QUIZ_BRANCH）")
def _():
    """检查第 7 题：选择题：D4 的做法与理由（填 QUIZ_BRANCH），包含既有的边界和反向用例。"""
    quiz = mod.QUIZ_BRANCH
    if all(v is None for v in quiz.values()):
        raise NotImplementedError
    for q in _KEYS:
        ans = quiz.get(q)
        if ans is None:
            check(f"{q}", False, "还没有填答案")
            continue
        letter = str(ans).strip().upper()
        if hashlib.sha256(f"branch-{q}:{letter}".encode()).hexdigest()[:16] == _KEYS[q]:
            check(f"{q}（你选 {letter}）", True)
            info(f"{q} 解释：{_WHY[q][0]}")
        else:
            check(f"{q}（你选 {letter}）", False, _WHY[q][1])


# ---------------------------------------------------------------- 运行
status = {}
for num, title, fn in EXERCISES:
    if args.numbers and num not in args.numbers:
        continue
    print(f"\n== K{num:02d} {title}")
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
todo = [f"K{n:02d}" for n, s in status.items() if s == "todo"]
fail = [f"K{n:02d}" for n, s in status.items() if s == "fail"]
print(f"\n== 汇总：{n_pass}/{len(status)} 题通过" + (f"；未通过：{' '.join(fail)}" if fail else "") + (f"；尚未做：{' '.join(todo)}" if todo else ""))
raise SystemExit(0 if n_pass == len(status) else 1)
