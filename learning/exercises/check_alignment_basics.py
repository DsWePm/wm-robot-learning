"""检查 alignment_basics.py 里的练习题，并告诉你没过的原因。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/exercises/check_alignment_basics.py          # 检查全部
    bash scripts/run.sh python ~/Job/learning/exercises/check_alignment_basics.py 2 4      # 只检查 R02、R04
    bash scripts/run.sh python ~/Job/learning/exercises/check_alignment_basics.py --file 别的文件.py   # 检查别的文件（如参考答案）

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
ap.add_argument("numbers", nargs="*", type=int, help="只检查这些题号（如 2 4）；不写就检查全部")
ap.add_argument("--file", default=str(HERE / "alignment_basics.py"), help="要检查的练习文件，默认是你的 alignment_basics.py")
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


# ---------------------------------------------------------------- R01 - R06
@exercise(1, "轨迹误差（厘米）")
def _():
    """检查第 1 题：轨迹误差（厘米），包含既有的边界和反向用例。"""
    sim = np.array([[0, 0, 0], [0.03, 0.04, 0]], float)
    demo = np.array([[0, 0, 0.01], [0, 0, 0], [1, 1, 1]], float)
    r = np.asarray(mod.r01_traj_error_cm(sim, demo))
    check("例子 → [1.0, 5.0]（长度不同，取共同长度 2）", r.shape == (2,) and np.allclose(r, [1.0, 5.0]), f"实际 {r!r}；先截到 min(n1,n2)，每步一个距离，再乘 100")
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(6, 3)), rng.normal(size=(9, 3))
    r = np.asarray(mod.r01_traj_error_cm(a, b))
    check("随机数据：形状 (6,)、数值正确", r.shape == (6,) and np.allclose(r, np.linalg.norm(a - b[:6], axis=1) * 100), "沿 axis=1 求范数")
    r = np.asarray(mod.r01_traj_error_cm(b, a))
    check("仿真轨迹比示教长时也只取共同长度 (6,)", r.shape == (6,) and np.allclose(r, np.linalg.norm(b[:6] - a, axis=1) * 100),
          "n 要取两者长度的较小值，不能只看其中一个")


@exercise(2, "按时间对齐假设展开动作")
def _():
    """检查第 2 题：按时间对齐假设展开动作，包含既有的边界和反向用例。"""
    A = np.arange(6, dtype=float).reshape(3, 2)
    r = np.asarray(mod.r02_expand_actions(A, 2))
    check("repeat=2 → a0,a0,a1,a1,a2,a2", r.shape == (6, 2) and np.array_equal(r, A[[0, 0, 1, 1, 2, 2]]),
          f"实际顺序 {r[:, 0].tolist() if r.ndim == 2 else r}；np.tile 是整段重复，要用 np.repeat(axis=0)")
    r1 = np.asarray(mod.r02_expand_actions(A, 1))
    check("repeat=1 → 原样", np.array_equal(r1, A), "")


@exercise(3, "把仿真轨迹按帧对齐")
def _():
    """检查第 3 题：把仿真轨迹按帧对齐，包含既有的边界和反向用例。"""
    S = np.arange(7, dtype=float)[:, None] * np.ones((1, 2))
    r = np.asarray(mod.r03_frames_from_sim(S, 2, 3))
    check("repeat=2、取 3 帧 → 第 0、2、4 行", r.shape == (3, 2) and np.array_equal(r[:, 0], [0, 2, 4]), f"实际 {r[:, 0].tolist() if r.ndim == 2 else r}；第 t 帧 = 第 t*repeat 行")
    r = np.asarray(mod.r03_frames_from_sim(S, 2, 10))
    check("帧数不够时只取能取到的（第 0、2、4、6 行）", r.shape == (4, 2) and np.array_equal(r[:, 0], [0, 2, 4, 6]), f"实际形状 {r.shape}")
    r = np.asarray(mod.r03_frames_from_sim(S, 1, 5))
    check("repeat=1 → 前 5 行", np.array_equal(r[:, 0], [0, 1, 2, 3, 4]), "")


@exercise(4, "最近邻与模糊度")
def _():
    """检查第 4 题：最近邻与模糊度，包含既有的边界和反向用例。"""
    r = mod.r04_nearest_with_ratio([3.0, 1.0, 2.0])
    check("例子 → (1, 1.0, 2.0, 0.5)", tuple(r) == (1, 1.0, 2.0, 0.5), f"实际 {r!r}；用 argsort 保留原下标")
    check("返回 Python 类型", type(r[0]) is int and all(type(x) is float for x in r[1:]), f"类型 {[type(x).__name__ for x in r]}；用 int()、float() 转")
    r = mod.r04_nearest_with_ratio(np.array([5.0, 4.9, 9.0, 4.95]))
    check("比值接近 1 的情况", r[0] == 1 and abs(r[3] - 4.9 / 4.95) < 1e-12, f"实际 {r!r}")


@exercise(5, "多次重放的最大差")
def _():
    """检查第 5 题：多次重放的最大差，包含既有的边界和反向用例。"""
    runs = [np.zeros((2, 3)), np.array([[0, 0, 0], [0, 0.01, 0], [9, 9, 9]], float)]
    r = mod.r05_max_pairwise_gap_cm(runs)
    check("例子 → 1.0（只比共同长度）", isinstance(r, float) and abs(r - 1.0) < 1e-9, f"实际 {r!r}")
    runs = [np.zeros((3, 3)), np.array([[0, 0, 0.01]] * 3, float), np.array([[0, 0, 0.02]] * 3, float)]
    r = mod.r05_max_pairwise_gap_cm(runs)
    check("三次重放：相邻两次只差 1 cm，第 1、3 次差 2 cm（不只比相邻）", abs(r - 2.0) < 1e-9, f"实际 {r!r}；要比较所有两两组合")
    runs = [np.zeros((3, 3)), np.array([[0, 0, 0.02]] * 3, float), np.zeros((3, 3))]
    check("顺序不影响结果", abs(mod.r05_max_pairwise_gap_cm(runs) - 2.0) < 1e-9, "")
    check("只有一次 → 0.0", mod.r05_max_pairwise_gap_cm([np.zeros((4, 3))]) == 0.0, "")


@exercise(6, "分支数据的耗时估算")
def _():
    """检查第 6 题：分支数据的耗时估算，包含既有的边界和反向用例。"""
    r = mod.r06_branch_hours(500, 50, 16, 12.4)
    check("例子 → 约 0.739 小时", isinstance(r, float) and abs(r - 500 * 66 / 12.4 / 3600) < 1e-9, f"实际 {r!r}；每条 = 前缀 + 块，再除以速度，秒换小时")
    check("前缀为 0 时只算块", abs(mod.r06_branch_hours(3600, 0, 10, 10.0) - 1.0) < 1e-12, "")
    try:
        mod.r06_branch_hours(10, 1, 1, 0)
        ok = False
    except ValueError:
        ok = True
    check("速度 ≤ 0 → ValueError", ok, "对 steps_per_sec <= 0 raise ValueError")


# ---------------------------------------------------------------- R07
_KEYS = {"q1": "227effd0f0211c62", "q2": "3d9c97ee45947882", "q3": "14099ffd7333e442", "q4": "61f643a360ded8f5", "q5": "efeafc86344da0b5",
         "q6": "18cb69e7d9c041e4", "q7": "45ff49923feb7859", "q8": "39f95f59afaa9522", "q9": "8b77cfcdcf7bee66", "q10": "d6ea6e76ddfa07a3"}
_WHY = {
    "q1": ("H1 误差 1.6 cm、画面相似度 0.97；H2 误差 16.7 cm、一次都没成功。", "看 replay-alignment.md 第 1 节的表：哪个假设的误差小？"),
    "q2": ("元数据写的 10 fps 不等于“一帧两步”；用重放误差这种可检验的指标才能定。", "这件事里我们是靠什么判断出真相的？"),
    "q3": ("最近只比第二近近 2%，好几个候选差不多近，选哪个都像；官方初始状态的画面只差几厘米的物体位置。", "比值接近 1 意味着什么？"),
    "q4": ("若真从官方初始状态出发，起始位置应几乎重合（接近 0）；0.5 cm 说明相近但不同。物体位置没记录，所以是推断。", "如果真是从官方初始状态出发，距离应该是多少？"),
    "q5": ("起点误差小了，开环累积的偏差也小，抓放更容易成功。", "两次匹配唯一的区别是起点有多准。"),
    "q6": ("否则同一个动作两次的结果就不同，反事实测试分不清是动作的作用还是仿真自己的变化。", "反事实测试比较的是什么？噪声从哪来？"),
    "q7": ("只有“reset 后从头执行”被验证为逐位确定；只恢复物理状态时，没被恢复的内部状态可能不同（我们还没查清是哪个）。", "哪种做法的确定性是被实测过的？"),
    "q8": ("1,000,000 ÷ 12.4 ÷ 3600 ≈ 22.4 小时（推断，单环境、含渲染）。", "自己算一下：步数 ÷ 每秒步数 ÷ 3600。"),
    "q9": ("起点和物理的小差别在开环下不断累积，接触阶段尤其敏感。", "开环重放和闭环控制的区别是什么？"),
    "q10": ("分支点只需合理；重要的是从分支点出发、同样的动作给出同样的结果。", "回想 D3 的决定：分支点要精确复现示教吗？"),
}


@exercise(7, "选择题：D1 的结论与“不能这么说”（填 QUIZ_ALIGN）")
def _():
    """检查第 7 题：选择题：D1 的结论与“不能这么说”（填 QUIZ_ALIGN），包含既有的边界和反向用例。"""
    quiz = mod.QUIZ_ALIGN
    if all(v is None for v in quiz.values()):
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
    print(f"\n== R{num:02d} {title}")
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
todo = [f"R{n:02d}" for n, s in status.items() if s == "todo"]
fail = [f"R{n:02d}" for n, s in status.items() if s == "fail"]
print(f"\n== 汇总：{n_pass}/{len(status)} 题通过" + (f"；未通过：{' '.join(fail)}" if fail else "") + (f"；尚未做：{' '.join(todo)}" if todo else ""))
raise SystemExit(0 if n_pass == len(status) else 1)
