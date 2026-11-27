"""检查 data_audit_basics.py 里的练习题，并告诉你没过的原因。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/exercises/check_data_audit_basics.py          # 检查全部
    bash scripts/run.sh python ~/Job/learning/exercises/check_data_audit_basics.py 2 6      # 只检查 A02、A06
    bash scripts/run.sh python ~/Job/learning/exercises/check_data_audit_basics.py --file 别的文件.py   # 检查别的文件（如参考答案）

还没做的题显示"尚未做"，不影响其他题。被检查的题全部通过，退出码为 0。
测试数据都是专门挑的：每题有一两个"容易写错的情形"，过了说明你避开了那些坑。
"""
import argparse
import hashlib
import importlib.util
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("numbers", nargs="*", type=int, help="只检查这些题号（如 2 6）；不写就检查全部")
ap.add_argument("--file", default=str(HERE / "data_audit_basics.py"), help="要检查的练习文件，默认是你的 data_audit_basics.py")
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


def is_bool(x):
    """检查结果是否为 Python 或 NumPy 布尔值。"""
    return isinstance(x, (bool, np.bool_))


# ---------------------------------------------------------------- A01 - A07
@exercise(1, "把“每格一个数组”的列叠成矩阵")
def _():
    """检查第 1 题：把“每格一个数组”的列叠成矩阵，包含既有的边界和反向用例。"""
    rng = np.random.default_rng(0)
    cells = [rng.normal(size=8).astype(np.float32) for _ in range(6)]
    col = pd.Series(cells)
    got = mod.a01_stack_cells(col)
    check("形状 (6, 8)", isinstance(got, np.ndarray) and got.shape == (6, 8),
          f"实际 {getattr(got, 'shape', None)}。col.values 只是形状 (6,) 的对象数组；np.stack(col.to_numpy()) 才会叠成 (6, 8)")
    check("类型是 float64", isinstance(got, np.ndarray) and got.dtype == np.float64, f"实际 {getattr(got, 'dtype', None)}；末尾 .astype(np.float64)")
    check("数值与原来每格的数组一一对应", isinstance(got, np.ndarray) and got.shape == (6, 8) and all(np.allclose(got[i], cells[i]) for i in range(6)), "")
    one = mod.a01_stack_cells(pd.Series([cells[0]]))
    check("只有 1 行时形状是 (1, 8)", isinstance(one, np.ndarray) and one.shape == (1, 8), f"实际 {getattr(one, 'shape', None)}")


@exercise(2, "时间戳检查（float32 要用容差）")
def _():
    """检查第 2 题：时间戳检查（float32 要用容差），包含既有的边界和反向用例。"""
    good = (np.arange(84, dtype=np.float32) / np.float32(10))
    r = mod.a02_timestamps_ok(good, 10)
    check("返回 Python bool", is_bool(r), f"实际类型 {type(r).__name__}；np.allclose 的结果外面包 bool(...)")
    check("float32 的 0, 0.1, 0.2, … 判为正常", r is True or r == True, "float32 的间隔会是 0.0999999 之类，不能用 ==；用 np.allclose(..., atol=1e-4, rtol=0)")
    check("不从 0 开始 → False", mod.a02_timestamps_ok(good + np.float32(0.1), 10) == False, "还要检查第一个时间戳约等于 0")
    gap = np.delete(good, 40)
    check("缺了一帧（出现 0.2 的间隔）→ False", mod.a02_timestamps_ok(gap, 10) == False, "每一个相邻间隔都要约等于 1/fps")
    jit = good.copy()
    jit[30] += np.float32(0.002)
    check("某一帧抖动 0.002 秒（超过容差）→ False", mod.a02_timestamps_ok(jit, 10) == False, "容差 atol=1e-4")
    check("只有一个时间戳 [0.0] → True", mod.a02_timestamps_ok(np.array([0.0], dtype=np.float32), 10) == True, "diff 为空时 allclose 返回 True；只需检查第一个")
    check("帧率 20 的数据：fps=20 → True；fps=10 → False",
          mod.a02_timestamps_ok(np.arange(50, dtype=np.float32) / np.float32(20), 20) == True and mod.a02_timestamps_ok(np.arange(50, dtype=np.float32) / np.float32(20), 10) == False,
          "间隔应与 1/fps 比较")


@exercise(3, "有限值 + 范围检查（NaN 陷阱）")
def _():
    """检查第 3 题：有限值 + 范围检查（NaN 陷阱），包含既有的边界和反向用例。"""
    cases = [(np.array([0.5, 0.2, -1.0, 1.0]), True, "含端点 -1、1，全部在范围内"),
             (np.array([0.5, np.nan, 0.2]), False, "含 NaN（其余都在范围内）"),
             (np.array([0.5, np.inf]), False, "含 +inf"),
             (np.array([0.5, -np.inf]), False, "含 -inf"),
             (np.array([0.3, 1.0000001]), False, "超出上界一点点"),
             (np.array([[0.1, -1.5], [0.2, 0.3]]), False, "二维数组，有一个低于下界")]
    for a, want, desc in cases:
        r = mod.a03_finite_in_range(a, -1, 1)
        check(f"{desc} → {want}", is_bool(r) and bool(r) == want,
              f"实际 {r!r}。NaN 与任何数比较都为假，所以含 NaN 的数据在 `(a < lo) | (a > hi)` 里不会被抓到；先 np.isfinite(a).all()，再比较范围")


@exercise(4, "夹爪取值统计与翻转次数")
def _():
    """检查第 4 题：夹爪取值统计与翻转次数，包含既有的边界和反向用例。"""
    r = mod.a04_gripper_summary(np.array([-1, -1, 1, 1, 1, -1], dtype=np.float32))
    ok_form = isinstance(r, dict) and set(r) >= {"counts", "flips", "only_pm1"}
    check("返回含 counts、flips、only_pm1 的字典", ok_form, "return {'counts': {...}, 'flips': int, 'only_pm1': bool}")
    if not ok_form:
        return
    counts = {float(k): int(v) for k, v in r["counts"].items()}
    check("counts = {-1.0: 3, 1.0: 3}", counts == {-1.0: 3, 1.0: 3}, f"实际 {counts}；np.unique(grip, return_counts=True)")
    check("flips = 2（一次抓取、一次释放）", r["flips"] == 2, f"实际 {r['flips']}；(np.diff(grip) != 0).sum()，不是 diff 的总和")
    check("only_pm1 = True", r["only_pm1"] is True or r["only_pm1"] == True, "")
    r2 = mod.a04_gripper_summary(np.array([1, 1, 1, 1], dtype=np.float32))
    check("全程不变：flips = 0", r2["flips"] == 0, f"实际 {r2['flips']}")
    r3 = mod.a04_gripper_summary(np.array([-1, 0.5, 1], dtype=np.float32))
    check("出现 0.5 这样的值时 only_pm1 = False", r3["only_pm1"] is False or r3["only_pm1"] == False, "只允许 -1 与 +1")


@exercise(5, "逐维相关系数")
def _():
    """检查第 5 题：逐维相关系数，包含既有的边界和反向用例。"""
    rng = np.random.default_rng(1)
    a = rng.normal(size=(200, 3))
    b = np.stack([2 * a[:, 0] + 0.1 * rng.normal(size=200), -a[:, 1], rng.normal(size=200)], axis=1)
    got = np.asarray(mod.a05_diag_corr(a, b))
    check("形状 (3,)", got.shape == (3,), f"实际 {got.shape}。np.corrcoef(a, b) 会给出 6×6 的大矩阵；你要的是第 i 列对第 i 列")
    want = np.array([np.corrcoef(a[:, i], b[:, i])[0, 1] for i in range(3)])
    check("三个相关系数都对（≈ 1、-1、接近 0）", got.shape == (3,) and np.allclose(got, want, atol=1e-9), f"实际 {np.round(got, 3).tolist()}，应为 {np.round(want, 3).tolist()}")


@exercise(6, "滞后配对（负下标陷阱）")
def _():
    """检查第 6 题：滞后配对（负下标陷阱），包含既有的边界和反向用例。"""
    L, D = 6, 2
    a = np.stack([np.arange(L) * 1.0, np.arange(L) * 10.0], axis=1)             # a[t] = [t, 10t]
    d = np.stack([100.0 + np.arange(L - 1), 200.0 + np.arange(L - 1)], axis=1)   # d[j] = [100+j, 200+j]
    for k in (0, 1, -1, 3, -3, 10, -10):
        ts = [t for t in range(L) if 0 <= t + k < L - 1]
        wa = a[ts] if ts else np.zeros((0, D))
        wd = d[[t + k for t in ts]] if ts else np.zeros((0, D))
        out = mod.a06_lagged_pairs(a, d, k)
        ok_form = isinstance(out, tuple) and len(out) == 2
        if not ok_form:
            check(f"k={k:+d}：返回 (a_sel, d_sel)", False, "return a_sel, d_sel")
            return
        ga, gd = np.asarray(out[0]), np.asarray(out[1])
        check(f"k={k:+d}：配出 {len(ts)} 对，且每对都是 a[t] 配 d[t+k]", ga.shape == wa.shape and gd.shape == wd.shape and np.allclose(ga, wa) and np.allclose(gd, wd),
              f"实际 a_sel 的第一列 {ga[:, 0].tolist() if ga.ndim == 2 else ga}，d_sel 的第一列 {gd[:, 0].tolist() if gd.ndim == 2 else gd}；"
              f"应为 {wa[:, 0].tolist()} 和 {wd[:, 0].tolist()}。k 为负时 t+k 可能小于 0，Python 不会报错而是绕到末尾，必须显式检查 0 <= t+k < len(d)")


@exercise(7, "动作是增量还是绝对位置")
def _():
    """检查第 7 题：动作是增量还是绝对位置，包含既有的边界和反向用例。"""
    def ar(n, rho, rng):
        """构造具有指定形状和类型的审计检查数组。"""
        x = np.zeros((n, 3))
        for t in range(1, n):
            x[t] = rho * x[t - 1] + rng.normal(size=3) * np.sqrt(1 - rho ** 2)
        return x

    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        act = ar(300, 0.95, rng)
        s_delta = np.vstack([np.zeros(3), np.cumsum(0.1 * act, axis=0)[:-1]]) + 0.001 * rng.normal(size=(300, 3))     # s_{t+1} = s_t + 0.1·a_t（增量控制）
        s_abs = np.vstack([np.zeros(3), act[:-1]]) + 0.01 * rng.normal(size=(300, 3))                                    # s_t ≈ a_{t-1}（绝对位置控制）
        r1, r2 = mod.a07_looks_like_delta(act, s_delta), mod.a07_looks_like_delta(act, s_abs)
        check(f"种子 {seed}：增量控制的数据 → True", is_bool(r1) and bool(r1) is True, f"实际 {r1!r}。增量控制下动作与位置变化的相关接近 1，与位置本身相关较低")
        check(f"种子 {seed}：绝对位置控制的数据 → False", is_bool(r2) and bool(r2) is False, f"实际 {r2!r}。注意只用动作的前 N-1 行，并且两种相关用的是同样这些行")


# ---------------------------------------------------------------- A08 选择题
_KEYS = {"q1": "227effd0f0211c62", "q2": "61e5302385b2dd82", "q3": "14099ffd7333e442", "q4": "0eca085218afe99a",
         "q5": "fbb43cbbf51767ad", "q6": "18cb69e7d9c041e4", "q7": "45ff49923feb7859", "q8": "89443923f22dc808"}
_WHY = {
    "q1": ("float32 无法精确表示 0.1，间隔会是 0.0999999 之类；要用带容差的比较。", "想想：float32 里的 0.1 真的恰好等于 0.1 吗？"),
    "q2": ("与位置变化高相关、与位置本身相关为负，支持“增量”；但这是相关性证据，不是严格证明，旋转部分更是未确认。", "两个相关系数，哪个高？再想想这类证据能证明到什么程度。"),
    "q3": ("索引约定仍是 t→t+1，实测效果约滞后一步（只比 k=0 高 0.017，没有预设标准，原因未验证）；不写“严格对应”，也不写“错位一帧”。", "k=+1 只比 k=0 高多少？这点差距够下“错位”的结论吗？"),
    "q4": ("动作序列很平滑时，错误的对齐也可能得到较高的相关，所以要比较不同滞后下的整条曲线再下结论。", "想想：如果动作变化很慢，相邻几个滞后会不会都得到差不多的相关？"),
    "q5": ("最后一帧的动作发出后没有后续状态记录，没有 s_{t+1} 可以对照，所以不参与单步预测；长度 L 的 episode 有 L−1 个转移。", "单步预测要成对的 (s_t, a_t) → s_{t+1}，最后一帧缺哪一半？"),
    "q6": ("有些检查是严格检验，有些只是合理性检查；自定的阈值要写明，不能把它们都说成“已证明”。", "阈值是谁定的？它能被当成客观证明吗？"),
    "q7": ("平台是统计到的事实；成因没验证就只能写“原因未验证”，并说明对模型的可能影响（这两维的真实意图可能被截断）。", "能直接观察到的是什么？推测出来的是什么？"),
    "q8": ("只审计一条会漏掉其他 episode 的问题；补救是对全部 episode 做合法性扫描，并把脚本存进仓库（本次的扫描脚本没存，是个遗憾）。", "审计一条能代表 91 条吗？怎么低成本地检查其余的？"),
}


@exercise(8, "选择题：结论怎么写、局限在哪（填 QUIZ_AUDIT）")
def _():
    """检查第 8 题：选择题：结论怎么写、局限在哪（填 QUIZ_AUDIT），包含既有的边界和反向用例。"""
    quiz = mod.QUIZ_AUDIT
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
    print(f"\n== A{num:02d} {title}")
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
todo = [f"A{n:02d}" for n, s in status.items() if s == "todo"]
fail = [f"A{n:02d}" for n, s in status.items() if s == "fail"]
print(f"\n== 汇总：{n_pass}/{len(status)} 题通过" + (f"；未通过：{' '.join(fail)}" if fail else "") + (f"；尚未做：{' '.join(todo)}" if todo else ""))
raise SystemExit(0 if n_pass == len(status) else 1)
