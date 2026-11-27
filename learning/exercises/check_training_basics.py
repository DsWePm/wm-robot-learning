"""检查 training_basics.py 里的练习题，并告诉你没过的原因。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/exercises/check_training_basics.py          # 检查全部
    bash scripts/run.sh python ~/Job/learning/exercises/check_training_basics.py 1 3      # 只检查 T01、T03
    bash scripts/run.sh python ~/Job/learning/exercises/check_training_basics.py --file 别的文件.py   # 检查别的文件（如参考答案）

还没做的题显示"尚未做"，不影响其他题。被检查的题全部通过，退出码为 0。
测试数据都是专门挑的：每题有一两个"容易写错的情形"，过了说明你避开了那些坑。
"""
import argparse
import hashlib
import importlib.util
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("numbers", nargs="*", type=int, help="只检查这些题号（如 1 3）；不写就检查全部")
ap.add_argument("--file", default=str(HERE / "training_basics.py"), help="要检查的练习文件，默认是你的 training_basics.py")
args = ap.parse_args()
FILE = str(Path(args.file).expanduser().resolve())
spec = importlib.util.spec_from_file_location("exercise_module", FILE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

EXERCISES = []
current = {"ok": True}
NAN, INF = float("nan"), float("inf")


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


def num_eq(a, b, tol=1e-9):
    """在既有容差内比较两个数值。"""
    return isinstance(a, (float, int, np.floating)) and abs(a - b) < tol


# ---------------------------------------------------------------- T01 - T08
@exercise(1, "按验证损失选 best（含 NaN 陷阱）")
def _():
    """检查第 1 题：按验证损失选 best（含 NaN 陷阱），包含既有的边界和反向用例。"""
    cases = [({50: NAN, 100: 0.9, 150: 0.8, 200: 0.8}, 150, "含 NaN（排在最前），并列取更早的"), ({50: 0.9, 100: NAN, 150: 0.5}, 150, "NaN 在中间"),
             ({50: NAN, 100: NAN}, None, "全是 NaN"), ({}, None, "空字典"), ({50: INF, 100: 0.7}, 100, "含 inf"),
             ({200: 0.5, 100: 0.5, 300: 0.6}, 100, "并列时取步数最小的（与字典顺序无关）"), ({50: 1.0, 100: 0.4, 150: 0.9}, 100, "正常情形")]
    for d, want, desc in cases:
        r = mod.t01_select_best(d)
        check(f"{desc} → {want}", r == want, f"实际 {r!r}。先过滤掉不是有限数的（math.isfinite），再取最小；min(d, key=d.get) 遇到 NaN 会出错；并列取最小的步数")


@exercise(2, "is_best 标记")
def _():
    """检查第 2 题：is_best 标记，包含既有的边界和反向用例。"""
    cases = [([1.0, 0.9, 0.95, 0.9, 0.8], [1, 1, 0, 0, 1]), ([NAN, 1.0, 0.5], [0, 1, 1]), ([1.0, NAN, 0.9], [1, 0, 1]), ([], []), ([1.0, 1.0, 1.0], [1, 0, 0]), ([0.5, 0.6, 0.7], [1, 0, 0])]
    for losses, want in cases:
        r = mod.t02_is_best_flags(losses)
        check(f"{losses} → {want}", [int(x) for x in r] == want and len(r) == len(want),
              f"实际 {list(r)!r}。要“严格小于”之前所有有限的损失；与历史最小值相等不算；NaN 永远是 0（NaN < x 恒为假，但要小心第一项就是 NaN 的情形）")


@exercise(3, "早停")
def _():
    """检查第 3 题：早停，包含既有的边界和反向用例。"""
    cases = [(([1.0, 0.9, 0.95, 0.93, 0.92, 0.91], 3), 5), (([1.0, 0.9, 0.8, 0.7], 2), None), (([1.0, 1.0, 1.0], 2), 3), (([1.0, NAN, NAN], 2), 3), (([1.0, 0.9, 0.95], 1), 3),
             (([1.0, 0.95, 0.96, 0.9, 0.97, 0.98, 0.99], 2), 6)]
    for (v, p), want in cases:
        r = mod.t03_early_stop_step(v, p)
        check(f"val={v}, patience={p} → {want}", r == want, f"实际 {r!r}。刷新历史最小值就把“连续未改善次数”清零；序号从 1 开始数；NaN 算没改善")


@exercise(4, "更新次数与 epoch")
def _():
    """检查第 4 题：更新次数与 epoch，包含既有的边界和反向用例。"""
    cases = [((500, 256, 6758), (27, 500 * 256 / 6758)), ((100, 256, 100), (1, 256.0)), ((1000, 250, 1000), (4, 250.0)), ((10, 64, 640), (10, 1.0))]
    for (u, b, n), (want_u, want_e) in cases:
        r = mod.t04_epochs_covered(u, b, n)
        ok = isinstance(r, tuple) and len(r) == 2 and r[0] == want_u and isinstance(r[0], (int, np.integer)) and num_eq(r[1], want_e, 1e-9) and isinstance(r[1], (float, np.floating))
        check(f"updates={u}, batch={b}, n={n} → ({want_u}, {want_e:.4g})", ok, f"实际 {r!r}。每个 epoch 的更新次数要向上取整（math.ceil），不能用 //；epochs 是浮点数 updates×batch÷n")


@exercise(5, "吞吐")
def _():
    """检查第 5 题：吞吐，包含既有的边界和反向用例。"""
    r = mod.t05_throughput(500, 256, 2.35)
    ok_form = isinstance(r, dict) and set(r) >= {"sec_per_update", "samples_per_sec"}
    check("返回含 sec_per_update、samples_per_sec 的字典", ok_form, "return {'sec_per_update': ..., 'samples_per_sec': ...}")
    if not ok_form:
        return
    check("sec_per_update = 2.35 / 500 = 0.0047", num_eq(r["sec_per_update"], 0.0047, 1e-9) and isinstance(r["sec_per_update"], float), f"实际 {r['sec_per_update']!r}（别除反了：是 耗时 ÷ 更新次数）")
    check("samples_per_sec = 500×256/2.35 ≈ 54468.09", num_eq(r["samples_per_sec"], 500 * 256 / 2.35, 1e-6) and isinstance(r["samples_per_sec"], float), f"实际 {r['samples_per_sec']!r}（样本总数 = 更新次数 × batch，再 ÷ 耗时）")
    r2 = mod.t05_throughput(10, 8, 0.5)
    check("另一组：10 次、batch 8、0.5 秒 → 0.05 秒/次、160 样本/秒", num_eq(r2["sec_per_update"], 0.05) and num_eq(r2["samples_per_sec"], 160.0), f"实际 {r2!r}")


@exercise(6, "“永远预测训练均值”的参照损失")
def _():
    """检查第 6 题：“永远预测训练均值”的参照损失，包含既有的边界和反向用例。"""
    Y = np.zeros((4, 7))
    Y[:, :6] = 0.5
    Y[:, 6] = [1, 1, -1, 1]
    r1 = mod.t06_baseline_loss(Y, 0.2, 1.0)
    check("cont=0.25，grip=0.84，总损失 1.09", isinstance(r1, float) and num_eq(r1, 1.09, 1e-9), f"实际 {r1!r}。连续维预测 0：mean(Y[:, :6]**2)；夹爪预测 0.2：mean((Y[:, 6]-0.2)**2)")
    r2 = mod.t06_baseline_loss(Y, 0.2, 2.0)
    check("grip_weight=2 → 0.25 + 2×0.84 = 1.93", num_eq(r2, 1.93, 1e-9), f"实际 {r2!r}")
    leak = 0.25 + ((Y[:, 6] - Y[:, 6].mean()) ** 2).mean()
    check("夹爪预测用的是传入的“训练均值”，不是验证集自己的均值", not num_eq(r1, leak, 1e-6), f"实际 {r1!r}；如果等于 {leak:.4f}，说明你用了验证集的夹爪均值（偷看验证集）")
    check("夹爪不能混进连续项（只有第 7 维才用 grip_train_mean）", num_eq(mod.t06_baseline_loss(np.hstack([np.zeros((3, 6)), np.ones((3, 1))]), 1.0, 1.0), 0.0), "前 6 维是 0、夹爪恒为 1 且训练均值为 1 → 总损失 0")


@exercise(7, "相对基线降低了多少")
def _():
    """检查第 7 题：相对基线降低了多少，包含既有的边界和反向用例。"""
    for (m, b), want in (((0.8118, 2.0235), 1 - 0.8118 / 2.0235), ((3.0, 2.0), -0.5), ((2.0, 2.0), 0.0), ((0.5, 2.0), 0.75)):
        r = mod.t07_skill_score(m, b)
        check(f"model={m}, baseline={b} → {want:.4f}", isinstance(r, float) and num_eq(r, want, 1e-9), f"实际 {r!r}。公式 1 - model/baseline；别写成 baseline/model")


@exercise(8, "先到哪个上限")
def _():
    """检查第 8 题：先到哪个上限，包含既有的边界和反向用例。"""
    cases = [((10, 500, 500, 20), "max_updates"), ((1300, 100, 500, 20), "max_minutes"), ((100, 100, 500, 20), None), ((1200, 100, 500, 20), "max_minutes"),
             ((1199.9, 10, 500, 20), None), ((5000, 500, 500, 20), "max_updates"), ((60, 5, 500, 1), "max_minutes"), ((59, 5, 500, 1), None)]
    for (el, up, mu, mm), want in cases:
        r = mod.t08_stopped_by(el, up, mu, mm)
        check(f"elapsed={el}s, 已更新 {up}, 上限 {mu} 次/{mm} 分钟 → {want}", r == want, f"实际 {r!r}。时间上限的单位是分钟，elapsed 是秒，要 ×60；更新次数先判断")


# ---------------------------------------------------------------- T09 选择题
_KEYS = {"q1": "227effd0f0211c62", "q2": "61e5302385b2dd82", "q3": "14099ffd7333e442", "q4": "0eca085218afe99a",
         "q5": "e3c6d5ddd4459209", "q6": "621f4cab9e29d186", "q7": "8722338db4eb12ea", "q8": "85b91a1895880ced"}
_WHY = {
    "q1": ("用来挑选的数据就不再是无偏的评估数据；测试集要留到最后只做一次报告，不参与任何选择（包括选 best、调参、选特征）。", "想想：如果你用测试成绩挑了最好的那一步，再报告这个测试成绩，它还能代表真实水平吗？"),
    "q2": ("更多训练主要在降低训练损失（泛化差距在扩大），对没见过的 episode 帮助很小；这是如实记录的现象，不是 bug。", "两条曲线一条在降、一条不动，各自代表“见过的数据”和“没见过的数据”。"),
    "q3": ("差别（<0.012）在噪声范围内，应读作“第 300 步之后基本持平”；best 的选择有噪声，不能夸大成“450 步本质上最好”。", "验证集只有 14 个 episode，0.003 的差别算大吗？"),
    "q4": ("它给出“什么都没学”的水平，模型要和它比才知道学到了多少（2.02 → 0.81，降低约 60%）；单看 0.81 没有参照。", "一个数字没有参照，能说明好还是坏吗？"),
    "q5": ("验证损失只是离线的单步动作拟合；闭环里小误差会累积（分布偏移、复合误差），成功率没有测量。", "闭环评测里，策略自己做出的动作会改变下一帧看到的东西。"),
    "q6": ("训练耗时（只算训练步）才能得出秒/更新和吞吐；墙钟总耗时还包含读数据、评估、建模，用它算吞吐会低估。", "你想知道“训练一步要多久”，该把什么算进去？"),
    "q7": ("max_memory_allocated 是 PyTorch 分配器分配过的张量显存的峰值；不含 CUDA 上下文等，不等于 nvidia-smi 看到的占用。", "这个数是谁统计的？它统计得到 CUDA 上下文吗？"),
    "q8": ("保存最终状态，便于续训、与 best 对比；汇报以验证选出的 best 为准，last 不是“最优”。", "last 是“最后一步”，不是“最好一步”。"),
}


@exercise(9, "选择题：最容易判断错的地方（填 QUIZ_TRAINING）")
def _():
    """检查第 9 题：选择题：最容易判断错的地方（填 QUIZ_TRAINING），包含既有的边界和反向用例。"""
    quiz = mod.QUIZ_TRAINING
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
    print(f"\n== T{num:02d} {title}")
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
todo = [f"T{n:02d}" for n, s in status.items() if s == "todo"]
fail = [f"T{n:02d}" for n, s in status.items() if s == "fail"]
print(f"\n== 汇总：{n_pass}/{len(status)} 题通过" + (f"；未通过：{' '.join(fail)}" if fail else "") + (f"；尚未做：{' '.join(todo)}" if todo else ""))
raise SystemExit(0 if n_pass == len(status) else 1)
