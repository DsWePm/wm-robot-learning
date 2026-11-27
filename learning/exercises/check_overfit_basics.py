"""检查 overfit_basics.py 里的练习题，并告诉你没过的原因。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/exercises/check_overfit_basics.py          # 检查全部
    bash scripts/run.sh python ~/Job/learning/exercises/check_overfit_basics.py 3 6      # 只检查 O03、O06
    bash scripts/run.sh python ~/Job/learning/exercises/check_overfit_basics.py --file 别的文件.py   # 检查别的文件（如参考答案）

还没做的题显示"尚未做"，不影响其他题。被检查的题全部通过，退出码为 0。
测试数据都是专门挑的：每题有一两个"容易写错的情形"，过了说明你避开了那些坑。
"""
import argparse
import hashlib
import importlib.util
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("numbers", nargs="*", type=int, help="只检查这些题号（如 3 6）；不写就检查全部")
ap.add_argument("--file", default=str(HERE / "overfit_basics.py"), help="要检查的练习文件，默认是你的 overfit_basics.py")
args = ap.parse_args()
FILE = str(Path(args.file).expanduser().resolve())
spec = importlib.util.spec_from_file_location("exercise_module", FILE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
torch.set_num_threads(1)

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


# ---------------------------------------------------------------- O01 - O08
@exercise(1, "第几步降到初始的 frac 倍以下")
def _():
    """检查第 1 题：第几步降到初始的 frac 倍以下，包含既有的边界和反向用例。"""
    cases = [(([2.0, 1.5, 0.9, 0.4], 0.5), 3), (([2.0, 1.5, 0.9, 0.4], 0.1), None), (([1.0, 1.0, 0.5, 0.4], 0.5), 4), (([1.0], 0.5), None),
             ((np.array([4.0, 3.0, 0.3]), 0.1), 3), (([2.0, 0.1, 0.05], 0.01), None)]
    for (losses, frac), want in cases:
        r = mod.o01_first_step_below(losses, frac)
        check(f"losses={np.round(np.asarray(losses, dtype=float), 2).tolist()}, frac={frac} → {want}", r == want and (r is None or isinstance(r, (int, np.integer))),
              f"实际 {r!r}。要“严格小于”（等于阈值不算）；步数从 1 开始数；一直没满足返回 None")


@exercise(2, "损失曲线是否正常")
def _():
    """检查第 2 题：损失曲线是否正常，包含既有的边界和反向用例。"""
    cases = [([2.0, 1.0, 0.05], True, "正常下降"), ([2.0, float("nan"), 0.05], False, "中间有 NaN，之后又“恢复”了"), ([2.0, 1.5, 1.2], False, "没降够（只降到 60%）"),
             ([2.0, 1.0, float("nan")], False, "最后一个是 NaN"), ([2.0, float("inf"), 0.01], False, "中间有 inf"), ([2.0, 0.0999, 0.0999], True, "降到 5% 以下"),
             ([2.0, 0.1, 0.1], False, "恰好 5%（要严格小于）")]
    for losses, want, desc in cases:
        r = mod.o02_loss_curve_ok(losses)
        check(f"{desc} → {want}", is_bool(r) and bool(r) == want, f"实际 {r!r}。必须先检查整条曲线都是有限数（只比较首尾会漏掉中间的 NaN），再要求最后 < 5% × 第一个")
    check("也接受 numpy 数组输入", bool(mod.o02_loss_curve_ok(np.array([2.0, 1.0, 0.05]))) is True, "")


@exercise(3, "夹爪的符号准确率")
def _():
    """检查第 3 题：夹爪的符号准确率，包含既有的边界和反向用例。"""
    cases = [(([0.9, -0.3, 0.0, 0.2], [1, -1, 1, -1]), 0.5), (([0.97, -1.02, 0.98], [1, -1, 1]), 1.0), (([-0.5, 0.5], [1, -1]), 0.0), (([1.0, -1.0], [1, -1]), 1.0)]
    for (p, t), want in cases:
        r = mod.o03_sign_accuracy(np.array(p), np.array(t, dtype=float))
        check(f"pred={p}, true={t} → {want}", isinstance(r, float) and abs(r - want) < 1e-9,
              f"实际 {r!r}。比较的是符号 np.sign(pred) == true，不是 pred == true（连续预测几乎不会逐位等于 ±1）；预测恰为 0 时算错；返回 Python 浮点数")


@exercise(4, "裁剪报告")
def _():
    """检查第 4 题：裁剪报告，包含既有的边界和反向用例。"""
    pr = np.array([[1.04, 0.2], [0.5, -0.3], [-1.2, 0.9]])
    r = mod.o04_clip_report(pr, -1.0, 1.0)
    ok_form = isinstance(r, dict) and set(r) >= {"frac_outside", "max_change"}
    check("返回含 frac_outside、max_change 的字典", ok_form, "return {'frac_outside': ..., 'max_change': ...}")
    if not ok_form:
        return
    fo, mc = np.asarray(r["frac_outside"]), np.asarray(r["max_change"])
    check("形状 (D,) = (2,)", fo.shape == (2,) and mc.shape == (2,), f"实际 {fo.shape} 和 {mc.shape}；沿着样本（axis=0）取平均／取最大")
    check("frac_outside = [2/3, 0]（上下界都要查）", fo.shape == (2,) and np.allclose(fo, [2 / 3, 0.0]), f"实际 {fo.tolist()}")
    check("max_change = [0.2, 0]", mc.shape == (2,) and np.allclose(mc, [0.2, 0.0], atol=1e-9), f"实际 {mc.tolist()}")
    lower = np.asarray(mod.o04_clip_report(np.array([[-1.5], [0.0], [0.0]]), -1.0, 1.0)["frac_outside"])
    check("只有下界被突破时也能发现（-1.5 低于 -1）", lower.shape == (1,) and abs(lower[0] - 1 / 3) < 1e-9, f"实际 {lower.tolist()}；别只检查 > hi")
    edge = np.asarray(mod.o04_clip_report(np.array([[1.0], [-1.0]]), -1.0, 1.0)["frac_outside"])
    check("恰好等于边界不算超出", edge.shape == (1,) and edge[0] == 0.0, f"实际 {edge.tolist()}")


@exercise(5, "误差除以真实标准差")
def _():
    """检查第 5 题：误差除以真实标准差，包含既有的边界和反向用例。"""
    rng = np.random.default_rng(0)
    true = rng.normal(size=(50, 3)) * np.array([0.4, 0.04, 1.0])
    pred = 0.5 * true + 0.01 * rng.normal(size=(50, 3))                     # 预测整体偏小：除以 pred 的标准差会得到不同的数
    got = np.asarray(mod.o05_mae_over_std(pred, true))
    want = np.abs(pred - true).mean(0) / true.std(0)
    check("形状 (3,)", got.shape == (3,), f"实际 {got.shape}")
    check("= 平均绝对误差 ÷ 真实动作的标准差", got.shape == (3,) and np.allclose(got, want, atol=1e-9),
          f"实际 {np.round(got, 4).tolist()}，应为 {np.round(want, 4).tolist()}。除数是 true.std(axis=0)，不是 pred 的；误差用绝对值、沿 axis=0 取平均")


@exercise(6, "标签错位一帧（对照实验）")
def _():
    """检查第 6 题：标签错位一帧（对照实验），包含既有的边界和反向用例。"""
    Y = np.array([[0.0], [1.0], [2.0], [10.0], [11.0]])
    ep = np.array([0, 0, 0, 1, 1])
    keepY = Y.copy()
    got = np.asarray(mod.o06_shift_labels(Y, ep))
    check("例子：[[0],[1],[2],[10],[11]] → [[1],[2],[2],[11],[11]]", got.shape == (5, 1) and np.allclose(got, [[1], [2], [2], [11], [11]]),
          f"实际 {got.flatten().tolist()}。第 3 个（episode 0 的最后一行）不能拿到 10（那是 episode 1 的第一行的标签），要保持自己的 2")
    Y2 = np.array([[0.0], [1.0], [10.0], [11.0], [12.0]])
    got2 = np.asarray(mod.o06_shift_labels(Y2, np.array([0, 0, 1, 1, 1])))
    check("另一个例子：[[0],[1],[10],[11],[12]]，episode=[0,0,1,1,1] → [[1],[1],[11],[12],[12]]", got2.shape == (5, 1) and np.allclose(got2, [[1], [1], [11], [12], [12]]), f"实际 {got2.flatten().tolist()}")
    check("没有改动输入", np.array_equal(Y, keepY), "先 Y.copy()")
    Y3 = np.arange(14, dtype=float).reshape(7, 2)
    g3 = np.asarray(mod.o06_shift_labels(Y3, np.array([0, 0, 0, 1, 1, 2, 2])))
    ok3 = g3.shape == (7, 2) and np.allclose(g3[0], Y3[1]) and np.allclose(g3[2], Y3[2]) and np.allclose(g3[4], Y3[4]) and np.allclose(g3[5], Y3[6])
    check("多个 episode、多维标签也对（每个 episode 的最后一行不变）", ok3, "")


@exercise(7, "挑出选定 episode 的行，保持原始顺序")
def _():
    """检查第 7 题：挑出选定 episode 的行，保持原始顺序，包含既有的边界和反向用例。"""
    ep = np.array([3, 1, 3, 2, 1])
    r = np.asarray(mod.o07_select_rows(ep, [1, 3]))
    check("例子：episode=[3,1,3,2,1]，chosen=[1,3] → [0,1,2,4]", r.tolist() == [0, 1, 2, 4], f"实际 {r.tolist()}。保持原来的行顺序，不要按 chosen 的顺序重排")
    check("chosen 顺序颠倒（[3,1]）结果相同", np.asarray(mod.o07_select_rows(ep, [3, 1])).tolist() == [0, 1, 2, 4], "")
    check("返回整数数组（能当下标用）", np.issubdtype(r.dtype, np.integer), f"实际 dtype {r.dtype}")
    check("chosen 里没有出现过的 episode → 空数组", len(np.asarray(mod.o07_select_rows(ep, [9]))) == 0, "")
    check("连续排列的 episode 也对", np.asarray(mod.o07_select_rows(np.array([1273, 1273, 1274, 1283, 1283]), [1273, 1283])).tolist() == [0, 1, 3, 4], "")


@exercise(8, "能不能把一个小 batch 背下来")
def _():
    """检查第 8 题：能不能把一个小 batch 背下来，包含既有的边界和反向用例。"""
    torch.manual_seed(5)
    X = torch.randn(20, 4)
    Y = torch.tanh(X @ torch.randn(4, 2))
    Xk, Yk = X.clone(), Y.clone()
    make = lambda: nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 2))

    def ref(make_model, X, Y, steps, lr, seed):
        """计算当前过拟合检查所需的独立参考结果。"""
        torch.manual_seed(seed)
        m = make_model()
        o = torch.optim.Adam(m.parameters(), lr)
        losses = []
        for _ in range(steps):
            l = F.mse_loss(m(X), Y)
            losses.append(float(l.detach()))
            o.zero_grad(set_to_none=True)
            l.backward()
            o.step()
        return losses[0], losses[-1]

    got = mod.o08_can_overfit(make, X, Y, 300, 1e-2, 0)
    ok_form = isinstance(got, tuple) and len(got) == 2 and all(isinstance(v, float) for v in got)
    check("返回 (first_loss, last_loss) 两个 Python 浮点数", ok_form, "return float(first), float(last)")
    if not ok_form:
        return
    want = ref(make, X, Y, 300, 1e-2, 0)
    check("first_loss 是第 1 次更新“之前”的损失", abs(got[0] - want[0]) < 1e-6, f"实际 {got[0]:.6f}，应为 {want[0]:.6f}。先算损失并记录，再 backward 和 step；记录的不能是更新之后的")
    check("last_loss 是最后一次更新“之前”的损失，与参考逐位一致", abs(got[1] - want[1]) < 1e-6, f"实际 {got[1]:.6f}，应为 {want[1]:.6f}。常见原因：忘了 zero_grad、先设种子再建模型这一步没做、每步换了 batch")
    check("容量够的网络能把 20 个样本背下来（最后 < 初始的 10%）", got[1] < 0.1 * got[0], f"{got[0]:.4f} → {got[1]:.4f}")
    lin = lambda: nn.Linear(4, 2)
    Yr = torch.randn(20, 2)
    g2 = mod.o08_can_overfit(lin, X, Yr, 300, 1e-2, 0)
    check("容量不够的线性模型拟合不了随机标签（最后仍 > 初始的 30%）——降不下去也是有用的信息", g2[1] > 0.3 * g2[0], f"{g2[0]:.4f} → {g2[1]:.4f}")
    check("同一个 seed 结果相同；换 seed 初始损失不同", mod.o08_can_overfit(make, X, Y, 50, 1e-2, 3) == mod.o08_can_overfit(make, X, Y, 50, 1e-2, 3) and mod.o08_can_overfit(make, X, Y, 50, 1e-2, 3)[0] != mod.o08_can_overfit(make, X, Y, 50, 1e-2, 4)[0],
          "torch.manual_seed(seed) 要在 make_model() 之前")
    check("没有改动 X、Y", torch.equal(X, Xk) and torch.equal(Y, Yk), "")


# ---------------------------------------------------------------- O09 选择题
_KEYS = {"q1": "96e2e2c94d02b534", "q2": "d14b6ae0cbc51f4b", "q3": "2501e2fe43d858f1", "q4": "69a9828043db3a17",
         "q5": "fbb43cbbf51767ad", "q6": "ac78c6455837b3b0", "q7": "242d38a9a6e8adda", "q8": "85b91a1895880ced"}
_WHY = {
    "q1": ("过拟合测试是便宜的健全性检查：正确的流程应能把极小的数据拟合得很好；降不下去就先查数据、标签、梯度、学习率。", "想想：如果连 2 条数据都学不会，正式训练还有意义吗？"),
    "q2": ("损失降到 0.0031 只说明流程通（接口、梯度、优化器没有明显堵塞）；它背下了这几条数据，没有泛化证据，也没有任何闭环成功率。", "它见过的数据只有 220 帧，这些帧被拿来训练，也被拿来计算这个损失。"),
    "q3": ("示教动作很平滑，错位一帧的标签几乎一样好拟合（实测错位后同样降到 0.0036）；所以标签对不对要靠独立的对齐核对，过拟合测试抓不到。", "想想：相邻两帧的动作差别大吗？标签换成相邻一帧的，还能拟合吗？"),
    "q4": ("20 万参数对 220 个样本，容量足够把随机标签也“背”下来（实测 2.13 → 0.065，比正确标签慢约 20 倍）；所以“能过拟合”不证明标签有意义。", "参数个数和样本个数，哪个多得多？"),
    "q5": ("先查喂进去的东西：标签和输入对不对、梯度是不是 None 或全 0、学习率合不合理、有没有 zero_grad／step；这是路线图写明的排查顺序。", "损失不动，最先怀疑的应该是“学习信号有没有传到参数”。"),
    "q6": ("去掉所有随机因素：CPU、整批一个 batch、固定顺序、无增广，结果可复现，出问题时容易定位原因。", "过拟合测试的目的是排查 bug，还是追求更好的泛化？"),
    "q7": ("如实写：没有训练到收敛，停在路线图规定的 200 步上限；结论只是“流程通”，不依赖是否收敛。不要夸大，也不要偷偷多训。", "报告的原则是什么？数字对应的是真实发生的事吗？"),
    "q8": ("这项检查只证明标准化与还原的参数互逆；抓不到标签错位，也抓不到统计量来源错误，它们要用别的检查（手算对齐、与 train_stats.json 对照）。", "这项检查里用到了标签和观测的对应关系吗？用到了统计量的来源吗？"),
}


@exercise(9, "选择题：最容易判断错的地方（填 QUIZ_OVERFIT）")
def _():
    """检查第 9 题：选择题：最容易判断错的地方（填 QUIZ_OVERFIT），包含既有的边界和反向用例。"""
    quiz = mod.QUIZ_OVERFIT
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
    print(f"\n== O{num:02d} {title}")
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
todo = [f"O{n:02d}" for n, s in status.items() if s == "todo"]
fail = [f"O{n:02d}" for n, s in status.items() if s == "fail"]
print(f"\n== 汇总：{n_pass}/{len(status)} 题通过" + (f"；未通过：{' '.join(fail)}" if fail else "") + (f"；尚未做：{' '.join(todo)}" if todo else ""))
raise SystemExit(0 if n_pass == len(status) else 1)
