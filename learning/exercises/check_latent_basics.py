"""检查 latent_basics.py 里的练习题，并告诉你没过的原因。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/exercises/check_latent_basics.py          # 检查全部
    bash scripts/run.sh python ~/Job/learning/exercises/check_latent_basics.py 3 5      # 只检查 L03、L05
    bash scripts/run.sh python ~/Job/learning/exercises/check_latent_basics.py --file 别的文件.py   # 检查别的文件（如参考答案）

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
ap.add_argument("numbers", nargs="*", type=int, help="只检查这些题号（如 3 5）；不写就检查全部")
ap.add_argument("--file", default=str(HERE / "latent_basics.py"), help="要检查的练习文件，默认是你的 latent_basics.py")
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


def ref_kl(q, p, eps=1e-8):
    """按离散概率分布计算参考 KL 散度，用于核对练习结果。"""
    q, p = np.asarray(q, float), np.asarray(p, float)
    return np.where(q > 0, q * (np.log(np.maximum(q, eps)) - np.log(np.maximum(p, eps))), 0.0).sum(axis=1)


def ref_lambda(r, v, gamma, lam):
    """从末尾向前计算参考的 λ 回报，核对终止和折扣处理。"""
    H = len(r)
    R = np.zeros(H)
    R[-1] = r[-1] + gamma * v[H]
    for t in range(H - 2, -1, -1):
        R[t] = r[t] + gamma * ((1 - lam) * v[t + 1] + lam * R[t + 1])
    return R


# ---------------------------------------------------------------- L01 - L05
@exercise(1, "重建均方误差")
def _():
    """检查第 1 题：重建均方误差，包含既有的边界和反向用例。"""
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    xh = np.array([[1.0, 1.0], [5.0, 4.0]])
    keep = (x.copy(), xh.copy())
    r = mod.l01_reconstruction_mse(x, xh)
    check("例子 → 1.25，返回 Python 浮点数", isinstance(r, float) and abs(r - 1.25) < 1e-12, f"实际 {r!r}。(0+1+4+0)/4：先平方再对所有元素取平均")
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(5, 3, 4, 4)), rng.normal(size=(5, 3, 4, 4))
    r2 = mod.l01_reconstruction_mse(a, b)
    check("图像形状 (5,3,4,4)：对所有元素取平均", abs(r2 - np.mean((a - b) ** 2)) < 1e-12, f"实际 {r2!r}；用 sum 的话数值会随图像大小变化，用绝对值的话不是平方误差")
    check("没有改动输入", np.array_equal(x, keep[0]) and np.array_equal(xh, keep[1]), "")
    check("完全一样 → 0", mod.l01_reconstruction_mse(a, a) == 0.0, "")


@exercise(2, "死维度占比（坍塌检查）")
def _():
    """检查第 2 题：死维度占比（坍塌检查），包含既有的边界和反向用例。"""
    rng = np.random.default_rng(1)
    n = 100
    X = np.stack([np.full(n, 0.1), np.zeros(n), rng.normal(size=n), 1e-3 * rng.normal(size=n)], axis=1)
    r = mod.l02_dead_dim_fraction(X, 1e-6)
    check("4 列里整列 0.1 和整列 0 是死维度，很小但真实的变化（标准差约 1e-3）不算 → 0.5", isinstance(r, float) and abs(r - 0.5) < 1e-12,
          f"实际 {r!r}。标准差沿样本方向（axis=0）算；整列 0.1 的标准差是 2.8e-17 而不是 0，用 `== 0` 会漏掉；要和 tol 比较")
    r2 = mod.l02_dead_dim_fraction(X, 1e-2)
    check("tol 放宽到 1e-2：三列都算死维度 → 0.75", abs(r2 - 0.75) < 1e-12, f"实际 {r2!r}")
    check("没有死维度 → 0.0", mod.l02_dead_dim_fraction(rng.normal(size=(50, 6)), 1e-6) == 0.0, "")
    Y = rng.normal(size=(30, 8))
    Y[:, :3] = 5.0
    check("30 个样本、8 维，其中 3 维是常数 → 0.375（形状 (n,d) 与 (d,n) 不能混）", abs(mod.l02_dead_dim_fraction(Y, 1e-6) - 3 / 8) < 1e-12, "是沿着样本方向求标准差，一共得到 d=8 个数")


@exercise(3, "类别分布的 KL 散度")
def _():
    """检查第 3 题：类别分布的 KL 散度，包含既有的边界和反向用例。"""
    q, p = np.array([[0.5, 0.5]]), np.array([[0.9, 0.1]])
    r = np.asarray(mod.l03_kl_categorical(q, p))
    want = 0.5 * np.log(0.5 / 0.9) + 0.5 * np.log(0.5 / 0.1)
    check("例子 → 0.5108，形状 (n,) = (1,)", r.shape == (1,) and abs(r[0] - want) < 1e-9, f"实际 {r!r}，应为 {want:.4f}")
    rev = np.asarray(mod.l03_kl_categorical(p, q))
    check("方向：KL(q‖p) 不等于 KL(p‖q)（交换后结果不同）", r.shape == (1,) and rev.shape == (1,) and abs(r[0] - rev[0]) > 0.05, f"{r!r} vs {rev!r}")
    same = np.asarray(mod.l03_kl_categorical(q, q))
    check("两个分布相同 → 0", same.shape == (1,) and abs(same[0]) < 1e-9, f"实际 {same!r}")
    z = np.asarray(mod.l03_kl_categorical(np.array([[1.0, 0.0]]), np.array([[0.5, 0.5]])))
    check("q 里有概率为 0 的类别 → 有限，等于 ln2（0·log0 算 0，不是 nan）", z.shape == (1,) and np.isfinite(z).all() and abs(z[0] - np.log(2)) < 1e-9, f"实际 {z!r}。用 np.where(q > 0, ..., 0.0) 屏蔽 q=0 的项")
    big = np.asarray(mod.l03_kl_categorical(np.array([[0.5, 0.5]]), np.array([[1.0, 0.0]])))
    check("p 里有概率为 0 而 q 不为 0 → 有限的大数（p 先裁到 eps），与参考一致", big.shape == (1,) and np.isfinite(big).all() and abs(big[0] - ref_kl(np.array([[0.5, 0.5]]), np.array([[1.0, 0.0]]))[0]) < 1e-6, f"实际 {big!r}")
    rng = np.random.default_rng(2)
    Q, P = rng.dirichlet(np.ones(4), size=6), rng.dirichlet(np.ones(4), size=6)
    got = np.asarray(mod.l03_kl_categorical(Q, P))
    check("6 行 × 4 类的随机分布：每行一个 KL，与参考一致", got.shape == (6,) and np.allclose(got, ref_kl(Q, P), atol=1e-9) and (got >= -1e-12).all(), f"实际形状 {got.shape}；沿类别方向（axis=1）求和，不是 mean")


@exercise(4, "在模型里想象一条轨迹")
def _():
    """检查第 4 题：在模型里想象一条轨迹，包含既有的边界和反向用例。"""
    calls = {"dyn": 0, "pol": 0}

    def dynamics(s, a):
        """用确定的简单状态转移检查想象轨迹的展开。"""
        calls["dyn"] += 1
        return s + a

    def policy(s):
        """按检查状态返回固定动作，用于核对想象循环的数据传递。"""
        calls["pol"] += 1
        return -0.5 * s

    s0 = np.array([1.0, 2.0])
    keep = s0.copy()
    out = mod.l04_imagine_rollout(dynamics, policy, s0, 3)
    ok_form = isinstance(out, tuple) and len(out) == 2
    check("返回 (states, actions)", ok_form, "return np.array(states), np.array(actions)")
    if not ok_form:
        return
    S, A = np.asarray(out[0]), np.asarray(out[1])
    want_S = np.array([s0 * (0.5 ** t) for t in range(4)])
    want_A = np.array([-0.5 * want_S[t] for t in range(3)])
    check("states 形状 (4, 2)，第 0 行是 s0", S.shape == (4, 2) and np.allclose(S[0], s0), f"实际 {S.shape}；states 要包含起点 s0，所以是 horizon+1 行")
    check("states 依次是 s0、0.5·s0、0.25·s0、0.125·s0（策略看的是想象出来的当前状态）", S.shape == (4, 2) and np.allclose(S, want_S),
          f"实际 {np.round(S, 4).tolist()}。如果你每一步都用 policy(s0)，状态会走歪；应该用上一步想象出的状态")
    check("actions 形状 (3, 2)，每个动作 = -0.5 × 当时的想象状态", A.shape == (3, 2) and np.allclose(A, want_A), f"实际 {np.round(A, 4).tolist()}")
    check("dynamics 和 policy 各被调用 3 次（horizon 次）", calls == {"dyn": 3, "pol": 3}, f"实际 {calls}")
    check("没有改动 s0", np.array_equal(s0, keep), "先复制 s0，不要对它做原地运算")


@exercise(5, "λ-回报")
def _():
    """检查第 5 题：λ-回报，包含既有的边界和反向用例。"""
    r, v = np.array([1.0, 2.0, 3.0]), np.array([0.5, 1.0, 1.5, 2.0])
    got = np.asarray(mod.l05_lambda_returns(r, v, 0.9, 0.8))
    want = ref_lambda(r, v, 0.9, 0.8)
    check("例子：R=[5.30272, 5.726, 4.8]", got.shape == (3,) and np.allclose(got, want, atol=1e-9) and np.allclose(want, [5.30272, 5.726, 4.8]),
          f"实际 {np.round(got, 5).tolist()}。倒着算：R[H-1]=r+γ·v_H，R[t]=r_t+γ((1-λ)v_{{t+1}}+λR_{{t+1}})")
    g0 = np.asarray(mod.l05_lambda_returns(r, v, 0.9, 0.0))
    check("λ=0：R[t] = r_t + γ·v_{t+1}（一步自举）", g0.shape == (3,) and np.allclose(g0, r + 0.9 * v[1:]), f"实际 {np.round(g0, 5).tolist()}")
    g1 = np.asarray(mod.l05_lambda_returns(r, v, 0.9, 1.0))
    mc = np.array([1 + 0.9 * 2 + 0.81 * 3 + 0.729 * 2.0, 2 + 0.9 * 3 + 0.81 * 2.0, 3 + 0.9 * 2.0])
    check("λ=1：整条轨迹的折扣奖励 + 末端 γ^(H-t)·v_H（末端要自举，不能当作 0）", g1.shape == (3,) and np.allclose(g1, mc), f"实际 {np.round(g1, 5).tolist()}，应为 {np.round(mc, 5).tolist()}")
    g_one = np.asarray(mod.l05_lambda_returns(np.array([1.0]), np.array([0.5, 2.0]), 0.9, 0.7))
    check("只有一步（H=1）：R[0] = 1 + 0.9·2.0 = 2.8", g_one.shape == (1,) and abs(g_one[0] - 2.8) < 1e-12, f"实际 {g_one!r}")
    rng = np.random.default_rng(3)
    r2, v2 = rng.normal(size=8), rng.normal(size=9)
    g2 = np.asarray(mod.l05_lambda_returns(r2, v2, 0.97, 0.95))
    check("随机的 H=8 轨迹也与参考一致", g2.shape == (8,) and np.allclose(g2, ref_lambda(r2, v2, 0.97, 0.95), atol=1e-9), "")
    g3 = np.asarray(mod.l05_lambda_returns(r2, v2, 1.0, 0.5))
    check("γ=1 也对", np.allclose(g3, ref_lambda(r2, v2, 1.0, 0.5), atol=1e-9), "")


# ---------------------------------------------------------------- L06 选择题
_KEYS = {"q1": "96e2e2c94d02b534", "q2": "d14b6ae0cbc51f4b", "q3": "2501e2fe43d858f1", "q4": "69a9828043db3a17", "q5": "fbb43cbbf51767ad",
         "q6": "70425e0bfb4a573a", "q7": "8722338db4eb12ea", "q8": "89443923f22dc808", "q9": "b25dce13077091b1", "q10": "c72adbd855b96e33",
         "q11": "42310be80adadfed", "q12": "cefdb9e50f77bd0f", "q13": "1f4d997a7129bb42", "q14": "e05fd84dbf715643",
         "q15": "61ae5818c0388b12", "q16": "5ed42e68e28f04f3", "q17": "9ecd003f45913758", "q18": "a5a52305f5e7114e"}
_WHY = {
    "q1": ("解码器提供训练信号（要求能从隐状态还原观测）并用于可视化；一般的实现里挑动作时不需要它（一般性说法）。", "想想：把观测变成隐状态的是哪一个部件？解码器的方向是什么？"),
    "q2": ("没有约束时，编码器可以输出常数，什么信息也没保留，这叫表征坍塌；重建等目标就是为了防它。", "最“省力”的输出是什么？"),
    "q3": ("完整的隐状态是 (h, z)：确定性的循环记忆加随机隐变量；编码器的输出只是其中的输入之一。", "只有一张图的特征，能看出机械臂的运动方向吗？"),
    "q4": ("想象时没有真实观测，所以 z 只能来自先验（靠循环记忆预测）；后验要看着观测才能得到。", "想象的时候，手里有没有真实的观测？"),
    "q5": ("路线图现在是：策略出候选，WM 对每个候选预测未来，评分头排序并选择；策略并不直接吃 WM 的预测。", "回想研究页的流程图：预测交给了谁？"),
    "q6": ("前者 WM 是训练时的模拟器，使用时策略只看当前隐状态、不跑 WM；后者使用时也要运行 WM，预测是策略输入的一部分。", "想想：部署的时候，还需不需要 WM 在线运行？"),
    "q7": ("model exploitation：策略会钻 WM 预测错误的空子，想象里回报很高、真实里很差；所以必须用真实闭环评测。", "WM 总会有不准的地方——优化它的人会怎么利用这些地方？"),
    "q8": ("想象训练需要奖励／成败信号，尤其是失败样本；示教全是成功的，奖励头学不出“失败长什么样”。", "示教里有图像、状态、动作，唯独缺了什么？"),
    "q9": ("WM 在特征空间里预测，用预测误差、动作消融和评分头来评价；代价是看不到预测出的图像。", "WM 预测的是图像，还是特征？评价它一定要看图像吗？"),
    "q10": ("KL 让先验（不看观测的预测）逼近后验（看着观测的结果）；这样想象时只用先验也靠谱。", "想象的时候只能用先验——所以先验得先“学得像”后验。"),
    "q11": ("前瞻是世界模型对未来的预测：使用时拿不到真实的未来，只能拿到预测；训练数据里的真实未来只能用来训练 WM 或做诊断。", "使用的时候，你手里有没有真实的未来观测？"),
    "q12": ("真实未来（或用真实动作生成的预测）里含有动作的信息，动作预测器会学成逆动力学：损失（包括前瞻同样构造的验证损失）都很低，使用时只有 WM 的预测，效果大打折扣；前瞻在训练和使用时要来源一致、且不含真实动作。", "如果知道“现在”和“下一刻”，反推中间做了什么动作，难吗？"),
    "q13": ("预测未来要先有动作，动作又依赖未来，是循环依赖；绕开的办法：无动作 WM 预测前瞻、用策略的草稿动作迭代一遍、一体模型。", "先有鸡还是先有蛋？"),
    "q14": ("方式 2 可以只用示教通过模仿训练，不需要奖励；方式 3 需要奖励或成败信号（以及失败样本）。", "哪一种的训练信号是“回报”？"),
    "q15": ("泄漏是输入里带着部署时拿不到的答案：留出的验证集（只要前瞻同样泄漏地构造）成绩也会虚高，部署时才暴露；它不是过拟合（我们实测：用真实动作生成的前瞻在留出验证集上好 20%，部署时持平）。", "如果验证集的输入也带着答案，验证成绩会差吗？"),
    "q16": ("按部署方式评估、打乱对照、逐个审计输入来源、看真实未来的上限是否好得不真实——只看训练或普通验证损失抓不住泄漏。", "想想：什么办法能让评估时的输入和部署时一样？"),
    "q17": ("诚实前瞻是当前输入的函数，没有带来新信息；WM 要带来额外的数据、先验或表征约束才可能有增益（我们的线性 WM 实测没有增益，这条解释是推断）。", "把同样的输入再做一次变换，信息会变多吗？"),
    "q18": ("两种设计都有人用，没找到隔离这一因素的对照研究；先冻结 WM 再训练动作预测器稳定、便于定位问题，是稳妥的起点；联合或停止梯度能让表征适应动作目标。", "文献是不是一边倒？"),
}


@exercise(6, "选择题：最容易判断错的地方（填 QUIZ_LATENT）")
def _():
    """检查第 6 题：选择题：最容易判断错的地方（填 QUIZ_LATENT），包含既有的边界和反向用例。"""
    quiz = mod.QUIZ_LATENT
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
    print(f"\n== L{num:02d} {title}")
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
todo = [f"L{n:02d}" for n, s in status.items() if s == "todo"]
fail = [f"L{n:02d}" for n, s in status.items() if s == "fail"]
print(f"\n== 汇总：{n_pass}/{len(status)} 题通过" + (f"；未通过：{' '.join(fail)}" if fail else "") + (f"；尚未做：{' '.join(todo)}" if todo else ""))
raise SystemExit(0 if n_pass == len(status) else 1)
