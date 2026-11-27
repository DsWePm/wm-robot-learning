"""检查 baselines_basics.py 里的练习题，并告诉你没过的原因。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/exercises/check_baselines_basics.py          # 检查全部
    bash scripts/run.sh python ~/Job/learning/exercises/check_baselines_basics.py 2 9      # 只检查 B02、B09
    bash scripts/run.sh python ~/Job/learning/exercises/check_baselines_basics.py --file 别的文件.py   # 检查别的文件（如参考答案）

还没做的题显示"尚未做"，不影响其他题。被检查的题全部通过，退出码为 0。
这里的测试数据都是专门挑的：每一题都有一两个"容易写错的情形"，过了说明你避开了那些坑。
"""
import argparse
import hashlib
import importlib.util
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("numbers", nargs="*", type=int, help="只检查这些题号（如 2 9）；不写就检查全部")
ap.add_argument("--file", default=str(HERE / "baselines_basics.py"), help="要检查的练习文件，默认是你的 baselines_basics.py")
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


# ---------------------------------------------------------------- 参考实现（只在检查器内部用，与参考答案文件互相独立）
def ref_ridge(X, Y, lam):
    """用不惩罚截距的岭回归计算检查器参考解。"""
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - xm, Y - ym
    aug_X = np.vstack([Xc, np.sqrt(lam) * np.eye(X.shape[1])])                 # 岭回归 = 在数据下面叠上 √λ·I 行再做最小二乘
    aug_Y = np.vstack([Yc, np.zeros((X.shape[1], Y.shape[1]))])
    return {"W": np.linalg.lstsq(aug_X, aug_Y, rcond=None)[0], "xm": xm, "ym": ym}


def ref_predict(m, X):
    """把参考线性系数应用到带截距的输入矩阵。"""
    return (X - m["xm"]) @ m["W"] + m["ym"]


def ref_pipeline(cur_tr, a_tr, nxt_tr, cur_va, a_va, nxt_va, lam, eps=1e-6):
    """按训练分区标准化、拟合并预测，作为完整练习流程的参考。"""
    sc = lambda tr, va: ((tr - tr.mean(0)) / (tr.std(0) + eps), (va - tr.mean(0)) / (tr.std(0) + eps))
    (c_tr, c_va), (a_tr_s, a_va_s) = sc(cur_tr, cur_va), sc(a_tr, a_va)
    X_tr, X_va = np.hstack([c_tr, a_tr_s]), np.hstack([c_va, a_va_s])
    d = nxt_tr - cur_tr
    dm, ds = d.mean(0), d.std(0)
    m = ref_ridge(X_tr, (d - dm) / (ds + eps), lam)
    nxt_hat = cur_va + ref_predict(m, X_va) * (ds + eps) + dm
    sigma = cur_tr.std(0) + eps
    e_copy = (((cur_va - nxt_va) / sigma) ** 2).mean(0)
    e_ridge = (((nxt_hat - nxt_va) / sigma) ** 2).mean(0)
    return float(e_copy.mean()), float(e_ridge.mean())


def isint_array(a):
    """检查返回数组是否使用整数数据类型。"""
    return isinstance(a, np.ndarray) and np.issubdtype(a.dtype, np.integer)


# ---------------------------------------------------------------- A. 数据：转移、标准化、分组
@exercise(1, "单步转移的行号，不跨 episode")
def _():
    """检查第 1 题：单步转移的行号，不跨 episode，包含既有的边界和反向用例。"""
    cases = [([3, 2], [0, 1, 3]), ([1, 4, 1, 2], [1, 2, 3, 6]), ([5], [0, 1, 2, 3]), ([1], []), ([], []), ([2, 2, 2], [0, 2, 4])]
    for lengths, want in cases:
        got = mod.b01_transition_rows(lengths)
        got_l = np.asarray(got).tolist()
        check(f"lengths={lengths} → {want}", got_l == want,
              f"实际 {got_l}。常见错误：把每个 episode 的最后一行也算进去了（它的下一行属于别的 episode）；或者起始行号算错（应是前面所有长度之和）")
    got = mod.b01_transition_rows([4, 3, 6])
    check("返回整数数组（能当下标用）", isint_array(got), f"实际类型 {type(got).__name__}；用 np.arange 拼出来的就是整数，.astype(int) 也行")
    check("个数 = Σ(长度-1)", len(got) == 3 + 2 + 5, f"实际 {len(got)} 个")


@exercise(2, "只用训练集的统计量做标准化")
def _():
    """检查第 2 题：只用训练集的统计量做标准化，包含既有的边界和反向用例。"""
    rng = np.random.default_rng(0)
    train = np.hstack([rng.normal(5, 2, (500, 3)), np.full((500, 1), 7.0)])          # 最后一列是常数（标准差为 0）
    other = np.hstack([rng.normal(50, 10, (200, 3)), np.full((200, 1), 7.0)])
    keep_t, keep_o = train.copy(), other.copy()
    a, b = mod.b02_standardize_with_train(train, other)
    check("形状不变", a.shape == train.shape and b.shape == other.shape, f"实际 {a.shape} 和 {b.shape}")
    check("训练集标准化后：各列均值≈0、标准差≈1", np.allclose(a[:, :3].mean(0), 0, atol=1e-6) and np.allclose(a[:, :3].std(0), 1, atol=1e-4), "(x - 训练均值) / (训练标准差 + eps)")
    ref_b = (other - train.mean(0)) / (train.std(0) + 1e-6)
    check("另一份数据用的是训练集的均值和标准差", np.allclose(b, ref_b, atol=1e-9),
          "如果 other 标准化后的均值≈0，说明你用了 other 自己的统计量——这就是数据泄漏的一种。mean/std 只从 train 算，然后套到 other 上")
    check("常数列：加了 eps，结果有限（不是 nan/inf）", np.isfinite(a).all() and np.isfinite(b).all(), "分母要写成 std + eps，整列常数时 std=0")
    check("没有改动输入数组", np.array_equal(train, keep_t) and np.array_equal(other, keep_o), "不要用 train -= ... 这类原地操作")


@exercise(3, "标准化的逆运算（别漏 eps）")
def _():
    """检查第 3 题：标准化的逆运算（别漏 eps），包含既有的边界和反向用例。"""
    rng = np.random.default_rng(1)
    x = rng.normal(0, [1e-3, 1.0, 100.0], (60, 3)) + np.array([3.0, -2.0, 1000.0])    # 第一列标准差很小，漏掉 eps 会被放大成可见的误差
    mean, std = x.mean(0), x.std(0)
    y = (x - mean) / (std + 1e-6)
    got = mod.b03_unstandardize(y, mean, std)
    err = np.abs(got - x) / (1 + np.abs(x))
    check("还原后与原数据相同（相对误差 < 1e-10）", err.max() < 1e-10,
          f"最大相对误差 {err.max():.2e}。标准化是 (x-mean)/(std+eps)，逆运算是 y*(std+eps)+mean；漏掉 eps 时，std 小的那一列会差 1e-6 量级")


@exercise(4, "按 episode 分组的 K 折")
def _():
    """检查第 4 题：按 episode 分组的 K 折，包含既有的边界和反向用例。"""
    rng = np.random.default_rng(2)
    lens = rng.integers(5, 30, 23)
    ep = rng.permutation(np.repeat(np.arange(1272, 1272 + 23), lens))                  # 编号不从 0 开始，行顺序也是乱的
    fold = np.asarray(mod.b04_group_folds(ep, 5, 7))
    check("返回长度 n 的整数数组", fold.shape == ep.shape and isint_array(fold), f"实际形状 {fold.shape}")
    same = all(len(set(fold[ep == e].tolist())) == 1 for e in np.unique(ep))
    check("同一个 episode 的所有行在同一折里", same, "不能给每一行单独随机分折。先对 episode 编号分折，再映射回每一行")
    per_fold = [len(set(ep[fold == f].tolist())) for f in range(5)]
    check("5 折都被用到，各折的 episode 个数相差不超过 1", sorted(set(fold.tolist())) == [0, 1, 2, 3, 4] and max(per_fold) - min(per_fold) <= 1,
          f"各折的 episode 个数 {per_fold}；第 i 个 episode 分到第 i % k 折可以做到均衡")
    check("同一个 seed 结果相同", np.array_equal(fold, np.asarray(mod.b04_group_folds(ep, 5, 7))), "用 np.random.default_rng(seed) 打乱，别用全局随机数")
    variants = {tuple(np.asarray(mod.b04_group_folds(ep, 5, s)).tolist()) for s in range(8)}
    check("换 seed 会得到不同的分法（说明真的打乱了）", len(variants) >= 2, "先 rng.shuffle(ids) 再分配；否则按编号顺序分，结果永远一样")


# ---------------------------------------------------------------- B. 预测目标与评估口径
@exercise(5, "变化量目标")
def _():
    """检查第 5 题：变化量目标，包含既有的边界和反向用例。"""
    rng = np.random.default_rng(3)
    cur, nxt = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
    kc, kn = cur.copy(), nxt.copy()
    got = mod.b05_delta_target(cur, nxt)
    check("等于 下一步 - 当前（方向别写反）", np.allclose(got, nxt - cur), "是 nxt - cur，不是 cur - nxt")
    check("没有改动输入", np.array_equal(cur, kc) and np.array_equal(nxt, kn), "不要原地修改")


@exercise(6, "把预测的变化量加回去")
def _():
    """检查第 6 题：把预测的变化量加回去，包含既有的边界和反向用例。"""
    rng = np.random.default_rng(4)
    cur, d = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
    kc = cur.copy()
    check("等于 当前 + 变化量", np.allclose(mod.b06_predict_next(cur, d), cur + d), "")
    z = mod.b06_predict_next(cur, np.zeros_like(cur))
    check("变化量全 0 时就是复制基线（结果等于当前）", np.allclose(z, cur) and z is not cur, "返回新数组 cur + delta_hat，不要直接 return cur")
    check("没有改动输入", np.array_equal(cur, kc), "不要用 cur += delta_hat")


@exercise(7, "σ 单位的逐维均方误差")
def _():
    """检查第 7 题：σ 单位的逐维均方误差，包含既有的边界和反向用例。"""
    n, D = 7, 3
    rng = np.random.default_rng(5)
    pred, true = rng.normal(size=(n, D)), rng.normal(size=(n, D))
    std = np.array([0.5, 2.0, 10.0])
    got = np.asarray(mod.b07_mse_per_dim_sigma(pred, true, std))
    want = np.array([np.mean([((pred[i, d] - true[i, d]) / (std[d] + 1e-6)) ** 2 for i in range(n)]) for d in range(D)])
    check("形状 (D,)，每一维取自己的 σ", got.shape == (D,), f"实际 {got.shape}；沿着行（axis=0）取平均，不是沿着列")
    check("数值与逐元素手算一致", got.shape == (D,) and np.allclose(got, want, rtol=1e-9),
          f"实际 {np.round(got, 5).tolist()}，应为 {np.round(want, 5).tolist()}。顺序：先除以 (std+eps)、再平方、再取平均。注意是 mean 不是 sum，是平方不是绝对值")
    one = np.asarray(mod.b07_mse_per_dim_sigma(np.ones((4, 1)), np.zeros((4, 1)), np.array([2.0])))
    check("误差恒为 1、σ=2 → 0.25", one.shape == (1,) and abs(one[0] - 0.25) < 1e-5, f"实际 {one}")


@exercise(8, "“比复制低多少”：均值之比")
def _():
    """检查第 8 题：“比复制低多少”：均值之比，包含既有的边界和反向用例。"""
    got = mod.b08_ratio_of_means(np.array([0.1, 0.001]), np.array([0.2, 0.004]))
    check("返回 Python 浮点数", isinstance(got, float), f"实际类型 {type(got).__name__}；末尾 float(...)")
    check("= 0.101 / 0.204 ≈ 0.4951（不是逐维比值的平均 0.375）", isinstance(got, float) and abs(got - 0.101 / 0.204) < 1e-9,
          f"实际 {got!r}。先各自对维度取平均（np.mean），再相除")


# ---------------------------------------------------------------- C. 岭回归
@exercise(9, "岭回归的闭式解（截距不惩罚）")
def _():
    """检查第 9 题：岭回归的闭式解（截距不惩罚），包含既有的边界和反向用例。"""
    rng = np.random.default_rng(6)
    X = rng.normal(size=(80, 6)) + 10.0                                              # X、Y 都带很大的偏移：不居中的实现会在这里露馅
    W0 = rng.normal(size=(6, 2))
    Y = (X - 10.0) @ W0 + 50.0 + 0.1 * rng.normal(size=(80, 2))
    kx, ky = X.copy(), Y.copy()
    for lam in (3.0, 1e3):
        m = mod.b09_ridge_fit(X, Y, lam)
        ref = ref_ridge(X, Y, lam)
        ok_keys = isinstance(m, dict) and set(m) >= {"W", "xm", "ym"}
        check(f"lam={lam:g}：返回含 W、xm、ym 的字典", ok_keys, "return {'W': W, 'xm': xm, 'ym': ym}")
        if not ok_keys:
            return
        check(f"lam={lam:g}：xm、ym 是训练数据的列均值", np.allclose(m["xm"], ref["xm"]) and np.allclose(m["ym"], ref["ym"]), "先居中：xm = X.mean(0)，ym = Y.mean(0)，再对 X-xm、Y-ym 解 W")
        check(f"lam={lam:g}：W 与独立实现（数据增广 + lstsq）一致", m["W"].shape == (6, 2) and np.allclose(m["W"], ref["W"], atol=1e-7),
              f"最大差 {np.abs(m['W'] - ref['W']).max():.2e}。W = solve(Xcᵀ·Xc + lam·I, Xcᵀ·Yc)；常见错误：忘了 lam·I、没居中、把 I 的大小写成了 n")
    big = mod.b09_ridge_fit(X, Y, 1e8)
    pred = ref_predict(big, X)
    check("lam 极大时预测≈Y 的平均值（截距没有被压掉）", np.abs(pred.mean(0) - Y.mean(0)).max() < 1e-6 and np.abs(pred - Y.mean(0)).max() < 1.0,
          "如果预测接近 0，说明截距也被惩罚了（比如给 X 加了全 1 列一起惩罚）。居中之后截距就是 ym，不受 lam 影响")
    check("没有改动输入", np.array_equal(X, kx) and np.array_equal(Y, ky), "不要原地修改 X、Y")
    Xd = np.hstack([X, X[:, :1]])                                                    # 两列完全相同（共线）
    md = mod.b09_ridge_fit(Xd, Y, 1e-3)
    check("特征共线、lam 很小但 >0 时仍能解（有限值）", np.isfinite(md["W"]).all(), "用 np.linalg.solve(A, B)；lam·I 让矩阵可逆")


@exercise(10, "用岭回归模型预测")
def _():
    """检查第 10 题：用岭回归模型预测，包含既有的边界和反向用例。"""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(60, 5)) + 3.0
    Y = rng.normal(size=(60, 2)) + 20.0
    m = ref_ridge(X, Y, 2.0)
    X2 = rng.normal(size=(9, 5)) + 30.0                                              # 与训练均值差很远：用了 X2 自己均值的实现会露馅
    got = np.asarray(mod.b10_ridge_predict(m, X2))
    check("形状 (n, q)", got.shape == (9, 2), f"实际 {got.shape}")
    check("等于 (X - xm) @ W + ym（xm、ym 是训练时的）", got.shape == (9, 2) and np.allclose(got, ref_predict(m, X2), atol=1e-9),
          "减的是模型里保存的 xm，不是 X2.mean(0)；最后加 ym")


# ---------------------------------------------------------------- D. 选超参数与不确定性
@exercise(11, "在训练集内部选 λ（按 episode 分组）")
def _():
    """检查第 11 题：在训练集内部选 λ（按 episode 分组），包含既有的边界和反向用例。"""
    lams = [0.01, 1.0, 100.0, 1e4]
    rng = np.random.default_rng(8)
    # 情形 1：信号强、噪声小 → 应选小 λ
    ep = np.repeat(np.arange(30), 20)
    X = rng.normal(size=(600, 5))
    Y = X @ rng.normal(size=(5, 2)) + 0.01 * rng.normal(size=(600, 2))
    got = mod.b11_cv_pick_lambda(X, Y, ep, lams, 5, 7)
    check("返回值是候选 lams 里的一个", any(np.isclose(got, l) for l in lams), f"实际 {got!r}")
    check("信号强、噪声小：选小的 λ（≤ 1）", got in lams and got <= 1.0, f"选了 {got}。λ 太大会把有用的信号也压没；检查是不是选了误差最大的、或者误差算错了")
    # 情形 2：泄漏陷阱——每个 episode 有独特的"指纹"特征，Y 是每个 episode 自己的随机常数（对新 episode 毫无规律）
    fp = rng.normal(size=(30, 30))
    c = rng.normal(size=30)
    X2 = fp[ep] + 0.05 * rng.normal(size=(600, 30))
    Y2 = c[ep][:, None] + 0.05 * rng.normal(size=(600, 1))
    got2 = mod.b11_cv_pick_lambda(X2, Y2, ep, lams, 5, 7)
    check("泄漏陷阱：Y 对新 episode 不可预测 → 应选大的 λ（≥ 100）", got2 in lams and got2 >= 100.0,
          f"选了 {got2}。如果选了很小的 λ，多半是折没有按 episode 分：同一条轨迹同时在训练和考试里，模型靠‘认出这条轨迹’就能得高分。请用 b04_group_folds")


@exercise(12, "按 episode 重抽样的置信区间")
def _():
    """检查第 12 题：按 episode 重抽样的置信区间，包含既有的边界和反向用例。"""
    n_ep, per = 10, 40
    rng = np.random.default_rng(9)
    ep = np.repeat(np.arange(n_ep), per)
    ref_err = 1.0 + 0.2 * rng.random(n_ep * per)
    ratio_ep = np.linspace(0.2, 0.9, n_ep)                                           # 各 episode 里 method 相对 ref 的好坏差别很大
    meth = ref_err * ratio_ep[ep]
    lo, hi = mod.b12_bootstrap_ratio(meth, ref_err, ep, 2000, 7)
    point = meth.sum() / ref_err.sum()
    check("返回 (下限, 上限) 两个浮点数且下限 < 上限", isinstance(lo, float) and isinstance(hi, float) and lo < hi, f"实际 {(lo, hi)!r}")
    check("区间包含点估计", lo <= point <= hi, f"点估计 {point:.3f}，区间 [{lo:.3f}, {hi:.3f}]")
    _, inv = np.unique(ep, return_inverse=True)
    s_m, s_r = np.bincount(inv, weights=meth), np.bincount(inv, weights=ref_err)
    pick = np.random.default_rng(1).integers(0, n_ep, size=(4000, n_ep))
    r = s_m[pick].sum(1) / s_r[pick].sum(1)
    ref_w = np.percentile(r, 97.5) - np.percentile(r, 2.5)
    rows = np.random.default_rng(1).integers(0, n_ep * per, size=(4000, n_ep * per))
    row_w = np.percentile(meth[rows].sum(1) / ref_err[rows].sum(1), 97.5) - np.percentile(meth[rows].sum(1) / ref_err[rows].sum(1), 2.5)
    w = hi - lo
    check("区间宽度与‘按整条 episode 重抽样’一致（而不是窄得多的‘按行重抽样’）", 0.7 * ref_w < w < 1.4 * ref_w,
          f"你的宽度 {w:.3f}；按 episode 重抽样应约 {ref_w:.3f}，按行重抽样只有约 {row_w:.3f}。重抽样的单位是 episode，抽 m 个，累加被抽到的 episode 的误差总和")
    lo_frac, hi_frac = (r < lo).mean(), (r > hi).mean()
    check("下限≈2.5% 分位数、上限≈97.5% 分位数（不是 5%/95% 等别的分位数）", 0.012 < lo_frac < 0.04 and 0.012 < hi_frac < 0.04,
          f"参考重抽样结果里有 {lo_frac:.1%} 低于你的下限、{hi_frac:.1%} 高于你的上限，应各约 2.5%。np.percentile(r, [2.5, 97.5])")
    a, b = mod.b12_bootstrap_ratio(0.5 * ref_err, ref_err, ep, 500, 3)
    check("method 恒为 ref 的一半 → 区间收缩到 0.5", abs(a - 0.5) < 1e-9 and abs(b - 0.5) < 1e-9, f"实际 ({a}, {b})")
    c1, c2 = mod.b12_bootstrap_ratio(meth, ref_err, ep, 500, 5)
    d1, d2 = mod.b12_bootstrap_ratio(meth, ref_err, ep, 500, 5)
    check("同一个 seed 结果相同", (c1, c2) == (d1, d2), "用 np.random.default_rng(seed)")


# ---------------------------------------------------------------- E. 选择题
_KEYS = {"q1": "96e2e2c94d02b534", "q2": "d14b6ae0cbc51f4b", "q3": "2501e2fe43d858f1", "q4": "69a9828043db3a17", "q5": "fbb43cbbf51767ad",
         "q6": "ac78c6455837b3b0", "q7": "45ff49923feb7859", "q8": "89443923f22dc808", "q9": "8b77cfcdcf7bee66", "q10": "c72adbd855b96e33"}
_WHY = {
    "q1": ("验证集是用来模拟没见过的新数据；统计量只能来自训练集（用全部数据则把验证/测试的信息漏进了训练）。",
           "想想：真实使用时，新来的数据你事先拿不到它的均值和标准差。"),
    "q2": ("相邻帧几乎一样，随机抽帧让考试题和训练题几乎相同，评估虚高，λ 偏小；整条 episode 留出才像真正的新数据。",
           "想想：把一条轨迹的第 10 帧放进训练、第 11 帧放进考试，考试难吗？"),
    "q3": ("0.00112 / 0.00473 ≈ 0.236，所以误差是复制的 23.6%，降低约 76%。绝对数值取决于单位，要看相对复制的比值。",
           "先算 0.00112 ÷ 0.00473。再想：‘准确率’在这里有定义吗？"),
    "q4": ("落在边缘说明最优可能在网格之外，要把网格往那个方向扩大后重选（我们的结果里 λ 都落在网格中间，这也是核对项之一）。",
           "想想：如果真正最好的 λ 比网格最小值还小，你能选到它吗？"),
    "q5": ("变化量范围窄、好学；模型输出 0 即复制基线，二者可直接比较。线性回归当然也能直接预测下一步，只是更难学、也没有天然对照。",
           "想想：下一步和这一步的差别，和下一步本身，哪个数值范围小？"),
    "q6": ("打乱动作后，动作与状态变化的对应关系被破坏，优势消失（回到不用动作的水平），说明模型确实用到了真实配对——它是判断‘动作信息是真的’的有力检查。",
           "想想：如果模型是靠别的捷径（比如泄漏）变好的，打乱动作还会变差吗？"),
    "q7": ("在验证集上‘挑’，验证集就参与了选择，成绩偏乐观；选择应放在训练集内部（交叉验证），验证/测试只报告。",
           "想想：考试题你看过、还据此调整了答案，考出来的分数还能代表真实水平吗？"),
    "q8": ("区间不含 1 说明统计上能分开，但效应只有 0.2%，实际可忽略；而且只在‘线性 + 单帧特征’的条件下成立，不能推广成‘动作无用’。",
           "分开两件事：‘有没有差别’和‘差别大不大’。"),
    "q9": ("同一 episode 里相邻转移高度相关，按行抽样等于假装有 1557 个独立样本，区间会过窄；独立的单位是 episode（这里只有 14 个）。",
           "想想：有效的独立样本到底是 1557 个，还是 14 个？"),
    "q10": ("λ→∞ 时 W→0，预测只剩不被惩罚的截距，也就是训练集的平均变化量，所以预测 ≈ 当前 + 平均变化量（核对脚本里用精确等式验证过）。",
            "想想：W 被压到 0 之后，模型的输出还剩什么？"),
}


@exercise(13, "选择题：最容易判断错的地方（填 QUIZ_PITFALLS）")
def _():
    """检查第 13 题：选择题：最容易判断错的地方（填 QUIZ_PITFALLS），包含既有的边界和反向用例。"""
    quiz = mod.QUIZ_PITFALLS
    if all(v is None for v in quiz.values()):
        raise NotImplementedError
    for q in _KEYS:
        ans = quiz.get(q)
        if ans is None:
            check(f"{q}", False, "还没有填答案")
            continue
        letter = str(ans).strip().upper()
        ok = hashlib.sha256(f"{q}:{letter}".encode()).hexdigest()[:16] == _KEYS[q]
        if ok:
            check(f"{q}（你选 {letter}）", True)
            info(f"{q} 解释：{_WHY[q][0]}")
        else:
            check(f"{q}（你选 {letter}）", False, _WHY[q][1])


# ---------------------------------------------------------------- F. 串起来
@exercise(14, "迷你完整流程（把零件串起来）")
def _():
    """检查第 14 题：迷你完整流程（把零件串起来），包含既有的边界和反向用例。"""
    rng = np.random.default_rng(10)
    D, A = 3, 2
    M = rng.normal(size=(A, D))

    def make(n, shift):
        """构造分组交叉验证或流程测试所需的可复现数据。"""
        cur = rng.normal(0, [1.0, 5.0, 0.2], (n, D)) + shift
        a = rng.normal(size=(n, A))
        nxt = cur + 0.3 * a @ M + np.array([0.05, 0.0, -0.01]) + 0.01 * rng.normal(size=(n, D))
        return cur, a, nxt

    tr, va = make(400, 0.0), make(150, np.array([2.0, -3.0, 0.5]))                  # 验证集整体有偏移：用了验证集统计量的实现会露馅
    got = mod.b14_mini_pipeline(*tr, *va, 10.0)
    ok_keys = isinstance(got, dict) and set(got) >= {"copy", "ridge", "ratio"}
    check("返回含 copy、ridge、ratio 的字典（值是 Python 浮点数）", ok_keys and all(isinstance(got[k], float) for k in ("copy", "ridge", "ratio")),
          "return {'copy': float(...), 'ridge': float(...), 'ratio': ...}")
    if not ok_keys:
        return
    c_ref, r_ref = ref_pipeline(*tr, *va, 10.0)
    check("复制基线的误差正确", abs(got["copy"] - c_ref) < 1e-9 * max(1, abs(c_ref)),
          f"你的 {got['copy']:.6g}，应为 {c_ref:.6g}。复制的预测是 cur_va 本身；误差用 b07，σ 是训练集里 cur 每一维的标准差，再对维度取平均")
    check("线性残差回归的误差正确", abs(got["ridge"] - r_ref) < 1e-6 * max(1, abs(r_ref)),
          f"你的 {got['ridge']:.6g}，应为 {r_ref:.6g}。逐步排查：①验证集标准化用的是训练集统计量吗 ②变化量的 mean/std 来自训练集吗 "
          "③预测出的标准化变化量用 b03 还原了吗 ④最后是 cur_va + 变化量 吗")
    check("ratio = ridge / copy，且线性明显优于复制（< 0.5）", abs(got["ratio"] - r_ref / c_ref) < 1e-6 and got["ratio"] < 0.5, f"ratio={got['ratio']:.4f}")


# ---------------------------------------------------------------- 运行
status = {}
for num, title, fn in EXERCISES:
    if args.numbers and num not in args.numbers:
        continue
    print(f"\n== B{num:02d} {title}")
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
todo = [f"B{n:02d}" for n, s in status.items() if s == "todo"]
fail = [f"B{n:02d}" for n, s in status.items() if s == "fail"]
print(f"\n== 汇总：{n_pass}/{len(status)} 题通过" + (f"；未通过：{' '.join(fail)}" if fail else "") + (f"；尚未做：{' '.join(todo)}" if todo else ""))
raise SystemExit(0 if n_pass == len(status) else 1)
