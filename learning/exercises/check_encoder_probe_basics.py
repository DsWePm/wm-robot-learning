"""检查 encoder_probe_basics.py 里的练习题，并告诉你没过的原因。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/exercises/check_encoder_probe_basics.py          # 检查全部
    bash scripts/run.sh python ~/Job/learning/exercises/check_encoder_probe_basics.py 1 3      # 只检查 P01、P03
    bash scripts/run.sh python ~/Job/learning/exercises/check_encoder_probe_basics.py --file 别的文件.py   # 检查别的文件（如参考答案）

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
ap.add_argument("numbers", nargs="*", type=int, help="只检查这些题号（如 1 3）；不写就检查全部")
ap.add_argument("--file", default=str(HERE / "encoder_probe_basics.py"), help="要检查的练习文件，默认是你的 encoder_probe_basics.py")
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


def ref_ridge(Xtr, Ytr, Xte, lam):
    """用不惩罚截距的岭回归计算检查器参考解。"""
    xm, ym = Xtr.mean(0), Ytr.mean(0)
    A, B = Xtr - xm, Ytr - ym
    return (Xte - xm) @ np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B) + ym


# ---------------------------------------------------------------- P01 - P07
@exercise(1, "岭回归探针")
def _():
    """检查第 1 题：岭回归探针，包含既有的边界和反向用例。"""
    Xtr, Ytr, Xte = np.array([[0.0], [1.0], [2.0]]), np.array([[1.0], [3.0], [5.0]]), np.array([[3.0]])
    r = np.asarray(mod.p01_ridge_probe(Xtr, Ytr, Xte, 1e-9))
    check("例子 y=2x+1，lam 很小，x=3 → 约 7", r.shape == (1, 1) and abs(r[0, 0] - 7) < 1e-6, f"实际 {r!r}")
    r = np.asarray(mod.p01_ridge_probe(Xtr, Ytr, Xte, 1e9))
    check("lam 很大 → 预测趋近训练集 y 的均值 3（截距不惩罚）", abs(r[0, 0] - 3) < 1e-3,
          f"实际 {r[0, 0]:.4f}；如果接近 0，说明截距也被惩罚了——先中心化，在中心化的数据上解")
    rng = np.random.default_rng(0)
    Xtr, Ytr = rng.normal(size=(40, 6)) + 5, rng.normal(size=(40, 3))
    Xte = rng.normal(size=(9, 6)) + 50                     # 测试集分布明显偏移：用测试集自己的均值会算错
    r = np.asarray(mod.p01_ridge_probe(Xtr, Ytr, Xte, 2.0))
    check("随机数据（测试集均值与训练集不同）与参考一致", r.shape == (9, 3) and np.allclose(r, ref_ridge(Xtr, Ytr, Xte, 2.0), atol=1e-8),
          "测试集要减**训练集**的均值 xm，不能用 Xte.mean(0)；Y 也要用训练集均值中心化再加回去")


@exercise(2, "平面误差（厘米）")
def _():
    """检查第 2 题：平面误差（厘米），包含既有的边界和反向用例。"""
    r = np.asarray(mod.p02_planar_error_cm(np.array([[0.03, 0.04, 0.9]]), np.array([[0.0, 0.0, 0.8]])))
    check("例子 → [5.0]（z 不算）", r.shape == (1,) and abs(r[0] - 5.0) < 1e-9, f"实际 {r!r}；只用前两列，米乘 100 变厘米")
    rng = np.random.default_rng(1)
    p, t = rng.normal(size=(7, 3)), rng.normal(size=(7, 3))
    r = np.asarray(mod.p02_planar_error_cm(p, t))
    check("每个样本一个数，形状 (7,)", r.shape == (7,) and np.allclose(r, np.linalg.norm(p[:, :2] - t[:, :2], axis=1) * 100),
          "沿 axis=1 求范数，每行一个距离")


@exercise(3, "按通道的均值和标准差")
def _():
    """检查第 3 题：按通道的均值和标准差，包含既有的边界和反向用例。"""
    rng = np.random.default_rng(2)
    F = rng.normal(size=(5, 4, 3, 3)) * np.array([1, 2, 3, 0.5])[None, :, None, None] + np.array([0, 1, -1, 4])[None, :, None, None]
    m, s = (np.asarray(v) for v in mod.p03_per_channel_stats(F))
    check("形状都是 (C,)=(4,)", m.shape == (4,) and s.shape == (4,), f"实际 {m.shape}、{s.shape}；沿 axis=(0,2,3) 求")
    check("数值正确（总体标准差，ddof=0）", np.allclose(m, F.mean((0, 2, 3))) and np.allclose(s, F.std((0, 2, 3))),
          "均值和标准差都要把样本和格子一起平均掉；np.std 默认 ddof=0")


@exercise(4, "数近似常数的维度")
def _():
    """检查第 4 题：数近似常数的维度，包含既有的边界和反向用例。"""
    rng = np.random.default_rng(3)
    F = np.column_stack([np.full(20, 0.1), np.zeros(20), rng.normal(size=20), 1e-4 * rng.normal(size=20), 1e-2 * rng.normal(size=20)])
    r = mod.p04_count_near_constant(F, 1e-3)
    check("5 列里有 3 列（常数 0.1、全 0、1e-4 级）小于 1e-3 → 3", r == 3, f"实际 {r!r}；沿 axis=0 求标准差，和阈值比较，不要用 == 0")
    check("返回 Python int", type(r) is int, f"类型是 {type(r).__name__}，用 int(...) 转一下")
    check("阈值参数生效（thr=1e-5 → 2）", mod.p04_count_near_constant(F, 1e-5) == 2, "")


@exercise(5, "1×1 卷积")
def _():
    """检查第 5 题：1×1 卷积，包含既有的边界和反向用例。"""
    rng = np.random.default_rng(4)
    x, W, b = rng.normal(size=(2, 5, 3, 4)), rng.normal(size=(3, 5)), rng.normal(size=3)
    ref = np.zeros((2, 3, 3, 4))
    for n in range(2):
        for i in range(3):
            for j in range(4):
                ref[n, :, i, j] = W @ x[n, :, i, j] + b
    r = np.asarray(mod.p05_conv1x1(x, W, b))
    check("形状 (N,K,H,W)=(2,3,3,4)", r.shape == (2, 3, 3, 4), f"实际 {r.shape}")
    check("与逐格子的线性层一致", r.shape == ref.shape and np.allclose(r, ref), "out[n,:,i,j] = W @ x[n,:,i,j] + b；偏置加在 K 维上，W 不要转置")
    info(f"参数量：1×1 卷积 {W.size + b.size} 个；把 5×3×4 展平接到 3 维的全连接层要 {5 * 3 * 4 * 3 + 3} 个——差了 H×W 倍")


@exercise(6, "训练显存估算")
def _():
    """检查第 6 题：训练显存估算，包含既有的边界和反向用例。"""
    r = mod.p06_train_vram_mb(11.7e6)
    check("ResNet18、adam、float32 → 187.2 MB", isinstance(r, float) and abs(r - 187.2) < 1e-6, f"实际 {r!r}；权重 + 梯度 + 两份动量 = 4 份，MB 按 1e6 算")
    check("sgd_momentum → 3 份", abs(mod.p06_train_vram_mb(1e6, "sgd_momentum") - 12.0) < 1e-9, "权重 + 梯度 + 1 份动量")
    check("sgd → 2 份；adamw 与 adam 相同", abs(mod.p06_train_vram_mb(1e6, "sgd") - 8.0) < 1e-9 and abs(mod.p06_train_vram_mb(1e6, "adamw") - 16.0) < 1e-9, "")
    check("float16（bytes_per=2）减半", abs(mod.p06_train_vram_mb(1e6, "adam", 2) - 8.0) < 1e-9, "")
    try:
        mod.p06_train_vram_mb(1e6, "lion?")
        ok = False
    except ValueError:
        ok = True
    check("不认识的优化器 → ValueError", ok, "对不在表里的名字 raise ValueError")


@exercise(7, "分层学习率的参数分组")
def _():
    """检查第 7 题：分层学习率的参数分组，包含既有的边界和反向用例。"""
    named = [("layer4.0.conv1.weight", True), ("reduce.weight", True), ("mlp.layer4.x", True), ("stem.weight", False),
             ("layer4.1.bn2.weight", True), ("layer4.1.bn2.bias", False), ("mlp.net.0.weight", True)]
    r = mod.p07_param_groups(named, "layer4.", 3e-4, 0.1)
    check("返回两组，头在前", isinstance(r, list) and len(r) == 2, f"实际 {r!r}")
    head, back = r[0], r[1]
    check("头：可训练且不以前缀开头，保持顺序", head["names"] == ["reduce.weight", "mlp.layer4.x", "mlp.net.0.weight"],
          f"实际 {head['names']}；用 startswith（'mlp.layer4.x' 不是主干），冻结参数不放")
    check("主干：只放可训练的 layer4 参数", back["names"] == ["layer4.0.conv1.weight", "layer4.1.bn2.weight"], f"实际 {back['names']}")
    check("学习率：头 3e-4，主干 3e-5", abs(head["lr"] - 3e-4) < 1e-15 and abs(back["lr"] - 3e-5) < 1e-15, f"实际 {head['lr']}、{back['lr']}")


# ---------------------------------------------------------------- P08
_KEYS = {"q1": "227effd0f0211c62", "q2": "3d9c97ee45947882", "q3": "06217269d5c7af55", "q4": "b634a8333266441f", "q5": "aa2a5c0e05888822",
         "q6": "ac78c6455837b3b0", "q7": "242d38a9a6e8adda", "q8": "39f95f59afaa9522", "q9": "e19608e84d37f3c9", "q10": "c69a9867de9de4cc",
         "q11": "19b8f64da90dd1e2", "q12": "9d4e72c9d2036d77"}
_WHY = {
    "q1": ("线性读出器能力弱，读得出说明信息本来就在特征里、而且好用；强读出器可能是自己“算”出来的。",
           "想想：如果用一个很大的网络才读得出，功劳是特征的还是读出器的？"),
    "q2": ("测试集只能用来报告一次；任何选择（包括 λ）都要在训练集内部完成，否则误差会偏乐观。",
           "在测试集上挑 λ 等于偷看答案。"),
    "q3": ("坍塌要两个条件：编码器在训练，且目标是它自己的输出。冻结编码器两条都不满足。",
           "编码器冻结时，它能“偷懒”输出常数吗？"),
    "q4": ("重建、EMA+停止梯度、方差正则、对比学习是四种对策；调大学习率与坍塌无关，还更不稳定。",
           "四个选项里哪一个不是在“阻止所有输出变成同一个常数”？"),
    "q5": ("174 维在训练集恒为 0，除以 (0+1e-6) 后验证集里一点点非零就变成上百万；改成按通道标准化解决。训练损失正常是因为训练集里这些维度确实是 0。",
           "训练损失正常、只有验证爆了——问题出在训练集和验证集“不一样”的地方，看看标准化的分母。"),
    "q6": ("展平后第一层 216 万参数、训练损失 0.13 最低、验证 0.89 最差，是过拟合；1×1 卷积在格子间共享权重，参数只有约 1.6 万。",
           "看看训练损失和验证损失的对比：哪种模式是过拟合？"),
    "q7": ("11.7e6 × 4 字节 × 4 份（权重、梯度、两份动量）≈ 187 MB；47 MB 只是权重。",
           "Adam 有几份额外状态？梯度算不算？"),
    "q8": ("冻结 + eval 模式 = 确定性的函数，同一张图永远同一个输出，所以可以算一次存起来；如果要做图像层面的增强（随机裁剪），就不能缓存了。",
           "缓存成立的前提是什么？“输出永远一样”。"),
    "q9": ("实测：冻结 best 0.7557；十分之一学习率 0.8113；同学习率 0.7582；加平移 0.7674。之后都过拟合（平台 0.79–0.93），只有冻结稳定在 0.78。",
           "回去看 finetune-layer4.md 的表：有没有哪个微调变体明显好于冻结？"),
    "q10": ("中间层没有自己的监督目标，只能从最终损失拿梯度；自编码器有“重建输入”这个目标，所以能单独训练（World Models 就是这样）。",
            "区分“网络里的层”和“系统里的模块”。"),
    "q11": ("例如 50000 × 768 的矩阵，按词的编号取一行；它是模型参数，不是编码器输出。",
            "NLP 里“查表”拿到词向量的那个东西叫什么？"),
    "q12": ("权重移动多，预训练特征被改得多；这里位置探针也变差了。但只有种子 7 一个模型，而且微调结果每次重跑会有波动，只能算提示。",
            "这是单种子的观察，答案要既解释现象又不过度下结论。"),
}


@exercise(8, "选择题：这几轮最容易判断错的地方（填 QUIZ_PROBE）")
def _():
    """检查第 8 题：选择题：这几轮最容易判断错的地方（填 QUIZ_PROBE），包含既有的边界和反向用例。"""
    quiz = mod.QUIZ_PROBE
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
    print(f"\n== P{num:02d} {title}")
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
todo = [f"P{n:02d}" for n, s in status.items() if s == "todo"]
fail = [f"P{n:02d}" for n, s in status.items() if s == "fail"]
print(f"\n== 汇总：{n_pass}/{len(status)} 题通过" + (f"；未通过：{' '.join(fail)}" if fail else "") + (f"；尚未做：{' '.join(todo)}" if todo else ""))
raise SystemExit(0 if n_pass == len(status) else 1)
