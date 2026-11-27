"""检查 bc_basics.py 里的练习题，并告诉你没过的原因。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/exercises/check_bc_basics.py          # 检查全部
    bash scripts/run.sh python ~/Job/learning/exercises/check_bc_basics.py 5 7      # 只检查 C05、C07
    bash scripts/run.sh python ~/Job/learning/exercises/check_bc_basics.py --file 别的文件.py   # 检查别的文件（如参考答案）

还没做的题显示"尚未做"，不影响其他题。被检查的题全部通过，退出码为 0。
测试数据都是专门挑的：每题有一两个"容易写错的情形"，过了说明你避开了那些坑。
"""
import argparse
import hashlib
import importlib.util
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("numbers", nargs="*", type=int, help="只检查这些题号（如 5 7）；不写就检查全部")
ap.add_argument("--file", default=str(HERE / "bc_basics.py"), help="要检查的练习文件，默认是你的 bc_basics.py")
args = ap.parse_args()
FILE = str(Path(args.file).expanduser().resolve())
spec = importlib.util.spec_from_file_location("exercise_module", FILE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

EXERCISES = []
current = {"ok": True}
torch.set_num_threads(1)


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


def small_net(seed=0):
    """固定随机种子构造检查用的小网络，保证不同实现输入相同。"""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))


def close_params(a, b, tol=1e-7):
    """比较两个网络所有参数是否在既有误差容限内一致。"""
    return max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters())) < tol


def ref_step(model, opt, x, y, max_norm):
    """计算参考训练一步的损失与裁剪前梯度范数，供练习结果核对。"""
    model.train()
    loss = F.mse_loss(model(x), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    pre = torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters())).item()      # 裁剪之前的总范数（手算）
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    opt.step()
    return float(loss.detach()), pre


# ---------------------------------------------------------------- C01 - C09
@exercise(1, "MLP 的参数个数")
def _():
    """检查第 1 题：MLP 的参数个数，包含既有的边界和反向用例。"""
    for args_, want in (((520, 256, 2, 7), 200967), ((10, 4, 1, 3), 59), ((5, 8, 0, 2), 12), ((3, 3, 3, 1), 40)):
        r = mod.c01_mlp_param_count(*args_)
        check(f"input={args_[0]}, hidden={args_[1]}, 隐藏层数={args_[2]}, out={args_[3]} → {want}", r == want and isinstance(r, (int, np.integer)),
              f"实际 {r!r}。每个 Linear(a→b) 有 a*b+b 个参数（别漏偏置）；隐藏层数为 0 时只有一个 Linear")


@exercise(2, "用 nn.Sequential 搭 MLP")
def _():
    """检查第 2 题：用 nn.Sequential 搭 MLP，包含既有的边界和反向用例。"""
    for (d, h, n, o) in ((520, 256, 2, 7), (6, 5, 1, 3), (6, 5, 0, 2)):
        net = mod.c02_build_mlp(d, h, n, o)
        ok_type = isinstance(net, nn.Sequential)
        check(f"({d},{h},{n},{o})：返回 nn.Sequential", ok_type, f"实际 {type(net).__name__}")
        if not ok_type:
            return
        mods = list(net)
        check(f"({d},{h},{n},{o})：模块依次是 [Linear, ReLU]×{n} 再加一个 Linear，共 {2 * n + 1} 个", len(mods) == 2 * n + 1 and all(isinstance(m, nn.Linear if i % 2 == 0 else nn.ReLU) for i, m in enumerate(mods)),
              f"实际 {[type(m).__name__ for m in mods]}。最后一层后面不能再接 ReLU，否则输出永远 ≥ 0")
        want_params = sum(a * b + b for a, b in zip([d] + [h] * n, [h] * n + [o]))
        check(f"({d},{h},{n},{o})：参数个数 {want_params}，输入 (4,{d}) 得到输出 (4,{o})",
              sum(p.numel() for p in net.parameters()) == want_params and tuple(net(torch.zeros(4, d)).shape) == (4, o),
              f"实际参数 {sum(p.numel() for p in net.parameters())}；检查每个 Linear 的输入输出维度")


@exercise(3, "连续动作与夹爪分开的损失")
def _():
    """检查第 3 题：连续动作与夹爪分开的损失，包含既有的边界和反向用例。"""
    torch.manual_seed(0)
    pred = torch.randn(8, 7, requires_grad=True)
    target = torch.randn(8, 7)
    for w in (1.0, 3.0):
        out = mod.c03_bc_loss(pred, target, w)
        ok_form = isinstance(out, tuple) and len(out) == 3 and all(isinstance(t, torch.Tensor) for t in out)
        check(f"grip_weight={w}：返回三个张量 (total, cont, grip)", ok_form, "return total, cont, grip")
        if not ok_form:
            return
        total, cont, grip = out
        wc = ((pred[:, :6] - target[:, :6]) ** 2).mean()
        wg = ((pred[:, 6] - target[:, 6]) ** 2).mean()
        check(f"grip_weight={w}：cont = 前 6 维的 MSE", abs(cont.item() - wc.item()) < 1e-6, f"实际 {cont.item():.6f}，应为 {wc.item():.6f}。别把 7 维混在一起平均")
        check(f"grip_weight={w}：grip = 第 7 维的 MSE", abs(grip.item() - wg.item()) < 1e-6, f"实际 {grip.item():.6f}，应为 {wg.item():.6f}")
        check(f"grip_weight={w}：total = cont + {w}·grip", abs(total.item() - (wc + w * wg).item()) < 1e-6, f"实际 {total.item():.6f}")
    check("total 带梯度，可以反向传播", total.requires_grad and (total.backward() or True) and pred.grad is not None, "不要用 .item() 或 .detach() 处理 total")


@exercise(4, "动作标准化的参数（夹爪原样）")
def _():
    """检查第 4 题：动作标准化的参数（夹爪原样），包含既有的边界和反向用例。"""
    mean = np.array([0.1, -0.2, 0.3, 0.0, 0.05, -0.1, 0.4])
    std = np.array([0.5, 0.6, 0.7, 0.05, 0.08, 0.09, 0.99])
    km, ks = mean.copy(), std.copy()
    for g in (6, 2):
        m, s = mod.c04_action_scaling(mean, std, 1e-6, g)
        m, s = np.asarray(m), np.asarray(s)
        check(f"夹爪维度={g}：形状 (7,)、类型 float64", m.shape == (7,) and s.shape == (7,) and m.dtype == np.float64 and s.dtype == np.float64, f"实际 {m.shape} {m.dtype}")
        check(f"夹爪维度={g}：夹爪那一维 mean=0、scale=1", m[g] == 0.0 and s[g] == 1.0, f"实际 mean={m[g]}, scale={s[g]}")
        others = [i for i in range(7) if i != g]
        check(f"夹爪维度={g}：其余维 mean=原均值，scale=标准差+eps", np.allclose(m[others], mean[others]) and np.allclose(s[others], std[others] + 1e-6, atol=1e-12), "scale = std + eps")
        a = np.random.default_rng(0).normal(size=(5, 7))
        back = ((a - m) / s) * s + m
        check(f"夹爪维度={g}：标准化再还原回到原值；夹爪那一列标准化前后不变", np.allclose(back, a, atol=1e-12) and np.allclose(((a - m) / s)[:, g], a[:, g]), "")
    check("没有改动传入的 mean、std", np.array_equal(mean, km) and np.array_equal(std, ks), "先 .copy() 再赋值")


@exercise(5, "一次训练更新")
def _():
    """检查第 5 题：一次训练更新，包含既有的边界和反向用例。"""
    torch.manual_seed(1)
    batches = [(torch.randn(16, 4), torch.randn(16, 3)) for _ in range(3)]
    ma, mb = small_net(), small_net()
    oa, ob = torch.optim.Adam(ma.parameters(), 1e-2), torch.optim.Adam(mb.parameters(), 1e-2)
    ma.eval()                                                                       # 调用前处于 eval 模式：函数里必须切回 train
    max_norm = 0.05                                                                 # 很小，保证每一步都真的发生了裁剪
    ok_all = ok_norm = ok_types = True
    for x, y in batches:
        got = mod.c05_train_step(ma, oa, x, y, max_norm)
        want = ref_step(mb, ob, x, y, max_norm)
        ok_types &= isinstance(got, tuple) and len(got) == 2 and all(isinstance(v, float) for v in got)
        if ok_types:
            ok_all &= abs(got[0] - want[0]) < 1e-6
            ok_norm &= abs(got[1] - want[1]) < 1e-5 * max(1.0, want[1])
    check("返回 (loss, grad_norm) 两个 Python 浮点数", ok_types, "return float(loss.detach()), float(grad_norm)")
    check("loss 与参考一致", ok_types and ok_all, "loss = F.mse_loss(model(x), y)")
    check("grad_norm 是裁剪之前的范数", ok_types and ok_norm, f"clip_grad_norm_ 的返回值就是裁剪前的范数；这里 max_norm={max_norm} 很小，如果你返回的是裁剪后的范数，会恒等于 {max_norm}")
    check("连续 3 次更新之后，参数与参考实现一致", close_params(ma, mb), "常见原因：忘了 opt.zero_grad（梯度累加）、裁剪放在 step 之后、少了 loss.backward()")
    check("函数把模型切到了训练模式", ma.training, "函数开头 model.train()")


@exercise(6, "评估：eval、不记梯度、按样本数加权")
def _():
    """检查第 6 题：评估：eval、不记梯度、按样本数加权，包含既有的边界和反向用例。"""
    torch.manual_seed(2)
    model = nn.Linear(3, 1)
    batches = [(torch.randn(100, 3), torch.randn(100, 1)), (torch.randn(100, 3), torch.randn(100, 1)), (torch.randn(7, 3), torch.randn(7, 1) + 10.0)]   # 最后一小批的误差很大
    with torch.no_grad():
        losses = [F.mse_loss(model(x), y).item() for x, y in batches]
        want = sum(l * x.shape[0] for l, (x, _) in zip(losses, batches)) / sum(x.shape[0] for x, _ in batches)
    naive = sum(losses) / len(losses)
    model.train()
    r = mod.c06_evaluate(model, batches)
    check("返回 Python 浮点数", isinstance(r, float), f"实际类型 {type(r).__name__}")
    check("按样本数加权的平均", isinstance(r, float) and abs(r - want) < 1e-6, f"实际 {r:.6f}，应为 {want:.6f}（直接把各批平均值再平均会得到 {naive:.6f}，把只有 7 个样本的小批权重夸大了）")
    check("模型处于 eval 模式", not model.training, "model.eval()")
    seen = []
    hook = model.register_forward_hook(lambda m, i, o: seen.append(torch.is_grad_enabled()))
    mod.c06_evaluate(model, batches)
    hook.remove()
    check("前向计算时梯度记录是关闭的（不白白建计算图）", len(seen) == 3 and not any(seen), "把前向和损失放进 with torch.no_grad(): 里")
    check("评估结束后梯度记录已恢复", torch.is_grad_enabled(), "用 with torch.no_grad(): 它会自动恢复")


@exercise(7, "checkpoint 的保存与重载")
def _():
    """检查第 7 题：checkpoint 的保存与重载，包含既有的边界和反向用例。"""
    torch.manual_seed(3)
    batches = [(torch.randn(16, 4), torch.randn(16, 3)) for _ in range(3)]
    m1 = small_net(0)
    o1 = torch.optim.Adam(m1.parameters(), 1e-2)
    for x, y in batches[:2]:
        ref_step(m1, o1, x, y, 10.0)
    cfg = {"lr": 0.01, "cameras": ["image"]}
    with tempfile.TemporaryDirectory() as td:
        path = str(Path(td) / "c.pt")
        mod.c07_save_checkpoint(path, m1, o1, 2, cfg)
        check("文件已写出", Path(path).exists(), "torch.save(字典, path)")
        try:
            ck = torch.load(path, weights_only=True)
            loadable = True
        except Exception as e:
            ck, loadable = None, False
            err = f"{type(e).__name__}: {str(e)[:80]}"
        check("用 weights_only=True 能加载（里面只有张量和基础类型）", loadable, "多半是存了 torch.__version__ 这种 str 的子类，要写 str(torch.__version__)" + ("" if loadable else f"；报错：{err}"))
        if not loadable:
            return
        check("字典有 model、optimizer、step、config、torch_version 这些键", all(k in ck for k in ("model", "optimizer", "step", "config", "torch_version")), f"实际键 {sorted(ck)}")
        check("step 是整数 2；config 原样保存", ck["step"] == 2 and isinstance(ck["step"], int) and ck["config"] == cfg, f"step={ck['step']!r}")
        check("torch_version 是普通字符串（类型恰为 str）", type(ck["torch_version"]) is str, f"实际类型 {type(ck['torch_version']).__name__}")
        m2 = small_net(99)
        o2 = torch.optim.Adam(m2.parameters(), 1e-2)
        step = mod.c07_load_checkpoint(path, m2, o2)
        check("重载返回保存时的 step（整数 2）", step == 2 and isinstance(step, int), f"实际 {step!r}")
        check("重载后权重与保存时一致", close_params(m1, m2), "model.load_state_dict(ck['model'])")
        x, y = batches[2]
        ref_step(m1, o1, x, y, 10.0)
        ref_step(m2, o2, x, y, 10.0)
        check("接着训练一步：与不中断的训练结果一致（说明优化器状态也恢复了）", close_params(m1, m2),
              "没有恢复优化器：opt.load_state_dict(ck['optimizer'])。Adam 内部有动量，不恢复的话下一步的更新量就不一样")


@exercise(8, "固定种子、可复现的 DataLoader")
def _():
    """检查第 8 题：固定种子、可复现的 DataLoader，包含既有的边界和反向用例。"""
    X = torch.arange(10, dtype=torch.float32)[:, None]
    Y = X * 2

    def epochs(loader, n=2):
        """执行连续或分段训练的检查流程，返回用于对比的模型与优化器状态。"""
        return [[b[0].flatten().tolist() for b in loader] for _ in range(n)]

    torch.manual_seed(1)
    a = epochs(mod.c08_seeded_loader(X, Y, 4, 7))
    torch.manual_seed(2)                                                            # 全局种子换了，顺序仍应由 seed=7 决定
    b = epochs(mod.c08_seeded_loader(X, Y, 4, 7))
    c = epochs(mod.c08_seeded_loader(X, Y, 4, 8))
    sizes = [len(x) for x in a[0]]
    check("保留最后不满的一批：批大小依次 4、4、2", sizes == [4, 4, 2], f"实际 {sizes}（drop_last=False）")
    check("每个 epoch 里每个样本恰好出现一次", all(sorted(sum(e, [])) == [float(i) for i in range(10)] for e in a), "shuffle=True，不要丢样本也不要重复")
    check("同一个 seed：不管全局种子怎么变，顺序都相同", a == b, "用专属的 torch.Generator 并 manual_seed(seed)，别依赖全局 torch.manual_seed")
    check("换一个 seed：顺序不同", a != c, "")
    check("同一个 loader 的第 2 个 epoch 与第 1 个顺序不同（每个 epoch 重新打乱）", a[0] != a[1], "shuffle=True")


@exercise(9, "推理：标准化 → 网络 → 还原 → 裁剪")
def _():
    """检查第 9 题：推理：标准化 → 网络 → 还原 → 裁剪，包含既有的边界和反向用例。"""
    torch.manual_seed(4)
    model = nn.Linear(3, 2)
    obs = torch.randn(5, 3) * 5
    keep = obs.clone()
    om, os_ = torch.tensor([0.5, -0.5, 1.0]), torch.tensor([2.0, 1.0, 3.0])
    am, as_ = torch.tensor([0.1, -0.1]), torch.tensor([0.8, 0.4])
    with torch.no_grad():
        want = (model((obs - om) / os_) * as_ + am).clamp(-1, 1)
    for before in (True, False):
        model.train(before)
        out = mod.c09_predict_action(model, obs, om, os_, am, as_)
        check(f"调用前 training={before}：结果与手算一致", isinstance(out, torch.Tensor) and out.shape == (5, 2) and torch.allclose(out, want, atol=1e-6),
              "顺序：(obs-obs_mean)/obs_scale → 网络 → ×act_scale+act_mean → clamp(-1,1)")
        check(f"调用前 training={before}：调用后模型的模式恢复成原样", model.training == before, "was = model.training … 最后 model.train(was)")
    check("输出不带梯度", not out.requires_grad, "with torch.no_grad():")
    check("输出被裁剪在 [-1, 1] 内（即使观测很极端）", mod.c09_predict_action(model, torch.full((2, 3), 1e4), om, os_, am, as_).abs().max().item() <= 1.0, "最后 .clamp(-1.0, 1.0)")
    check("没有改动输入 obs", torch.equal(obs, keep), "不要用 obs -= ... 这类原地操作")


# ---------------------------------------------------------------- C10 选择题
_KEYS = {"q1": "26e8108e43dea515", "q2": "3d9c97ee45947882", "q3": "06217269d5c7af55", "q4": "69a9828043db3a17", "q5": "efeafc86344da0b5",
         "q6": "70425e0bfb4a573a", "q7": "16dd052a869d89a8", "q8": "f98cc196593da1da", "q9": "b25dce13077091b1", "q10": "c72adbd855b96e33"}
_WHY = {
    "q1": ("训练拟合只说明在示教观测上拟合得好；上线后小误差会把机器人带到示教里没见过的状态，误差滚雪球（分布偏移／复合误差），所以必须闭环评测。", "想想：策略自己做了一个稍微不同的动作，下一帧的观测还在示教的分布里吗？"),
    "q2": ("夹爪是 ±1 的开关量，标准化没有意义；mean=0、scale=1 让标准化和还原对它什么都不做，仍严格互逆。", "夹爪的取值只有哪两个？把它“标准化”能得到什么有意义的东西吗？"),
    "q3": ("Adam 等优化器内部有动量等状态；续训时不恢复，下一步的更新量就和不中断时不同（我们的检查用“续训一步参数完全一致”来验证）。", "想想 Adam 里除了权重还记着什么。"),
    "q4": ("裁剪前的范数反映真实的梯度大小，能看出是否爆炸；裁剪后的数永远不超过上限，什么也看不出。clip_grad_norm_ 返回的正是裁剪前的范数。", "如果日志里记的是裁剪之后的，梯度真的爆炸了你还看得出来吗？"),
    "q5": ("eval 改变层的行为（BatchNorm、Dropout），no_grad 不记录计算图；两个管不同的事，缺一不可。", "它们一个管“层怎么算”，一个管“要不要记账”。"),
    "q6": ("weights_only 只允许张量和基础类型；torch.__version__ 这种 str 的子类、numpy 数组、自定义类都会被拒绝。解决办法是存之前转成普通类型，如 str(torch.__version__)（这是我们真遇到过的）。", "看报错里的 “Unsupported global” 后面写的是什么类型。"),
    "q7": ("最后一批往往较小，直接平均各批均值会夸大小批的权重；按样本数加权才等于整个数据集上的平均损失（我们的检查拿“整个验证集一次算”来对照）。", "100 个样本和 7 个样本，各占一票公平吗？"),
    "q8": ("MSE 会把多种合理做法平均，输出“中间”的动作，可能撞上障碍——行为克隆处理多峰分布的已知弱点。", "两个目标的平均值，还是不是任何一个合理的做法？"),
    "q9": ("同一行的 a_t 才是示教者看到这个观测时做的动作；配 a_{t+1} 就错位了（我们手算对齐检查过这一点）。", "观测 (z_t, s_t) 是在第 t 帧看到的，示教者当时发出的是哪一帧的动作？"),
    "q10": ("固定种子在同一台机器、同一套软件版本下通常可复现（我们在 CPU 上验证了第一次更新的损失与梯度范数完全相同）；跨机器、跨版本、GPU 上某些算子不保证（GPU 上没有验证）。", "“可复现”的前提条件有哪些？"),
}


@exercise(10, "选择题：最容易判断错的地方（填 QUIZ_BC）")
def _():
    """检查第 10 题：选择题：最容易判断错的地方（填 QUIZ_BC），包含既有的边界和反向用例。"""
    quiz = mod.QUIZ_BC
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
    print(f"\n== C{num:02d} {title}")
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
todo = [f"C{n:02d}" for n, s in status.items() if s == "todo"]
fail = [f"C{n:02d}" for n, s in status.items() if s == "fail"]
print(f"\n== 汇总：{n_pass}/{len(status)} 题通过" + (f"；未通过：{' '.join(fail)}" if fail else "") + (f"；尚未做：{' '.join(todo)}" if todo else ""))
raise SystemExit(0 if n_pass == len(status) else 1)
