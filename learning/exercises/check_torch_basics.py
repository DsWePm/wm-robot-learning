"""检查 torch_basics.py 里的练习题，并告诉你没过的原因。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/exercises/check_torch_basics.py          # 检查全部
    bash scripts/run.sh python ~/Job/learning/exercises/check_torch_basics.py 3 5      # 只检查 E03、E05
    bash scripts/run.sh python ~/Job/learning/exercises/check_torch_basics.py --file 别的文件.py   # 检查别的文件（如参考答案）

还没做的题显示"尚未做"，不影响其他题。被检查的题全部通过，退出码为 0。
"""
import argparse
import importlib.util
import math
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch
from torchvision.models import resnet18

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("numbers", nargs="*", type=int, help="只检查这些题号（如 3 5）；不写就检查全部")
ap.add_argument("--file", default=str(HERE / "torch_basics.py"), help="要检查的练习文件，默认是你的 torch_basics.py")
args = ap.parse_args()
FILE = str(Path(args.file).expanduser().resolve())

spec = importlib.util.spec_from_file_location("exercise_module", FILE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

EXERCISES = []                 # (题号, 标题, 检查函数)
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


def close(a, b, tol=1e-5):
    """按指定绝对和相对容差比较结果与参考值。"""
    return a.shape == b.shape and (a.float() - b.float()).abs().max().item() < tol


# ---------------------------------------------------------------- A. 调用函数、改网络
@exercise(1, "调用，不是别名：造一个 ResNet18")
def _():
    """检查第 1 题：调用，不是别名：造一个 ResNet18，包含既有的边界和反向用例。"""
    import inspect
    net = mod.e01_build_plain_resnet18()
    if inspect.isfunction(net):
        check("返回的是网络对象", False, "你返回的是函数本身。resnet18 是造网络的函数，要带括号调用：resnet18(weights=None)")
        return
    check("返回的是 torch.nn.Module", isinstance(net, torch.nn.Module), "应该返回 resnet18(weights=None) 造出的网络")
    check("类型是 ResNet", type(net).__name__ == "ResNet", f"实际是 {type(net).__name__}")
    n = sum(p.numel() for p in net.parameters())
    check("参数总数 11689512（完整的 ResNet18）", n == 11689512, f"实际 {n}")


@exercise(2, "换掉网络的最后一层")
def _():
    """检查第 2 题：换掉网络的最后一层，包含既有的边界和反向用例。"""
    net = resnet18(weights=None).eval()
    net = mod.e02_replace_head(net, 7)
    check("net.fc 是 Linear(512 → 7)", isinstance(net.fc, torch.nn.Linear) and net.fc.in_features == 512 and net.fc.out_features == 7,
          f"实际 net.fc = {net.fc}；要 torch.nn.Linear(512, num_classes)，并且记得 return net")
    with torch.no_grad():
        out = net(torch.zeros(2, 3, 64, 64))
    check("输入 (2,3,64,64) 得到输出 (2,7)", tuple(out.shape) == (2, 7), f"实际 {tuple(out.shape)}")


@exercise(3, "取特征：fc 换成 Identity")
def _():
    """检查第 3 题：取特征：fc 换成 Identity，包含既有的边界和反向用例。"""
    net = mod.e03_make_feature_extractor()
    check("返回的是 torch.nn.Module", isinstance(net, torch.nn.Module), "要返回网络对象（resnet18(weights=None) 之后改过 fc 的那个）")
    check("net.fc 是 Identity", isinstance(net.fc, torch.nn.Identity), "net.fc = torch.nn.Identity()")
    net.eval()
    with torch.no_grad():
        out = net(torch.zeros(2, 3, 64, 64))
    check("输入 (2,3,64,64) 得到输出 (2,512)", tuple(out.shape) == (2, 512), f"实际 {tuple(out.shape)}")


# ---------------------------------------------------------------- B. 推理模式、冻结、不记梯度
@exercise(4, "冻结：eval + 参数不可训练")
def _():
    """检查第 4 题：冻结：eval + 参数不可训练，包含既有的边界和反向用例。"""
    net = resnet18(weights=None)
    ret = mod.e04_freeze(net)
    check("返回的是传入的那个网络", ret is net, "最后要 return net")
    check("整个网络处于推理模式（net.training 为 False）", not net.training, "忘了 net.eval()")
    check("子层也处于推理模式（bn1.training 为 False）", not net.bn1.training, "net.eval() 会递归地作用到所有子层，如果这里是 True，说明没调用 eval()")
    n = sum(p.requires_grad for p in net.parameters())
    check("所有参数 requires_grad 都是 False", n == 0, f"还有 {n} 个参数张量可训练：for p in net.parameters(): p.requires_grad_(False)")


@exercise(5, "数可训练参数的个数")
def _():
    """检查第 5 题：数可训练参数的个数，包含既有的边界和反向用例。"""
    net = resnet18(weights=None)
    n = mod.e05_count_trainable(net)
    check("刚造好的 resnet18 有 11689512 个", n == 11689512, f"得到 {n}。要加的是每个参数张量的元素个数 p.numel()，不是张量的个数")
    for p in net.parameters():
        p.requires_grad_(False)
    n = mod.e05_count_trainable(net)
    check("全部冻结后是 0", n == 0, f"得到 {n}。只数 p.requires_grad 为 True 的")
    for p in net.fc.parameters():
        p.requires_grad_(True)
    n = mod.e05_count_trainable(net)
    check("只放开 fc 层：512×1000 + 1000 = 513000", n == 513000, f"得到 {n}")


@exercise(6, "不记梯度地前向")
def _():
    """检查第 6 题：不记梯度地前向，包含既有的边界和反向用例。"""
    net = resnet18(weights=None).eval()                       # 参数是可训练的，所以不关梯度的话输出会带梯度
    x = torch.randn(2, 3, 64, 64)
    out = mod.e06_forward_without_grad(net, x)
    check("返回值不带梯度（requires_grad 为 False）", not out.requires_grad, "没有关掉梯度记录：把 net(x) 放进 with torch.no_grad(): 里")
    with torch.no_grad():
        ref = net(x)
    check("数值与正常前向一致", close(out, ref, 1e-5), "返回值应该就是 net(x)")
    check("函数结束后梯度记录已恢复（torch.is_grad_enabled() 为 True）", torch.is_grad_enabled(),
          "不要用 torch.set_grad_enabled(False) 之类全局关闭；用 with torch.no_grad(): 它会自动恢复")


@exercise(7, "BatchNorm 为什么依赖批")
def _():
    """检查第 7 题：BatchNorm 为什么依赖批，包含既有的边界和反向用例。"""
    torch.manual_seed(0)
    x = torch.randn(4, 3, 64, 64)
    net_eval = resnet18(weights=None).eval()
    d = mod.e07_diff_alone_vs_in_batch(net_eval, x)
    check("返回的是 Python 浮点数", isinstance(d, float), f"实际类型 {type(d).__name__}；末尾加 .item()")
    check("推理模式下，整批算与单独算几乎相同（差 < 1e-4）", isinstance(d, float) and d < 1e-4, f"差 {d}。推理模式下应与批无关；检查是不是取错了第 0 张或没保留批维度（x[:1]）")
    net_train = resnet18(weights=None).train()
    d2 = mod.e07_diff_alone_vs_in_batch(net_train, x)
    check("训练模式下，整批算与单独算明显不同（差 > 1e-3）", isinstance(d2, float) and d2 > 1e-3,
          f"差 {d2}。训练模式的 BatchNorm 用当前批的平均值，所以应该有明显差别；如果这里很小，检查是不是两次算的是同一个东西")
    print(f"  （信息）你的函数算出：推理模式差 {d:.2e}，训练模式差 {d2:.2e}。这个对比就是 build_visual_encoder 里必须 eval() 的理由")


# ---------------------------------------------------------------- C. 数据类型、维度、广播、缩放
@exercise(8, "整数图变小数图")
def _():
    """检查第 8 题：整数图变小数图，包含既有的边界和反向用例。"""
    img = torch.randint(0, 256, (2, 3, 4, 4), dtype=torch.uint8)
    keep = img.clone()
    out = mod.e08_to_float01(img)
    check("类型是 float32", out.dtype == torch.float32, f"实际 {out.dtype}；先 .float()")
    check("数值等于 原值/255，范围 0..1", close(out, keep.float() / 255, 1e-6), "别忘了除以 255")
    check("没有改动输入（img 仍是 uint8 且数值不变）", img.dtype == torch.uint8 and torch.equal(img, keep), "不要原地修改 img")
    edge = mod.e08_to_float01(torch.tensor([0, 255], dtype=torch.uint8))
    check("0 → 0.0，255 → 1.0", edge.tolist() == [0.0, 1.0], f"实际 {edge.tolist()}")


@exercise(9, "维度换位 HWC → NCHW")
def _():
    """检查第 9 题：维度换位 HWC → NCHW，包含既有的边界和反向用例。"""
    img = torch.randint(0, 256, (4, 5, 3), dtype=torch.uint8)
    out = mod.e09_hwc_to_nchw(img)
    check("形状 (1,3,4,5)", tuple(out.shape) == (1, 3, 4, 5), f"实际 {tuple(out.shape)}；permute(2,0,1) 之后还要 unsqueeze(0)")
    ok = all(out[0, c, h, w] == img[h, w, c] for c in range(3) for h in range(4) for w in range(5)) if tuple(out.shape) == (1, 3, 4, 5) else False
    check("out[0,c,h,w] == img[h,w,c]（每个位置的数值都对得上）", ok, "permute 的参数是'新的第 i 维取自旧的第几维'：新通道维取自旧的第 2 维，所以最前面是 2")
    check("类型保持不变（仍是 uint8）", out.dtype == img.dtype, "这题只换位置，不改类型")


@exercise(10, "逐通道归一化与广播")
def _():
    """检查第 10 题：逐通道归一化与广播，包含既有的边界和反向用例。"""
    torch.manual_seed(1)
    x = torch.randn(2, 3, 3, 3)                              # 注意：宽度恰好是 3，专门用来抓"没有变形成 (1,3,1,1)"的错误
    keep = x.clone()
    mean, std = (0.1, 0.5, 0.9), (0.2, 0.3, 0.4)
    ref = torch.stack([(x[:, c] - mean[c]) / std[c] for c in range(3)], dim=1)
    out = mod.e10_normalize_channels(x, mean, std)
    check("形状不变 (2,3,3,3)", tuple(out.shape) == (2, 3, 3, 3), f"实际 {tuple(out.shape)}")
    check("每个通道用各自的均值和标准差", close(out, ref, 1e-5),
          "多半是 mean/std 没变形成 (1,3,1,1)：形状 (3,) 会和最后一维（宽度，这里恰好也是 3）对齐，没报错但算错了。用 .view(1, 3, 1, 1)")
    check("没有改动输入 x", torch.equal(x, keep), "不要用 x -= ... 这类原地操作")


@exercise(11, "缩放")
def _():
    """检查第 11 题：缩放，包含既有的边界和反向用例。"""
    torch.manual_seed(2)
    x = torch.rand(2, 3, 32, 32)
    out = mod.e11_resize(x, 8)
    check("形状 (2,3,8,8)", tuple(out.shape) == (2, 3, 8, 8), f"实际 {tuple(out.shape)}")
    ref = torch.nn.functional.interpolate(x, size=(8, 8), mode="bilinear", align_corners=False, antialias=True)
    check("参数为 bilinear、align_corners=False、antialias=True", close(out, ref, 1e-6), "检查 mode、align_corners、antialias 三个参数")
    c = mod.e11_resize(torch.full((1, 3, 16, 16), 0.5), 4)
    check("全是 0.5 的图缩放后仍全是 0.5", (c - 0.5).abs().max().item() < 1e-6, "缩放不应该改变纯色图的颜色")


@exercise(12, "广播选择题（不用写代码，填 QUIZ_BROADCAST）")
def _():
    """检查第 12 题：广播选择题（不用写代码，填 QUIZ_BROADCAST），包含既有的边界和反向用例。"""
    why = {
        "q1": "(1,3,1,1) 里的 1 被拉长到 4、8、8，3 与 3 相等 → (4,3,8,8)",
        "q2": "(3,) 从最后一维对齐：3 对 8，不相等也不是 1 → 报错",
        "q3": "(3,) 对齐的是最后一维（宽度，恰好也是 3）→ 能算，形状不变；但含义是错的：不是'按通道'",
        "q4": "(4,1) 的 1 拉长到 5，(1,5) 的 1 拉长到 4 → (4,5)",
        "q5": "(512,) 前面补 1 → (1,512)，拉长到 (10,512)",
        "q6": "(10,) 对齐最后一维：10 对 512 → 报错",
        "q7": "(10,1) 的 1 拉长到 512 → (10,512)",
    }
    quiz = mod.QUIZ_BROADCAST
    if all(v[2] is None for v in quiz.values()):
        raise NotImplementedError
    for key, (a, b, ans) in quiz.items():
        try:
            truth = tuple(torch.broadcast_shapes(a, b))
        except RuntimeError:
            truth = "error"
        if ans is None:
            check(f"{key}: {a} 和 {b}", False, "还没有填答案")
            continue
        got = tuple(ans) if isinstance(ans, (list, tuple)) else ans
        check(f"{key}: {a} 和 {b}", got == truth, f"你的答案 {ans}。正确思路：{why.get(key, '')}")


# ---------------------------------------------------------------- D. 分批处理
@exercise(13, "分批的起止下标")
def _():
    """检查第 13 题：分批的起止下标，包含既有的边界和反向用例。"""
    cases = [((10, 4), [(0, 4), (4, 8), (8, 10)]), ((8, 4), [(0, 4), (4, 8)]), ((3, 10), [(0, 3)]), ((0, 4), []), ((5, 1), [(i, i + 1) for i in range(5)])]
    for (n, bs), want in cases:
        got = [tuple(p) for p in mod.e13_batch_ranges(n, bs)]
        check(f"n={n}, batch_size={bs} → {want}", got == want, f"实际 {got}；起点用 range(0, n, batch_size)，止点要用 min(起点+batch_size, n) 防止越界")


@exercise(14, "分批处理再拼回去")
def _():
    """检查第 14 题：分批处理再拼回去，包含既有的边界和反向用例。"""
    calls = []

    def fn(t):
        """记录检查器收到的批量输入，验证分批调用方式。"""
        calls.append(t.shape[0])
        return t * 2 + 1

    x = torch.arange(50, dtype=torch.float32).view(10, 5)
    want = x * 2 + 1
    bad_value, bad_calls = [], []
    for bs in (1, 3, 4, 10, 64):
        calls.clear()
        out = mod.e14_apply_in_batches(fn, x, bs)
        if not (isinstance(out, torch.Tensor) and out.shape == want.shape and torch.equal(out, want)):
            bad_value.append(bs)
        if len(calls) != math.ceil(10 / bs) or max(calls, default=0) > bs:
            bad_calls.append((bs, list(calls)))
    check("各种批大小下，结果与一次性处理完全相同（含顺序）", not bad_value, f"这些批大小出错：{bad_value}。常见原因：丢了最后不满的一批、没在第 0 维拼接、顺序乱了")
    check("每批不超过 batch_size，fn 的调用次数 = ceil(10/批大小)", not bad_calls, f"(批大小, 每次交给 fn 的个数) 实际是 {bad_calls}")


# ---------------------------------------------------------------- E. 帧号与浮点数
@exercise(15, "浮点数与帧号")
def _():
    """检查第 15 题：浮点数与帧号，包含既有的边界和反向用例。"""
    cases = [((607.9, 84, 10), (6079, 6163)), ((49.99999999999999, 135, 10), (500, 635)),
             ((335.90000000000003, 100, 10), (3359, 3459)), ((0.0, 10, 10), (0, 10)), ((757.6999999999999, 120, 10), (7577, 7697))]
    for (t0, n, fps), want in cases:
        got = mod.e15_frame_range(t0, n, fps)
        types_ok = isinstance(got, tuple) and len(got) == 2 and all(isinstance(v, int) for v in got)
        check(f"t0={t0!r}, length={n}, fps={fps} → {want}", types_ok and got == want,
              f"实际 {got!r}。int(t0*fps) 会把 499.9999999999999 截成 499（差一帧）；应该四舍五入 round(t0*fps)，并保证结果是整数")


# ---------------------------------------------------------------- F. 特征比较、转 numpy、存取
@exercise(16, "余弦相似度")
def _():
    """检查第 16 题：余弦相似度，包含既有的边界和反向用例。"""
    one = lambda v: torch.tensor(v, dtype=torch.float32)
    for a, b, want in [([1, 0], [2, 0], 1.0), ([1, 0], [0, 3], 0.0), ([1, 0], [-1, 0], -1.0), ([3, 4], [4, 3], 24 / 25)]:
        got = mod.e16_cosine(one(a), one(b))
        check(f"{a} 与 {b} → {want}", isinstance(got, float) and abs(got - want) < 1e-6,
              f"实际 {got!r}（类型 {type(got).__name__}）。点积 ÷ (长度×长度)，最后 .item()")
    torch.manual_seed(3)
    a, b = torch.randn(512), torch.randn(512)
    ref = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    got = mod.e16_cosine(a, b)
    check("随机 512 维向量，与 torch 自带结果一致（误差 < 1e-5）", isinstance(got, float) and abs(got - ref) < 1e-5, f"实际 {got}，应为 {ref}")


@exercise(17, "两两余弦相似度")
def _():
    """检查第 17 题：两两余弦相似度，包含既有的边界和反向用例。"""
    torch.manual_seed(4)
    f = torch.randn(6, 16)
    m = mod.e17_cosine_matrix(f)
    check("形状 (6,6)", tuple(m.shape) == (6, 6), f"实际 {tuple(m.shape)}")
    ref = torch.nn.functional.cosine_similarity(f.unsqueeze(1), f.unsqueeze(0), dim=2)
    check("每个元素与逐对计算的结果一致", close(m, ref, 1e-5),
          "先把每一行除以它的长度 f / f.norm(dim=1, keepdim=True)，再 g @ g.T；norm 的 dim 要选对（按行）")
    check("对角线都是 1，矩阵对称", (m.diagonal() - 1).abs().max().item() < 1e-5 and close(m, m.T, 1e-5), "自己和自己的相似度应该是 1")


@exercise(18, "张量转 numpy")
def _():
    """检查第 18 题：张量转 numpy，包含既有的边界和反向用例。"""
    t = torch.randn(3, 4, requires_grad=True) * 2           # 带梯度
    out = mod.e18_to_numpy_safe(t)
    check("返回 numpy 数组，类型 float32", isinstance(out, np.ndarray) and out.dtype == np.float32, f"实际 {type(out).__name__}，{getattr(out, 'dtype', None)}")
    check("数值与原张量相同", np.allclose(out, t.detach().numpy()), "")
    t64 = torch.randn(3, 4, dtype=torch.float64)
    out64 = mod.e18_to_numpy_safe(t64)
    check("float64 输入也得到 float32", isinstance(out64, np.ndarray) and out64.dtype == np.float32, "最后 .astype(np.float32)")
    if torch.cuda.is_available():
        g = torch.randn(3, 4, device="cuda", requires_grad=True) * 2
        og = mod.e18_to_numpy_safe(g)
        check("GPU 上带梯度的张量也能转", isinstance(og, np.ndarray) and np.allclose(og, g.detach().cpu().numpy()), "顺序：.detach() → .cpu() → .numpy()")


@exercise(19, "存取 npz")
def _():
    """检查第 19 题：存取 npz，包含既有的边界和反向用例。"""
    torch.manual_seed(5)
    feats = torch.randn(6, 512)
    idx = np.arange(6)
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "demo.npz")
        f2, i2 = mod.e19_save_then_load(path, feats, idx)
        check("文件已经写出（path 存在）", Path(path).exists(), "np.savez(path, ...) 要真的存到 path")
        check("读回的 features 与原来相同，是 float32 numpy", isinstance(f2, np.ndarray) and f2.dtype == np.float32 and np.allclose(f2, feats.numpy()), f"实际 {type(f2).__name__}")
        check("读回的 frame_index 与原来相同", isinstance(i2, np.ndarray) and np.array_equal(i2, idx), f"实际 {i2!r}")
        z = np.load(path)
        check("文件里的键名是 features 和 frame_index", sorted(z.files) == ["features", "frame_index"], f"实际键名 {sorted(z.files)}；np.savez(path, features=..., frame_index=...)")


# ---------------------------------------------------------------- 运行
status = {}
for num, title, fn in EXERCISES:
    if args.numbers and num not in args.numbers:
        continue
    print(f"\n== E{num:02d} {title}")
    current["ok"] = True
    try:
        fn()
        status[num] = "pass" if current["ok"] else "fail"
    except NotImplementedError:
        status[num] = "todo"
        print("  [----] 尚未做（还是 NotImplementedError / 还没填答案）")
    except Exception as e:                                    # 你的代码报错：指出在你文件的哪一行
        status[num] = "fail"
        print(f"  [FAIL] 运行时出错：{type(e).__name__}: {e}")
        frames = [f for f in traceback.extract_tb(e.__traceback__) if Path(f.filename).resolve() == Path(FILE)]
        if frames:
            print(f"          出错位置：{Path(FILE).name} 第 {frames[-1].lineno} 行  {frames[-1].line}")

n_pass = sum(s == "pass" for s in status.values())
todo = [f"E{n:02d}" for n, s in status.items() if s == "todo"]
fail = [f"E{n:02d}" for n, s in status.items() if s == "fail"]
print(f"\n== 汇总：{n_pass}/{len(status)} 题通过" + (f"；未通过：{' '.join(fail)}" if fail else "") + (f"；尚未做：{' '.join(todo)}" if todo else ""))
raise SystemExit(0 if n_pass == len(status) else 1)
