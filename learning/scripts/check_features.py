"""验证冻结视觉编码器、图像预处理、分批编码及真实特征缓存的一致性。

bash scripts/run.sh python /home/denni/Job/learning/scripts/check_features.py
还没写的函数会显示"尚未实现"，不影响其他检查。全部通过退出码为 0。"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.environ.get("ENCODE_MODULE_DIR", "/home/denni/Job/learning/src"))
import encode_features as ef

results = []


def check(name, ok, hint=""):
    """检查给定条件并记录结果；失败时保留诊断提示。"""
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f"\n        提示：{hint}"))


def section(title, fn):
    """执行一个编码检查分组，记录通过、未实现或异常并继续其他分组。"""
    print(f"\n== {title}")
    try:
        fn()
    except NotImplementedError:
        results.append(False)
        print("[----] 尚未实现（NotImplementedError），请先完成这个函数")
    except Exception as e:  # 你的代码报错时，显示出来
        results.append(False)
        print(f"[FAIL] 运行时出错：{type(e).__name__}: {e}")


mean = torch.tensor(ef.IMAGENET_MEAN).view(1, 3, 1, 1)
std = torch.tensor(ef.IMAGENET_STD).view(1, 3, 1, 1)
rng = np.random.default_rng(0)
random_frames = torch.from_numpy(rng.integers(0, 256, (12, 3, 256, 256), dtype=np.uint8))
state = {}


def t_encoder():
    """检查视觉编码器的输出形状、权重冻结及评估模式。"""
    net = ef.build_visual_encoder()
    state["net"] = net
    check("返回的是一个 torch.nn.Module", isinstance(net, torch.nn.Module))
    check("处于推理模式（net.eval()）", not net.training, "忘了调用 net.eval()：BatchNorm 层会用批内统计，同一张图在不同批里特征不同")
    n_train = sum(p.requires_grad for p in net.parameters())
    check("所有参数都已冻结（requires_grad 全为 False）", n_train == 0, f"还有 {n_train} 个参数张量可训练：对每个参数调用 p.requires_grad_(False)")
    check("最后的全连接层已换成 Identity", isinstance(net.fc, torch.nn.Identity), "net.fc = torch.nn.Identity()，这样输出才是 512 维特征而不是 1000 类")
    with torch.no_grad():
        out = net(torch.zeros(2, 3, 128, 128))
    check("输入 (2,3,128,128) 得到输出 (2,512)", tuple(out.shape) == (2, ef.FEATURE_DIM), f"实际输出形状 {tuple(out.shape)}")
    ckpt = torch.load(Path(os.environ["TORCH_HOME"]) / "hub/checkpoints/resnet18-f37072fd.pth", map_location="cpu")
    check("加载的是官方预训练权重（与下载的权重文件逐元素相同）", torch.equal(net.conv1.weight, ckpt["conv1.weight"]),
          "创建 resnet18 时要传 weights=ResNet18_Weights.IMAGENET1K_V1，不传就是随机初始化")


def t_preprocess():
    """检查图像尺寸变换、数值类型和通道标准化。"""
    x = torch.zeros(2, 3, 40, 60, dtype=torch.uint8)
    x[0] = 255
    orig = x.clone()
    y = ef.preprocess(x, 32)
    check("输出形状 (N,3,size,size)、类型 float32", tuple(y.shape) == (2, 3, 32, 32) and y.dtype == torch.float32, f"实际 {tuple(y.shape)} {y.dtype}")
    check("全白图（255）→ (1-均值)/标准差；全黑图（0）→ -均值/标准差", torch.allclose(y[0], ((1 - mean) / std).expand(1, 3, 32, 32)[0], atol=1e-4)
          and torch.allclose(y[1], ((0 - mean) / std).expand(1, 3, 32, 32)[0], atol=1e-4), "检查是否除以了 255、是否用了 (x-mean)/std、mean/std 是否变形成 (1,3,1,1)")
    z = torch.zeros(1, 3, 40, 60, dtype=torch.uint8)
    z[:, 0] = 255                                  # 只有 R 通道是 255
    w = ef.preprocess(z, 32)
    exp = torch.stack([(1 - mean[0, 0]) / std[0, 0], -mean[0, 1] / std[0, 1], -mean[0, 2] / std[0, 2]]).view(1, 3, 1, 1)
    check("通道顺序正确（R、G、B 分别用各自的均值和标准差）", torch.allclose(w, exp.expand(1, 3, 32, 32), atol=1e-4), "mean/std 要按通道对应，不能写成一个数")
    check("没有原地修改输入", torch.equal(x, orig), "不要用 x /= 255 这类原地操作改动传入的张量")


def t_encode():
    """检查分批编码是否保持顺序、梯度关闭及批量大小约定。"""
    net = state.get("net") or ef.build_visual_encoder()
    seen = []
    hook = net.register_forward_pre_hook(lambda m, i: seen.append(torch.is_grad_enabled()))   # 记录网络前向时是否开着梯度
    f12 = ef.encode_frames(net, random_frames, 128, 12, "cpu")
    hook.remove()
    check("编码时关闭了梯度记录（在 with torch.no_grad(): 里调用网络）", len(seen) > 0 and not any(seen),
          "把 encoder(...) 放进 with torch.no_grad(): 里；参数冻结时结果不会变，但开着梯度会多占显存和时间")
    check("输出 (N,512)、float32、在 CPU 上、不带梯度", tuple(f12.shape) == (12, 512) and f12.dtype == torch.float32 and f12.device.type == "cpu" and not f12.requires_grad,
          f"实际 {tuple(f12.shape)} {f12.dtype} {f12.device} requires_grad={f12.requires_grad}；记得 with torch.no_grad() 并 .cpu()")
    f5, f1 = ef.encode_frames(net, random_frames, 128, 5, "cpu"), ef.encode_frames(net, random_frames, 128, 1, "cpu")
    d = max((f12 - f5).abs().max().item(), (f12 - f1).abs().max().item())
    check("批大小不同，结果相同（批 12 / 5 / 1，最大差 < 1e-4）", d < 1e-4, f"最大差 {d:.2e}：多半是没有 eval()，BatchNorm 在用批内统计")
    again = ef.encode_frames(net, random_frames, 128, 12, "cpu")
    check("同一批帧重复编码，结果完全一致（最大差 < 1e-6）", (f12 - again).abs().max().item() < 1e-6)
    rev = ef.encode_frames(net, random_frames.flip(0), 128, 5, "cpu").flip(0)
    check("顺序保持：把输入帧倒过来再倒回结果，应与原结果一致", (f12 - rev).abs().max().item() < 1e-4, "拼接批次时顺序不能乱")
    check("不同的帧得到不同的特征", (f12[0] - f12[1]).abs().max().item() > 1e-3)
    check("调用之后编码器仍是推理模式且参数仍冻结", (not net.training) and not any(p.requires_grad for p in net.parameters()))
    if torch.cuda.is_available():
        g = ef.encode_frames(net, random_frames, 128, 4, "cuda")
        dd = (g - f12).abs().max().item()
        check("GPU 与 CPU 结果一致（最大差 < 1e-3）", g.device.type == "cpu" and dd < 1e-3, f"最大差 {dd:.2e}；GPU 结果要 .cpu() 后再收集")


def t_real():
    """用真实示教帧核对缓存的帧数、特征维度与编码一致性。"""
    net = state.get("net") or ef.build_visual_encoder()
    frames = ef.decode_episode(1272, "image")
    check("读出 episode 1272：84 帧，(84,3,256,256) uint8", tuple(frames.shape) == (84, 3, 256, 256) and frames.dtype == torch.uint8)
    a, b = ef.decode_episode(1282, "image"), ef.decode_episode(1283, "image")   # 1283 的元数据起点是 49.99999999999999，按时间取会多一帧
    check("起点有浮点误差的 episode 1283 解出 135 帧，且第 0 帧不是上一个 episode 的最后一帧",
          b.shape[0] == 135 and not torch.equal(b[0], a[-1]), f"解出 {b.shape[0]} 帧；应按帧号取，不能按时间区间取")
    with tempfile.TemporaryDirectory() as d:
        r = ef.cache_episode(1272, "image", net, 128, 32, "cpu", d)
        z = np.load(Path(d) / "image_ep1272.npz")
        check("缓存的特征数 = episode 帧数，帧号为 0..83", z["features"].shape == (84, 512) and (z["frame_index"] == np.arange(84)).all() and np.isfinite(z["features"]).all())
        check("缓存只追加不覆盖：再次缓存同一个 episode 返回 None", ef.cache_episode(1272, "image", net, 128, 32, "cpu", d) is None)
        f = z["features"]
        cos = float(f[0] @ f[-1] / (np.linalg.norm(f[0]) * np.linalg.norm(f[-1])))
        check("首尾帧特征有区别（余弦相似度 < 0.999）", cos < 0.999, f"余弦相似度 {cos:.4f}")
        print(f"   （信息）{r['ms_per_frame']:.1f} ms/帧 on CPU")


section("1. build_visual_encoder", t_encoder)
section("2. preprocess", t_preprocess)
section("3. encode_frames", t_encode)
section("4. 真实数据：读取、缓存、帧号对应", t_real)
n_fail = results.count(False)
print(f"\n== 汇总：{len(results) - n_fail}/{len(results)} 项通过，{n_fail} 项未通过")
sys.exit(1 if n_fail else 0)
