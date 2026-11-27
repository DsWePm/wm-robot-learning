"""torch_basics.py 的参考答案。请先自己做、自己用检查器检查，做完或卡住很久了再来对照。

对照时别只看"对不对"，试着回答每题说明里的"为什么"。检查这份答案本身：
    bash scripts/run.sh python ~/Job/learning/exercises/check_torch_basics.py --file ~/Job/learning/exercises/torch_basics_answers.py
"""
import numpy as np
import torch
from torchvision.models import resnet18


# ============================================================ A. 调用函数、改网络
def e01_build_plain_resnet18():
    """参考实现：返回一个随机初始化的 ResNet18 网络对象（不加载预训练权重，所以不需要联网）。"""
    return resnet18(weights=None)               # 带括号才是调用；不带括号拿到的是函数本身


def e02_replace_head(net, num_classes):
    """参考实现：把 ResNet 的最后一层 net.fc 换成 Linear(512 → num_classes)，返回 net。"""
    net.fc = torch.nn.Linear(512, num_classes)  # 属性赋值就是替换；512 是原来 fc 的输入维度
    return net


def e03_make_feature_extractor():
    """参考实现：返回一个"输入图像、输出 512 维特征"的 ResNet18（随机初始化，不加载预训练权重）。"""
    net = resnet18(weights=None)
    net.fc = torch.nn.Identity()                # 什么都不做的层：输出就是 fc 前面的 512 维
    return net


# ============================================================ B. 推理模式、冻结、不记梯度
def e04_freeze(net):
    """参考实现：把 net 变成"推理模式 + 全部参数冻结"，返回 net。"""
    net.eval()                                  # 就地修改，不需要写 net = net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def e05_count_trainable(net):
    """参考实现：返回 net 里"可训练参数"的个数：把每个可训练参数张量的元素个数加起来（不是张量的个数）。"""
    return sum(p.numel() for p in net.parameters() if p.requires_grad)   # 元素总数，不是张量个数


def e06_forward_without_grad(net, x):
    """参考实现：返回 net(x)，但前向过程中不记录梯度（返回值的 requires_grad 为 False）。"""
    with torch.no_grad():                       # 块里不记录梯度；出了块自动恢复
        return net(x)


def e07_diff_alone_vs_in_batch(net, x):
    """参考实现：x 形状 (N,3,H,W)。返回一个 Python 浮点数：
    "第 0 张图在整批里一起算出的输出"与"第 0 张图单独算出的输出"之间的最大绝对差。（不记梯度）"""
    with torch.no_grad():
        in_batch = net(x)[0]                    # 第 0 张，和其他图一起算
        alone = net(x[:1])[0]                   # 第 0 张，单独算（x[:1] 保留批维度）
    return (in_batch - alone).abs().max().item()


# ============================================================ C. 数据类型、维度、广播、缩放
def e08_to_float01(img):
    """参考实现：img 是 uint8 张量，取值 0..255。返回 float32 张量，取值 0..1，形状不变；不要改动 img 本身。"""
    return img.float() / 255                    # .float() 返回新张量，不改动 img


def e09_hwc_to_nchw(img):
    """参考实现：img 形状 (H,W,3)（numpy、PIL 习惯的"高、宽、通道"）。
    返回形状 (1,3,H,W) 的张量（PyTorch 习惯的"批、通道、高、宽"），数值不变。"""
    return img.permute(2, 0, 1).unsqueeze(0)    # (H,W,3) → (3,H,W) → (1,3,H,W)


def e10_normalize_channels(x, mean, std):
    """参考实现：x 是形状 (N,3,H,W) 的 float32 张量；mean、std 各是 3 个数的元组（R、G、B 各一个）。
    返回 (x - mean) / std：R 通道用 mean[0] 和 std[0]，G 通道用 [1]，B 通道用 [2]。不要改动 x。"""
    m = torch.tensor(mean, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)   # (3,) → (1,3,1,1)，才会按通道广播
    s = torch.tensor(std, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def e11_resize(x, size):
    """参考实现：x 是形状 (N,3,H,W) 的 float32 张量。返回形状 (N,3,size,size) 的张量。"""
    return torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)


# 广播选择题答案：从最后一维往前对齐，相等或有一个是 1 才行
QUIZ_BROADCAST = {
    "q1": ((4, 3, 8, 8), (1, 3, 1, 1), (4, 3, 8, 8)),
    "q2": ((4, 3, 8, 8), (3,), "error"),            # 3 要和最后一维 8 对齐，不相等也不是 1
    "q3": ((4, 3, 3, 3), (3,), (4, 3, 3, 3)),       # 能算，但 3 对齐的是宽度而不是通道：悄悄算错的典型
    "q4": ((4, 1), (1, 5), (4, 5)),
    "q5": ((512,), (10, 512), (10, 512)),
    "q6": ((10, 512), (10,), "error"),              # 10 要和最后一维 512 对齐
    "q7": ((10, 512), (10, 1), (10, 512)),
}


# ============================================================ D. 分批处理
def e13_batch_ranges(n, batch_size):
    """参考实现：把 0..n-1 每 batch_size 个切成一批，返回 [(起, 止), ...]（左闭右开，最后一批可以不满）。"""
    return [(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]


def e14_apply_in_batches(fn, x, batch_size):
    """参考实现：x 形状 (N, ...)。沿第 0 维每次切出 batch_size 个交给 fn 处理，
    再把各批结果在第 0 维拼回去，顺序不变，返回拼好的张量。"""
    outs = [fn(x[a:b]) for a, b in e13_batch_ranges(x.shape[0], batch_size)]
    return torch.cat(outs, dim=0)


# ============================================================ E. 帧号与浮点数
def e15_frame_range(t0, length, fps):
    """参考实现：一个 episode 在整段视频里从时间 t0（秒）开始，共 length 帧，视频帧率为 fps。
    返回 (first, stop)：两个整数，first 是它第一帧在视频里的帧号，stop = first + length（左闭右开）。"""
    first = round(t0 * fps)     # 49.99999999999999 * 10 = 499.9999999999999：int() 会截成 499，round() 才得到 500
    return first, first + length


# ============================================================ F. 特征比较、转 numpy、存取
def e16_cosine(a, b):
    """参考实现：a、b 是两个等长的一维 float 张量（特征向量）。
    返回它们的余弦相似度（Python 浮点数）：点积 ÷ (a 的长度 × b 的长度)。"""
    return ((a @ b) / (a.norm() * b.norm())).item()


def e17_cosine_matrix(f):
    """参考实现：f 形状 (N,D)，每一行是一个特征向量。
    返回 (N,N) 矩阵 M，M[i][j] 是第 i 行与第 j 行的余弦相似度。"""
    g = f / f.norm(dim=1, keepdim=True)         # 每一行单位化；keepdim=True 让形状 (N,1)，才能和 (N,D) 广播
    return g @ g.T                              # 单位向量的点积就是余弦


def e18_to_numpy_safe(t):
    """参考实现：t 是 PyTorch 张量，可能带梯度（requires_grad=True），也可能在 GPU 上。
    返回数值相同的 float32 numpy 数组（在 CPU 上）。"""
    return t.detach().cpu().numpy().astype(np.float32)


def e19_save_then_load(path, features, frame_index):
    """参考实现：把 features（形状 (L,512) 的 float32 张量）和 frame_index（形状 (L,) 的整数 numpy 数组）
    用 np.savez 存到 path，再用 np.load 读回来，返回 (读回的 features, 读回的 frame_index)，都是 numpy 数组。"""
    np.savez(path, features=e18_to_numpy_safe(features), frame_index=frame_index)
    z = np.load(path)
    return z["features"], z["frame_index"]
