"""torch_basics.py 的参考答案。请先自己做、自己用检查器检查，做完或卡住很久了再来对照。

对照时别只看"对不对"，试着回答每题说明里的"为什么"。检查这份答案本身：
    bash scripts/run.sh python ~/Job/learning/exercises/check_torch_basics.py --file ~/Job/learning/exercises/torch_basics_answers.py
"""
import numpy as np
import torch
from torchvision.models import resnet18


# ============================================================ A. 调用函数、改网络
def e01_build_plain_resnet18():
    return resnet18(weights=None)               # 带括号才是调用；不带括号拿到的是函数本身


def e02_replace_head(net, num_classes):
    net.fc = torch.nn.Linear(512, num_classes)  # 属性赋值就是替换；512 是原来 fc 的输入维度
    return net


def e03_make_feature_extractor():
    net = resnet18(weights=None)
    net.fc = torch.nn.Identity()                # 什么都不做的层：输出就是 fc 前面的 512 维
    return net


# ============================================================ B. 推理模式、冻结、不记梯度
def e04_freeze(net):
    net.eval()                                  # 就地修改，不需要写 net = net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def e05_count_trainable(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)   # 元素总数，不是张量个数


def e06_forward_without_grad(net, x):
    with torch.no_grad():                       # 块里不记录梯度；出了块自动恢复
        return net(x)


def e07_diff_alone_vs_in_batch(net, x):
    with torch.no_grad():
        in_batch = net(x)[0]                    # 第 0 张，和其他图一起算
        alone = net(x[:1])[0]                   # 第 0 张，单独算（x[:1] 保留批维度）
    return (in_batch - alone).abs().max().item()


# ============================================================ C. 数据类型、维度、广播、缩放
def e08_to_float01(img):
    return img.float() / 255                    # .float() 返回新张量，不改动 img


def e09_hwc_to_nchw(img):
    return img.permute(2, 0, 1).unsqueeze(0)    # (H,W,3) → (3,H,W) → (1,3,H,W)


def e10_normalize_channels(x, mean, std):
    m = torch.tensor(mean, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)   # (3,) → (1,3,1,1)，才会按通道广播
    s = torch.tensor(std, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def e11_resize(x, size):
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
    return [(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]


def e14_apply_in_batches(fn, x, batch_size):
    outs = [fn(x[a:b]) for a, b in e13_batch_ranges(x.shape[0], batch_size)]
    return torch.cat(outs, dim=0)


# ============================================================ E. 帧号与浮点数
def e15_frame_range(t0, length, fps):
    first = round(t0 * fps)     # 49.99999999999999 * 10 = 499.9999999999999：int() 会截成 499，round() 才得到 500
    return first, first + length


# ============================================================ F. 特征比较、转 numpy、存取
def e16_cosine(a, b):
    return ((a @ b) / (a.norm() * b.norm())).item()


def e17_cosine_matrix(f):
    g = f / f.norm(dim=1, keepdim=True)         # 每一行单位化；keepdim=True 让形状 (N,1)，才能和 (N,D) 广播
    return g @ g.T                              # 单位向量的点积就是余弦


def e18_to_numpy_safe(t):
    return t.detach().cpu().numpy().astype(np.float32)


def e19_save_then_load(path, features, frame_index):
    np.savez(path, features=e18_to_numpy_safe(features), frame_index=frame_index)
    z = np.load(path)
    return z["features"], z["frame_index"]
