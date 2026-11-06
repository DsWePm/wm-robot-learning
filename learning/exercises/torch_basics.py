"""d2-h5 配套练习：把"提取特征"这条流程里用到的 PyTorch / torchvision / NumPy 基本功拆成 19 道小题，每题只练一个点。

先读笔记：notes/d2-h5-features.md（知识点、实现思路、容易出错的地方、面试问答）。读完再做题，效果最好。

怎么做
  1. 从 E01 开始往下做。把函数里的 `raise NotImplementedError` 删掉，换成你的实现。
     每题的"背景、例子、提示"都写在函数的说明文字里，先读懂再动手。
  2. 每做完一题就检查一次，不用等全部做完（在 VS Code 的 WSL 终端里）：
         cd ~/Job/wm-robot-lab
         bash scripts/run.sh python ~/Job/learning/exercises/check_torch_basics.py        # 检查全部，没做的显示"尚未做"
         bash scripts/run.sh python ~/Job/learning/exercises/check_torch_basics.py 3 5    # 只检查 E03 和 E05
     检查器会告诉你哪一项没过，以及往哪个方向改。
  3. 实在做不出，先把提示再读一遍、自己在终端里试几行；还是不行再看 torch_basics_answers.py。
     先自己做完，再对照答案，学到的最多。
  4. 想自己试几行代码时，用 `bash scripts/run.sh python`（进入交互式 Python），或者写个临时 .py 文件运行。

这些题分别在练什么（括号里是它在流程里的位置）
  E01-E03  调用函数 vs 函数本身；给网络换最后一层            （build_visual_encoder 的第 1-2 步）
  E04-E07  eval、冻结参数、不记梯度、BatchNorm 为什么依赖批    （build_visual_encoder 的第 3-4 步、encode_frames）
  E08-E12  数据类型、维度顺序、广播、缩放                      （preprocess）
  E13-E14  分批处理再拼回去                                    （encode_frames）
  E15      帧号与浮点数（这次真踩到的坑）                      （decode_episode）
  E16-E19  余弦相似度、张量转 numpy、存取 npz                  （检查器、cache_episode、之后的基线）
"""
import numpy as np
import torch


# ============================================================ A. 调用函数、改网络
def e01_build_plain_resnet18():
    """【E01 调用，不是别名】返回一个随机初始化的 ResNet18 网络对象（不加载预训练权重，所以不需要联网）。

    背景：`resnet18` 是一个函数（造网络的工厂）。`x = resnet18` 只是给这个函数起了个别名，手里并没有网络；
          `x = resnet18(...)` 带括号才是"调用"，才会真的造出网络。
    例子：net = e01_build_plain_resnet18()，type(net).__name__ 应该是 'ResNet'。
    提示：from torchvision.models import resnet18；调用时传关键字参数 weights=None（None 表示"不要预训练权重"）。
    """
    raise NotImplementedError


def e02_replace_head(net, num_classes):
    """【E02 换掉网络的最后一层】把 ResNet 的最后一层 net.fc 换成 Linear(512 → num_classes)，返回 net。

    背景：net.fc 是网络对象的一个"属性"，给它赋一个新的层，就完成了替换。
    例子：net = resnet18(weights=None); net = e02_replace_head(net, 7)，输入 (2,3,64,64) 得到输出 (2,7)。
    提示：torch.nn.Linear(输入维度, 输出维度)。512 这个数从哪来？在终端里 print(net.fc) 看一眼。
    """
    raise NotImplementedError


def e03_make_feature_extractor():
    """【E03 取特征】返回一个"输入图像、输出 512 维特征"的 ResNet18（随机初始化，不加载预训练权重）。

    背景：torch.nn.Identity() 是一层"什么都不做、原样输出"的层。把 fc 换成它，网络的输出就是 fc 前面的 512 维特征，
          这正是 build_visual_encoder 的第 2 步。
    例子：输入 (2,3,64,64) → 输出 (2,512)。
    """
    raise NotImplementedError


# ============================================================ B. 推理模式、冻结、不记梯度
def e04_freeze(net):
    """【E04 冻结】把 net 变成"推理模式 + 全部参数冻结"，返回 net。

    背景：net.eval() 让 BatchNorm 等层改用固定统计量；p.requires_grad_(False) 让参数不再被训练、也不记录梯度。
          net.parameters() 依次给出网络里的每一个参数张量；方法名末尾的下划线是 PyTorch 的约定，表示"就地修改"。
    提示：for p in net.parameters(): ...
    """
    raise NotImplementedError


def e05_count_trainable(net):
    """【E05 数参数】返回 net 里"可训练参数"的个数：把每个可训练参数张量的元素个数加起来（不是张量的个数）。

    例子：刚造好的 resnet18(weights=None) 有 11689512 个；冻结之后是 0。
    提示：p.numel() 是一个参数张量的元素个数；p.requires_grad 表示它能否被训练；
          sum(p.numel() for p in net.parameters() if ...)。
    """
    raise NotImplementedError


def e06_forward_without_grad(net, x):
    """【E06 不记梯度地前向】返回 net(x)，但前向过程中不记录梯度（返回值的 requires_grad 为 False）。

    背景：训练时 PyTorch 会为反向传播记录整个计算过程，占显存也慢；只想拿网络来提特征时，要把它关掉。
    提示：with torch.no_grad(): ...（with 块结束后，梯度记录会自动恢复）
    """
    raise NotImplementedError


def e07_diff_alone_vs_in_batch(net, x):
    """【E07 BatchNorm 为什么依赖批】x 形状 (N,3,H,W)。返回一个 Python 浮点数：
    "第 0 张图在整批里一起算出的输出"与"第 0 张图单独算出的输出"之间的最大绝对差。（不记梯度）

    背景：net 处于训练模式时，BatchNorm 用"当前这一批"的平均值做校正，所以同一张图放在不同的批里，输出不一样；
          net.eval() 之后改用固定统计量，输出就与批无关。这就是 build_visual_encoder 里必须 eval() 的原因。
    做完后自己试试：对 net.train() 和 net.eval() 的网络各调用一次，比较两个差值。
    提示：net(x)[0] 是整批算出的第 0 张；net(x[:1])[0] 是单独算的第 0 张（x[:1] 保留了批这一维）；
          (a - b).abs().max().item() 得到 Python 数。
    """
    raise NotImplementedError


# ============================================================ C. 数据类型、维度、广播、缩放
def e08_to_float01(img):
    """【E08 整数图变小数图】img 是 uint8 张量，取值 0..255。返回 float32 张量，取值 0..1，形状不变；不要改动 img 本身。

    例子：tensor([0, 51, 255], dtype=torch.uint8) → tensor([0.0, 0.2, 1.0])
    提示：.float() 转成浮点类型，再除以 255。
    """
    raise NotImplementedError


def e09_hwc_to_nchw(img):
    """【E09 维度换位】img 形状 (H,W,3)（numpy、PIL 习惯的"高、宽、通道"）。
    返回形状 (1,3,H,W) 的张量（PyTorch 习惯的"批、通道、高、宽"），数值不变。

    例子：img 形状 (4,5,3) → 返回形状 (1,3,4,5)，并且 out[0,c,h,w] == img[h,w,c]。
    提示：img.permute(2, 0, 1)：括号里写"新的第 0、1、2 维分别取自旧的第几维"；.unsqueeze(0) 在最前面加一个长度为 1 的批维度。
    """
    raise NotImplementedError


def e10_normalize_channels(x, mean, std):
    """【E10 逐通道归一化与广播】x 是形状 (N,3,H,W) 的 float32 张量；mean、std 各是 3 个数的元组（R、G、B 各一个）。
    返回 (x - mean) / std：R 通道用 mean[0] 和 std[0]，G 通道用 [1]，B 通道用 [2]。不要改动 x。

    陷阱：直接 x - torch.tensor(mean)，是拿形状 (3,) 去减 (N,3,H,W)。广播从"最后一维"开始对齐，
          (3,) 会去和宽度 W 对齐！W 恰好是 3 时不报错，但算出来是错的，而且悄无声息。
    提示：先把 mean、std 变成形状 (1,3,1,1)：torch.tensor(mean).view(1, 3, 1, 1)。
    """
    raise NotImplementedError


def e11_resize(x, size):
    """【E11 缩放】x 是形状 (N,3,H,W) 的 float32 张量。返回形状 (N,3,size,size) 的张量。

    要求用 torch.nn.functional.interpolate，参数：size=(size, size), mode="bilinear", align_corners=False, antialias=True。
    例子：(2,3,256,256) 缩到 size=128 → (2,3,128,128)；全是 0.5 的图缩放后仍然全是 0.5。
    """
    raise NotImplementedError


# E12 是选择题，不是函数：不要运行代码，先凭规则想，再把 None 改成你的答案，最后用检查器核对。
# 广播规则：两个张量的形状从【最后一维】开始往前一一对齐；每一对维度必须相等，或其中一个是 1（1 会被"拉长"）；
#           某个张量的维度不够时，前面当作 1。有任何一对不满足，就是报错。
# 答案写法：结果形状的元组，例如 (4, 3, 8, 8)；如果会报错，写字符串 "error"。
QUIZ_BROADCAST = {
    # 题号:  (形状 a,           形状 b,        你的答案)
    "q1": ((4, 3, 8, 8), (1, 3, 1, 1), None),
    "q2": ((4, 3, 8, 8), (3,), None),
    "q3": ((4, 3, 3, 3), (3,), None),          # 小心，想想最后一维
    "q4": ((4, 1), (1, 5), None),
    "q5": ((512,), (10, 512), None),
    "q6": ((10, 512), (10,), None),
    "q7": ((10, 512), (10, 1), None),
}


# ============================================================ D. 分批处理
def e13_batch_ranges(n, batch_size):
    """【E13 分批的起止下标】把 0..n-1 每 batch_size 个切成一批，返回 [(起, 止), ...]（左闭右开，最后一批可以不满）。

    例子：(10, 4) → [(0, 4), (4, 8), (8, 10)]；(8, 4) → [(0, 4), (4, 8)]；(3, 10) → [(0, 3)]；(0, 4) → []。
    提示：range(0, n, batch_size) 依次给出每一批的起点；这一批的止点是 min(起点 + batch_size, n)。
    """
    raise NotImplementedError


def e14_apply_in_batches(fn, x, batch_size):
    """【E14 分批处理再拼回去】x 形状 (N, ...)。沿第 0 维每次切出 batch_size 个交给 fn 处理，
    再把各批结果在第 0 维拼回去，顺序不变，返回拼好的张量。

    假设：fn 对每个样本独立处理，且输出的第 0 维等于输入的第 0 维。
    背景：这就是 encode_frames 的骨架。整个 episode 一次塞给显卡可能爆显存，所以分批；分批后的结果必须和一次性算完全一样。
    提示：可以用你的 e13_batch_ranges；把每批结果放进一个列表，最后 torch.cat(列表, dim=0)。
    """
    raise NotImplementedError


# ============================================================ E. 帧号与浮点数（这次真踩到的坑）
def e15_frame_range(t0, length, fps):
    """【E15 浮点数与帧号】一个 episode 在整段视频里从时间 t0（秒）开始，共 length 帧，视频帧率为 fps。
    返回 (first, stop)：两个整数，first 是它第一帧在视频里的帧号，stop = first + length（左闭右开）。

    背景：视频第 k 帧的时间是 k / fps。这个项目真碰到过：元数据里某个 episode 的起点写成 49.99999999999999（本该是 50.0），
          按"时间区间"取帧，会把前一个 episode 的最后一帧也取进来，整段帧错位一帧；91 个 episode 里有 55 个这样。
          改成按"帧号"取就对了。
    例子：(607.9, 84, 10) → (6079, 6163)；(49.99999999999999, 135, 10) → (500, 635)。
    提示：先在终端里试 49.99999999999999 * 10 等于多少，再试 int(它) 和 round(它) 各得到什么，想想该用哪个。结果要是整数。
    """
    raise NotImplementedError


# ============================================================ F. 特征比较、转 numpy、存取
def e16_cosine(a, b):
    """【E16 余弦相似度】a、b 是两个等长的一维 float 张量（特征向量）。
    返回它们的余弦相似度（Python 浮点数）：点积 ÷ (a 的长度 × b 的长度)。

    含义：1 表示方向完全一致，0 表示垂直，-1 表示相反；常用来比较两个特征"像不像"（检查器里就用它比较首尾帧）。
    例子：[1,0] 与 [2,0] → 1.0；[1,0] 与 [0,3] → 0.0；[1,0] 与 [-1,0] → -1.0。
    提示：a @ b 是点积；a.norm() 是向量的长度；最后 .item() 转成 Python 数。
          不要直接调用 torch 自带的 cosine_similarity（这题练的就是自己写）。
    """
    raise NotImplementedError


def e17_cosine_matrix(f):
    """【E17 两两余弦相似度】f 形状 (N,D)，每一行是一个特征向量。
    返回 (N,N) 矩阵 M，M[i][j] 是第 i 行与第 j 行的余弦相似度。

    背景：之后比较"同一条轨迹里各帧的特征像不像"、"给候选动作排序"，都会用到这种两两比较。
    提示：先把每一行除以它自己的长度：f / f.norm(dim=1, keepdim=True)（keepdim=True 让形状保持 (N,1)，才能和 (N,D) 广播）；
          再做矩阵乘法：g @ g.T。
    """
    raise NotImplementedError


def e18_to_numpy_safe(t):
    """【E18 张量转 numpy】t 是 PyTorch 张量，可能带梯度（requires_grad=True），也可能在 GPU 上。
    返回数值相同的 float32 numpy 数组（在 CPU 上）。

    背景：np.savez 等只认 numpy。直接 t.numpy() 在 t 带梯度或在 GPU 上时会报错；encode_frames 的结果要先转成 numpy 才能存盘。
    提示：t.detach()（切断梯度）→ .cpu()（搬到 CPU）→ .numpy() → .astype(np.float32)。
    """
    raise NotImplementedError


def e19_save_then_load(path, features, frame_index):
    """【E19 存取 npz】把 features（形状 (L,512) 的 float32 张量）和 frame_index（形状 (L,) 的整数 numpy 数组）
    用 np.savez 存到 path，再用 np.load 读回来，返回 (读回的 features, 读回的 frame_index)，都是 numpy 数组。

    背景：cache_episode 就是这样存特征的（键名 features、frame_index），一个 episode 一个文件。
    提示：np.savez(path, features=..., frame_index=...)；z = np.load(path)；z["features"] 取出其中一项。
          path 以 .npz 结尾。存之前可以用你的 e18_to_numpy_safe 把张量转成 numpy。
    """
    raise NotImplementedError
