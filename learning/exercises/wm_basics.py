"""配套练习：WM 第一版（交错序列、块因果注意力、意图标签掩码、分支窗口、“未来 = 现在”基线、反事实测试的两个指标）
——7 道代码小题 + 1 组选择题。

先读：
  notes/wm-v1.md
  notes/concept-shared-backbone-two-heads-training.md
  ../reports/wm-v1.md

怎么做
  1. 从 G01 往下做。把函数里的 `raise NotImplementedError` 删掉，换成你的实现。只用 numpy 和 Python 标准库。
  2. 每做完一题就检查一次（在 VS Code 的 WSL 终端里）：
         cd ~/Job/wm-robot-lab
         bash scripts/run.sh python ~/Job/learning/exercises/check_wm_basics.py        # 检查全部
         bash scripts/run.sh python ~/Job/learning/exercises/check_wm_basics.py 1 4    # 只检查 G01、G04
  3. 实在做不出，先把提示再读一遍；还是不行再看 wm_basics_answers.py。

这些题分别在练什么
  G01  块因果注意力：谁能看谁                     （意图不能看到自己要预测的动作；谁都不能看未来）
  G02  交错序列里各类 token 的下标                （任务 token 在最前面，每步 18 个）
  G03  意图标签掩码                               （只有示教动作是“示教者会怎么做”）
  G04  分支序列的窗口起点                         （带着分支点前的历史、不重复取前缀）
  G05  “未来 = 现在”基线的误差曲线                （WM 必须比它好，否则预测没用）
  G06  反事实测试：配对辨认                       （同一历史、不同动作，WM 能不能分清各自的后果）
  G07  反事实测试：成对排序正确率                 （抬起来的那条分支，WM 是否预测得更高）
  G08  选择题
"""
import numpy as np


def g01_can_attend(q_step, q_kind, k_step, k_kind):
    """【G01 块因果注意力】序列 = [任务] + 每一步的 [画面格 ×16, 状态, 动作]。判断“查询 token”能否看到“键 token”。
    参数：q_step、k_step 是步号（任务 token 的步号记为 -1）；q_kind、k_kind ∈ {"task", "img", "state", "act"}。
    规则：
      - 任何 token 都能看到任务 token；
      - 能看到所有更早步（k_step < q_step）的任何 token；
      - 同一步里：画面、状态 token 能互相看到（同一时刻的观测是一起拿到的）；动作 token 能看到同一步的画面、状态和它自己；
        但画面、状态 token **看不到**同一步的动作（否则意图头在状态位置预测动作时就看到了答案）；
      - 看不到任何更晚步（k_step > q_step）的 token；
      - 任务 token 自己只能看到任务 token。
    返回 bool。
    陷阱：按“每个 token 只看前面的 token”写成纯逐 token 因果（同一步的画面格之间、画面看状态就被挡掉了）；
          让状态看到同一步的动作；动作看不到自己。
    """
    raise NotImplementedError


def g02_token_positions(n_steps, n_cells=16):
    """【G02 token 下标】序列第 0 个是任务 token，之后每一步依次是 n_cells 个画面格、1 个状态、1 个动作。
    返回 (img, state, act)：img 形状 (n_steps, n_cells)，state、act 形状 (n_steps,)，都是 numpy 整数数组。
    例子：n_steps=2、n_cells=16 → img[0] = 1..16，state[0] = 17，act[0] = 18，img[1] 从 19 开始。
    陷阱：忘了任务 token 占掉的第 0 位；每步的长度算成 n_cells + 1。
    """
    raise NotImplementedError


def g03_intent_mask(t, n_branch_actions, point_src, branch_kind, chunk=16):
    """【G03 意图标签掩码】一条分支序列 = 前缀（来源轨迹的前 t 个动作）+ 分支里的 n_branch_actions 个动作
    （前 chunk 个是动作块，之后是 BC 接着跑）。返回长度 t + n_branch_actions 的 bool 数组：哪些步的动作能当意图头的标签。
    规则（用户定的 U9）：只有“示教者会这么做”的动作才是标签——
      - 前缀：point_src == "replay"（来自示教重放）时是示教动作；"bc"（来自 BC 前缀）时不是；
      - 分支：只有 point_src == "replay" 且 branch_kind == "control" 时，动作块（前 chunk 步）是原示教动作；
        扰动块（translate、gripper、noise、random、bc）和 BC 接着跑的部分都不是。
    陷阱：把扰动块当标签（WM 会以为示教者会“故意偏 2 cm”）；把 BC 接续当标签；BC 分支点的前缀也当成示教。
    """
    raise NotImplementedError


def g04_window_starts(seq_len, T, H, branch_t=None):
    """【G04 窗口起点】从长 seq_len 的序列里取长 T 的窗口，返回所有合法起点（升序 list）。
      - 普通序列（branch_t 为 None）：起点 0 .. seq_len − T；如果 seq_len < T，只有起点 0（末尾补齐）。
      - 分支序列（branch_t = 分支点在序列里的下标）：起点下限是 max(0, branch_t − H)（窗口至少带着分支点前的 H 步，
        更早的窗口全在前缀里，和示教重放的窗口重复）；上限仍是 seq_len − T（但不小于下限）。
    例子：seq_len=69、T=24、H=8、branch_t=20 → 12 .. 45，共 34 个。
    陷阱：分支序列也从 0 开始（重复取前缀）；上限写成 seq_len − T − 1（少一个）或 seq_len − T + 1（越界）。
    """
    raise NotImplementedError


def g05_copy_baseline(feats, K):
    """【G05 “未来 = 现在”】feats：(L, D) 一条轨迹的特征。最笨的预测：往后 k 步的特征 = 现在的特征。
    返回长度 K 的数组：第 k−1 个元素 = 对所有起点 t（要求 t + K ≤ L − 1，各个 k 用同一批起点）取
    mean((feats[t+k] − feats[t])²) 的平均（对 D 维也取平均）。
    例子：feats 每步加 1（一维）→ [1, 4, 9, ...]。
    陷阱：和 feats[t+k−1] 比（那是一步误差，不随 k 增长）；不同的 k 用了不同的起点集合；取了范数而不是平方的平均。
    """
    raise NotImplementedError


def g06_match_accuracy(pred, true, group):
    """【G06 配对辨认】同一个分支点（group 相同）有几条分支：pred[i] 是 WM 用分支 i 的动作预测的未来（展平成向量），
    true[i] 是分支 i 的真实未来。对每个 i：在同组的分支 j 里找 ‖pred[i] − true[j]‖ 最小的 j，j == i 算对。
    只有 1 条分支的组跳过。返回正确的比例（float）。
    含义：只用示教训练、不看动作的 WM，同一历史下几条分支的预测几乎一样，只能靠运气选对（4 条时约 25%）。
    陷阱：在所有分支里找最近的（跨组）；拿 pred 和 pred 比。
    """
    raise NotImplementedError


def g07_pair_rank_acc(score, label, group):
    """【G07 成对排序正确率】同一个分支点（group 相同）里，取所有 (i, j) 对：label[i] = 1（碗真的被抬起来）、label[j] = 0。
    WM 预测的抬起高度 score[i] > score[j] 记 1，相等记 0.5，否则 0；返回平均。没有这样的对 → 返回 None。
    为什么只比同组：不同分支点的局面不同，跨组比较混进了“哪个局面更容易抬”，不再是“这个动作会不会抬起来”。随机 = 0.5。
    陷阱：跨组配对；相等记成 0 或 1。
    """
    raise NotImplementedError


# G08 选择题：把每题的答案字母填进 QUIZ_WM（如 "A"）。
# q1  意图头在第 i 步的“状态”位置读出、预测第 i 步的动作 a_i。为什么状态 token 不能看到同一步的动作 token？
#     A. 为了省显存
#     B. 看到了就等于把答案告诉它：训练损失会很低，但用的时候（路 A）这个动作还不存在
#     C. 动作 token 没有位置编码
#     D. 状态和动作的维度不同
# q2  “教师强制”指什么？
#     A. 训练时每个位置都用真实的过去去预测下一步，一次前向算完全部位置；用的时候要把自己的预测接着当输入
#     B. 让老师手动给标签
#     C. 只训练第一步
#     D. 训练时把预测喂回去
# q3  第一次训练时，意图头的验证损失从第 2000 步就开始回升，而画面预测一直在变好。按“总损失”早停会怎样？
#     A. 没影响
#     B. 两个头都停在最好的地方
#     C. 停在意图最好的附近，动力学还没学好（一步画面误差 0.050，还不如“复制当前帧”的 0.040）
#     D. 训练会发散
# q4  W5 测多峰：5 峰模型里“分开的两峰”占验证样本的 49%，但用权重最大的峰当预测，误差比普通回归还大。怎么解读？
#     A. 示教动作明显多峰，应当用扩散
#     B. 测量出错，应该删掉
#     C. 普通回归过拟合了
#     D. 这些“峰”多半是混合模型把一团数据切开了，并不是几种做法；按事先定的规则判为单峰
# q5  为什么分支序列的窗口起点限定在“分支点前 H 步”之后？
#     A. 更早的窗口全落在前缀里，而前缀就是示教重放的那几帧，会重复取样，把分支数据冲淡
#     B. 为了让窗口更短
#     C. 分支点前的帧是错的
#     D. 因为分支只有 49 帧
# q6  配对辨认用画面特征时正确率很高，能不能说明 WM 学会了“碗会怎样”？
#     A. 能，画面里什么都有
#     B. 不能完全说明：画面里有机械臂，“手跟着动作走”也能让配对变准；碗的后果要单独看（探针读碗高、成对排序）
#     C. 不能，画面特征没用
#     D. 能，因为正确率高于 25%
# q7  碗位置探针用到了物体的真实位置（仿真的特权信息）。这算泄漏吗？
#     A. 算，WM 训练时也用了
#     B. 算，所以结果都作废
#     C. 不算，因为探针是线性的
#     D. 不算：探针只用来读出、诊断 WM 预测的画面里碗在哪；WM 本身的训练和输入都没用物体位置
# q8  “只用示教训练”的对照模型有什么用？
#     A. 没用，浪费算力
#     B. 当作最终模型
#     C. 回答“分支数据有没有用”：同样的结构和训练，只差数据；反事实测试上的差别才能归因到分支数据
#     D. 用来调学习率
# q9  为什么画面特征用一个“固定”的 PCA 压缩，而不是让 WM 自己学一个压缩？
#     A. PCA 更快
#     B. 学来的压缩能把所有画面压成一样（坍塌），预测任务就变得很容易却没有意义；固定的压缩 WM 改不了
#     C. 学来的压缩维度太大
#     D. PCA 能去掉机械臂
# q10 给定动作时仿真是确定的，那 WM 的动力学预测为什么还会有误差、甚至需要“可信度”？
#     A. 不会有误差
#     B. 因为仿真有随机数
#     C. WM 只看得到压缩后的画面特征和几维状态（看不全），数据有限、要外推；滚动时还会把自己的误差接着当输入
#     D. 因为动作有噪声
QUIZ_WM = {"q1": None, "q2": None, "q3": None, "q4": None, "q5": None,
           "q6": None, "q7": None, "q8": None, "q9": None, "q10": None}
