"""检查 wm_basics.py 里的练习题，并告诉你没过的原因。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/exercises/check_wm_basics.py          # 检查全部
    bash scripts/run.sh python ~/Job/learning/exercises/check_wm_basics.py 1 4      # 只检查 G01、G04
    bash scripts/run.sh python ~/Job/learning/exercises/check_wm_basics.py --file 别的文件.py   # 检查别的文件（如参考答案）

还没做的题显示"尚未做"，不影响其他题。被检查的题全部通过，退出码为 0。
"""
import argparse
import hashlib
import importlib.util
import itertools
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("numbers", nargs="*", type=int, help="只检查这些题号（如 1 4）；不写就检查全部")
ap.add_argument("--file", default=str(HERE / "wm_basics.py"), help="要检查的练习文件，默认是你的 wm_basics.py")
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


# ---------------------------------------------------------------- G01 - G07
@exercise(1, "块因果注意力：谁能看谁")
def _():
    """检查第 1 题：块因果注意力：谁能看谁，包含既有的边界和反向用例。"""
    f = mod.g01_can_attend
    check("状态看得见同一步的画面格", bool(f(2, "state", 2, "img")),
          "同一时刻的观测是一起拿到的，状态 token 要能看到同一步的 16 个画面格")
    check("画面格看得见同一步的状态（不是纯逐 token 因果）", bool(f(2, "img", 2, "state")), "同一步的观测互相看得见，不按 token 先后挡")
    check("画面格之间互相看得见", bool(f(2, "img", 2, "img")))
    check("状态看不见同一步的动作", not f(2, "state", 2, "act"), "意图头在状态位置预测 a_i；看得见 a_i 就等于把答案告诉它")
    check("画面看不见同一步的动作", not f(2, "img", 2, "act"), "同上：动作 token 只对它自己（以及之后的步）可见")
    check("动作看得见同一步的画面、状态和它自己", bool(f(2, "act", 2, "img")) and bool(f(2, "act", 2, "state")) and bool(f(2, "act", 2, "act")),
          "动力学头在动作位置预测下一步，要同时知道现在的观测和这一步的动作")
    check("谁都看不见下一步", not any(f(2, q, 3, k) for q in ("img", "state", "act") for k in ("img", "state", "act")), "k_step > q_step 一律不可见")
    check("能看见更早一步的动作", bool(f(3, "state", 2, "act")), "过去执行的动作是历史的一部分")
    check("都能看见任务 token", all(bool(f(s, q, -1, "task")) for s in (0, 5) for q in ("img", "state", "act")))
    check("任务 token 看不见后面的 token", not f(-1, "task", 0, "img") and not f(-1, "task", 0, "act"))


@exercise(2, "交错序列里各类 token 的下标")
def _():
    """检查第 2 题：交错序列里各类 token 的下标，包含既有的边界和反向用例。"""
    img, st, ac = mod.g02_token_positions(3)
    img, st, ac = np.asarray(img), np.asarray(st), np.asarray(ac)
    check("形状 (3,16)、(3,)、(3,)", img.shape == (3, 16) and st.shape == (3,) and ac.shape == (3,), f"实际 {img.shape} {st.shape} {ac.shape}")
    check("第 0 步：画面 1..16、状态 17、动作 18", np.array_equal(img[0], np.arange(1, 17)) and st[0] == 17 and ac[0] == 18,
          f"实际 img[0]={img[0][:3]}…，state[0]={st[0]}，act[0]={ac[0]}；第 0 位是任务 token")
    check("每步 18 个：第 1 步画面从 19 开始", img[1, 0] == 19 and ac[2] == 54, f"实际 img[1,0]={img[1, 0]}，act[2]={ac[2]}；每步 = 16 + 状态 + 动作")
    all_pos = np.concatenate([img.ravel(), st, ac])
    check("不重不漏：1..54 恰好各一次", np.array_equal(np.sort(all_pos), np.arange(1, 55)))
    img4, st4, ac4 = mod.g02_token_positions(2, n_cells=4)
    check("n_cells=4 时每步 6 个", np.asarray(ac4)[1] == 12 and np.asarray(st4)[0] == 5, f"实际 act[1]={np.asarray(ac4)[1]}")


@exercise(3, "意图标签掩码")
def _():
    """检查第 3 题：意图标签掩码，包含既有的边界和反向用例。"""
    m = np.asarray(mod.g03_intent_mask(20, 48, "replay", "control"))
    check("长度 = t + 分支动作数", m.shape == (68,), f"实际 {m.shape}")
    check("重放点对照：前缀 20 步 + 块内 16 步是标签", m[:36].all() and not m[36:].any(),
          f"实际为标签的步：{np.where(m)[0][[0, -1]] if m.any() else '无'}；BC 接着跑的 32 步不是示教")
    m = np.asarray(mod.g03_intent_mask(20, 48, "replay", "translate"))
    check("重放点平移分支：只有前缀", m[:20].all() and not m[20:].any(), "扰动块是我们故意加的偏差，不是示教者会做的")
    m = np.asarray(mod.g03_intent_mask(30, 48, "bc", "control"))
    check("BC 分支点：全部掩掉（前缀是 BC 跑的）", not m.any(), "BC 点的前缀是 BC 策略的动作，对照块也是 BC")
    m = np.asarray(mod.g03_intent_mask(10, 8, "replay", "control"))
    check("分支比动作块短时不越界", m.shape == (18,) and m.all(), f"实际 {m.shape}，标签 {int(m.sum())}")
    check("返回 bool 数组", np.asarray(mod.g03_intent_mask(5, 4, "replay", "gripper")).dtype == bool)


@exercise(4, "分支序列的窗口起点")
def _():
    """检查第 4 题：分支序列的窗口起点，包含既有的边界和反向用例。"""
    r = list(mod.g04_window_starts(69, 24, 8, branch_t=20))
    check("seq_len=69、T=24、H=8、t=20 → 12..45（34 个）", r == list(range(12, 46)), f"实际 {r[:2]}…{r[-2:]}（{len(r)} 个）")
    r = list(mod.g04_window_starts(100, 24, 8))
    check("普通序列：0..76（77 个）", r == list(range(0, 77)), f"实际 {r[:2]}…{r[-2:]}（{len(r)} 个）；上限是 seq_len − T，包含在内")
    r = list(mod.g04_window_starts(54, 24, 8, branch_t=5))
    check("分支点离开头不到 H 步：下限是 0", r[0] == 0 and r[-1] == 30, f"实际 {r[:2]}…{r[-1:]}")
    r = list(mod.g04_window_starts(20, 24, 8))
    check("序列比窗口短：只有起点 0", r == [0], f"实际 {r}")


@exercise(5, "“未来 = 现在”基线的误差曲线")
def _():
    """检查第 5 题：“未来 = 现在”基线的误差曲线，包含既有的边界和反向用例。"""
    r = np.asarray(mod.g05_copy_baseline(np.arange(30, dtype=float), 4), float)
    check("每步加 1 → [1, 4, 9, 16]", r.shape == (4,) and np.allclose(r, [1, 4, 9, 16]), f"实际 {r}；和 feats[t] 比，不是和 feats[t+k−1] 比")
    rng = np.random.default_rng(0)
    f = rng.normal(size=(40, 3)).cumsum(0)
    r = np.asarray(mod.g05_copy_baseline(f, 5), float)
    starts = np.arange(0, 40 - 5)
    ref = np.array([np.mean((f[starts + k] - f[starts]) ** 2) for k in range(1, 6)])
    check("多维、所有 k 用同一批起点", np.allclose(r, ref), f"实际 {r.round(3)}，应为 {ref.round(3)}；起点 t 要满足 t + K ≤ L − 1")
    f = np.zeros((10, 2)); f[9] = 100.0
    r = np.asarray(mod.g05_copy_baseline(f, 3), float)
    check("起点集合不含会越界的 t", np.allclose(r, [0, 0, 100.0 ** 2 / 7]),
          f"实际 {r}；L=10、K=3 时起点是 0..6，第 9 帧只在 k=3、t=6 时出现")


@exercise(6, "反事实测试：配对辨认")
def _():
    """检查第 6 题：反事实测试：配对辨认，包含既有的边界和反向用例。"""
    true = np.array([[0.0], [1.0], [2.0], [3.0], [10.0], [11.0]])
    group = np.array([0, 0, 0, 0, 1, 1])
    pred = true + 0.1
    check("预测接近各自的真实 → 1.0", abs(mod.g06_match_accuracy(pred, true, group) - 1.0) < 1e-9)
    pred = np.array([[1.5]] * 4 + [[10.5], [10.5]])
    r = mod.g06_match_accuracy(pred, true, group)
    check("同组预测都一样（不看动作）→ 每组只能对一条", abs(r - 2 / 6) < 1e-9, f"实际 {r}；同一组里几条分支的预测相同，只有最近的那条算对")
    pred = np.array([[0.0], [1.0], [2.0], [11.0], [10.0], [11.0]])
    true2 = true.copy()
    r = mod.g06_match_accuracy(pred, true2, group)
    check("只在同组里找（第 4 条的预测 11.0 不许匹配到另一组的 11.0）", abs(r - 1.0) < 1e-9,
          f"实际 {r}；跨组找最近会把第 4 条算错到别的组")
    r = mod.g06_match_accuracy(np.array([[0.0], [5.0], [5.0]]), np.array([[0.0], [5.0], [9.0]]), np.array([0, 1, 1]))
    check("只有 1 条分支的组跳过", abs(r - 0.5) < 1e-9, f"实际 {r}；组 0 只有 1 条，不计入")
    pred = np.array([[0.0], [0.9]]); true3 = np.array([[1.0], [0.0]])
    r = mod.g06_match_accuracy(pred, true3, np.array([0, 0]))
    check("拿预测和真实比（不是预测和预测比）：预测与真实对调 → 0", abs(r - 0.0) < 1e-9, f"实际 {r}；预测和预测比，每条离自己最近，永远是 1.0")


@exercise(7, "反事实测试：成对排序正确率")
def _():
    """检查第 7 题：反事实测试：成对排序正确率，包含既有的边界和反向用例。"""
    s = np.array([5.0, 1.0, 4.0, 0.0]); y = np.array([1, 0, 1, 0]); g = np.array([0, 0, 1, 1])
    check("同组里抬起的那条分数更高 → 1.0", mod.g07_pair_rank_acc(s, y, g) == 1.0)
    s = np.array([5.0, 1.0, 0.5, 0.2]); y = np.array([1, 0, 1, 0]); g = np.array([0, 0, 1, 1])
    r = mod.g07_pair_rank_acc(s, y, g)
    check("只比同组 → 1.0", r == 1.0, f"实际 {r}；跨组配对会把 (0,3)、(2,1) 也算进来，得到 0.75")
    s = np.array([2.0, 2.0]); y = np.array([1, 0]); g = np.array([0, 0])
    check("分数相等记 0.5", mod.g07_pair_rank_acc(s, y, g) == 0.5)
    check("没有“抬起 vs 没抬起”的对 → None", mod.g07_pair_rank_acc(np.array([1.0, 2.0]), np.array([1, 1]), np.array([0, 0])) is None)
    s = np.array([3.0, 1.0, 2.0]); y = np.array([1, 0, 0]); g = np.array([0, 0, 0])
    check("一条抬起、两条没抬起 → 2 对", mod.g07_pair_rank_acc(s, y, g) == 1.0)


# ---------------------------------------------------------------- G08 选择题
_KEYS = {"q1": "229ed1a3ddce48d3", "q2": "967059d45d164791", "q3": "777eba491f9455c1", "q4": "273e964a2264ceec", "q5": "39a85055a9b4903a",
         "q6": "8c95c29b0902bca4", "q7": "246d638a24d17753", "q8": "2384c6ff80a4126d", "q9": "1f9f6fe9067962d2", "q10": "204f4fb5236d3f8e",
         "q11": "4078e5df5b836c6b", "q12": "41a3dae60eca506a", "q13": "6d2ce877bb947fc3",
         "q14": "52a62a335ff843cc", "q15": "efad218cdeca2e3c", "q16": "b084d38452dc48f7",
         "q17": "4557f09beee8b892", "q18": "ed9a215bbaabe7dd", "q19": "5f4317a65b1f7cd4"}
_WHY = {
    "q1": ("看得见 a_i 就等于把答案告诉意图头：训练损失很低，用的时候（路 A）这个动作还不存在。", "预测 a_i 的时候，a_i 存在吗？"),
    "q2": ("教师强制：训练时每个位置都用真实的过去，一次前向算完；用的时候要接着吃自己的预测，误差会累积。", "训练时喂的是真实的过去还是自己的预测？"),
    "q3": ("总损失被意图头的过拟合拉高，最好点停在动力学还没学好的地方——所以改成按动力学早停，另存意图最好的权重。", "两个头的最好停止点一样吗？"),
    "q4": ("分得开的“峰”很多，但拿最大峰当预测反而更差：不是几种真实做法，而是混合模型把一团数据切开了。", "如果真有两种做法，“取最大峰”应该比“取平均”好还是差？"),
    "q5": ("更早的窗口全在前缀里，前缀就是示教重放的帧，会重复取样、冲淡分支数据。", "前缀那段和哪条轨迹是同样的帧？"),
    "q6": ("画面里有机械臂，“手跟着动作走”就能让配对变准；碗的后果要用探针、成对排序单独看。", "动作直接决定了画面里的什么？"),
    "q7": ("探针只用于读出、诊断；WM 的训练和输入都没碰物体位置，所以不算泄漏。", "物体位置进没进 WM 的输入或训练目标？"),
    "q8": ("同结构、同训练、只差数据，差别才能归因到分支数据。", "想证明“分支数据有用”，需要和什么比？"),
    "q9": ("可学习的压缩可能把所有画面压成一样（坍塌）；固定的压缩 WM 改不了，预测目标才有意义。", "如果压缩可以学，最省事的“预测”是什么？"),
    "q10": ("WM 看不全（压缩特征 + 几维状态）、数据有限要外推、滚动时误差会累积。", "WM 看到的信息和仿真内部的状态一样多吗？"),
    "q11": ("调度器自己记步数；不恢复它，学习率就从 warmup 重新爬，后面的每一步都和不暂停时不同。", "学习率是怎么知道“现在第几步”的？"),
    "q12": ("AdamW 每个参数都有一阶、二阶动量，它们和权重一样是训练状态；不恢复就从 0 重新估计，更新不同。", "AdamW 的一步更新除了梯度，还用到了哪些累积量？"),
    "q13": ("先量“同样的训练跑两次差多少”作为底线；续训的差别不超过底线，才说明续训没有引入额外差别。", "两次一模一样的训练，在显卡上结果完全相同吗？"),
    "q14": ("t = 1 处 ᾱ ≈ 0，反推 x0 要除以 √ᾱ ≈ 0.003，ε̂ 约 0.008 的误差被放大成约 800；原始 DDIM 的 10 步序列就是从 t = 0.9 起步的。",
            "从 ε̂ 反推 x0 的公式里，分母是什么？t = 1 时它有多大？（G10）"),
    "q15": ("测试分区只能用来报告最终结果；在它上面挑参数等于让结果“见过答案”。", "挑参数用的数据，还能拿来诚实地报告结果吗？"),
    "q16": ("单次采样 = 平均的误差 + 离散；扩散学对了分布也要付离散这一项。给定动作的仿真几乎确定，离散多半是额外误差。",
            "把一个样本的误差拆成“样本离平均多远”和“平均离真实多远”（G09）。"),
    "q17": ("变化量目标除以 0.2 → 均方误差放大 25 倍；画面项放大了，状态项没变，两项的相对权重也变了。", "两个损失的单位一样吗？"),
    "q18": ("同一步内的秩相关去掉了“越往后都越大”的平凡相关；0.63 说明分歧能指出哪些预测更不可靠。", "如果只看全部点，步数本身会制造什么相关？"),
    "q19": ("验证指标没有覆盖用的时候那条路（采样），所以这个错直到评估才暴露；以后扩散头的验证要真正采样一次。", "训练时的验证，走过“采样”这一步吗？"),
}


@exercise(8, "选择题：WM 第一版的做法与理由（填 QUIZ_WM）")
def _():
    """检查第 8 题：选择题：WM 第一版的做法与理由（填 QUIZ_WM），包含既有的边界和反向用例。"""
    quiz = mod.QUIZ_WM
    if all(v is None for v in quiz.values()):
        raise NotImplementedError
    for q in _KEYS:
        ans = quiz.get(q)
        if ans is None:
            check(f"{q}", False, "还没有填答案")
            continue
        letter = str(ans).strip().upper()
        if hashlib.sha256(f"wm-{q}:{letter}".encode()).hexdigest()[:16] == _KEYS[q]:
            check(f"{q}（你选 {letter}）", True)
            info(f"{q} 解释：{_WHY[q][0]}")
        else:
            check(f"{q}（你选 {letter}）", False, _WHY[q][1])


# ---------------------------------------------------------------- G09 - G10
@exercise(9, "单次采样的误差 = 平均的误差 + 离散")
def _():
    """检查第 9 题：单次采样的误差 = 平均的误差 + 离散，包含既有的边界和反向用例。"""
    f = mod.g09_sample_error_split
    r = f(np.array([[0.0], [2.0]]), np.array([1.0]))
    check("例子：[[0],[2]] 对 [1] → (1, 0, 1)", np.allclose(r, (1.0, 0.0, 1.0)), f"实际 {r}")
    rng = np.random.default_rng(0)
    S, y = rng.normal(size=(8, 5)) + 0.3, rng.normal(size=5)
    single, mean, spread = f(S, y)
    check("恒等式 single = mean + spread", abs(single - (mean + spread)) < 1e-9,
          f"实际 {single:.4f} vs {mean + spread:.4f}；spread 要用除以 R 的离散（ddof=0），不是样本方差")
    check("mean 是“先平均再比”", abs(mean - float(((S.mean(0) - y) ** 2).mean())) < 1e-9, "先把 R 个样本平均成一个预测，再和真实值比")
    r1 = f(np.array([[1.0, 2.0]]), np.array([0.0, 0.0]))
    check("只有 1 个样本 → 离散为 0、single = mean", np.allclose(r1, (2.5, 2.5, 0.0)), f"实际 {r1}")
    check("离散 ≥ 0，单次采样的误差不小于平均的误差", spread >= 0 and single >= mean - 1e-12)


@exercise(10, "由预测的噪声反推画面：误差放大多少倍")
def _():
    """检查第 10 题：由预测的噪声反推画面：误差放大多少倍，包含既有的边界和反向用例。"""
    f = mod.g10_x0_error_gain
    check("ᾱ = 0.5 → 1", abs(float(f(0.5)) - 1.0) < 1e-9, f"实际 {f(0.5)}")
    g = float(f(1e-5))
    check("ᾱ = 1e-5（t = 1 起步）→ 约 316", abs(g - 316.2) < 0.5, f"实际 {g:.1f}；约 10 万说明分母忘了开方，约 0.003 说明写倒了")
    g95 = float(f(6.06e-3))
    check("ᾱ = 6.06e-3（t = 0.95）→ 约 12.8", abs(g95 - 12.81) < 0.05, f"实际 {g95:.2f}")
    arr = f(np.array([0.5, 0.2]))
    check("可以传 numpy 数组", np.shape(arr) == (2,) and np.allclose(arr, [1.0, 2.0]), f"实际 {arr}")


# ---------------------------------------------------------------- 运行
status = {}
for num, title, fn in EXERCISES:
    if args.numbers and num not in args.numbers:
        continue
    print(f"\n== G{num:02d} {title}")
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
todo = [f"G{n:02d}" for n, s in status.items() if s == "todo"]
fail = [f"G{n:02d}" for n, s in status.items() if s == "fail"]
print(f"\n== 汇总：{n_pass}/{len(status)} 题通过" + (f"；未通过：{' '.join(fail)}" if fail else "") + (f"；尚未做：{' '.join(todo)}" if todo else ""))
raise SystemExit(0 if n_pass == len(status) else 1)
