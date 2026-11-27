"""检查 splits_basics.py 里的练习题，并告诉你没过的原因。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/exercises/check_splits_basics.py          # 检查全部
    bash scripts/run.sh python ~/Job/learning/exercises/check_splits_basics.py 1 4      # 只检查 S01、S04
    bash scripts/run.sh python ~/Job/learning/exercises/check_splits_basics.py --file 别的文件.py   # 检查别的文件（如参考答案）

还没做的题显示"尚未做"，不影响其他题。被检查的题全部通过，退出码为 0。
S01、S03、S04 还会拿你的函数去复现项目里真实冻结的 splits.json、窗口数和 train_stats.json。
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("numbers", nargs="*", type=int, help="只检查这些题号（如 1 4）；不写就检查全部")
ap.add_argument("--file", default=str(HERE / "splits_basics.py"), help="要检查的练习文件，默认是你的 splits_basics.py")
args = ap.parse_args()
FILE = str(Path(args.file).expanduser().resolve())
spec = importlib.util.spec_from_file_location("exercise_module", FILE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

LEARN = HERE.parent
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


def is_bool(x):
    """检查结果是否为 Python 或 NumPy 布尔值。"""
    return isinstance(x, (bool, np.bool_))


def real_files():
    """读项目里真实冻结的划分与统计；读不到就返回 None（对应检查项会跳过）。"""
    try:
        m = LEARN / "data/manifests"
        return json.loads((m / "splits.json").read_text(encoding="utf-8")), json.loads((m / "train_stats.json").read_text(encoding="utf-8"))
    except Exception:
        return None, None


# ---------------------------------------------------------------- S01 - S07
@exercise(1, "任务内按 episode 划分")
def _():
    """检查第 1 题：任务内按 episode 划分，包含既有的边界和反向用例。"""
    eps = list(range(100, 145))                                                    # 45 个 episode
    shuffled_in = list(np.random.default_rng(5).permutation(eps))
    out = mod.s01_split_by_episode(shuffled_in, 7)
    ok_form = isinstance(out, dict) and set(out) >= {"train", "val", "test"}
    check("返回含 train、val、test 的字典", ok_form, "return {'train': [...], 'val': [...], 'test': [...]}")
    if not ok_form:
        return
    sz = {k: len(out[k]) for k in ("train", "val", "test")}
    check("45 个 episode → 训练 31、验证 7、测试 7", sz == {"train": 31, "val": 7, "test": 7},
          f"实际 {sz}。n_val = max(1, round(0.15*n)) = round(6.75) = 7；用 int() 会得到 6")
    allv = out["train"] + out["val"] + out["test"]
    check("三份不重叠，合起来正好是全部 episode", sorted(int(e) for e in allv) == eps, "每个 episode 只能出现在一份里")
    check("每一份都从小到大排序", all(list(out[k]) == sorted(out[k]) for k in out), "返回前对每份 sorted(...)")
    check("元素是 Python int（可以直接写进 json）", all(type(e) is int for k in out for e in out[k]), "int(e) 转一下：numpy 的 int64 不能直接 json.dump")
    again = mod.s01_split_by_episode(eps, 7)
    check("输入顺序不同，结果相同（先排序再打乱）", out == again, "第一步 np.array(sorted(episodes))，再 rng.shuffle")
    check("同一个种子结果相同，换种子结果不同", mod.s01_split_by_episode(eps, 7) == again and mod.s01_split_by_episode(eps, 8) != again, "用 np.random.default_rng(seed)")
    for n, want in ((46, (32, 7, 7)), (10, (6, 2, 2)), (3, (1, 1, 1))):
        o = mod.s01_split_by_episode(list(range(n)), 0)
        check(f"{n} 个 episode → 训练 {want[0]}、验证 {want[1]}、测试 {want[2]}", (len(o["train"]), len(o["val"]), len(o["test"])) == want,
              f"实际 {(len(o['train']), len(o['val']), len(o['test']))}。每份至少 1 个（max(1, ...)），个数用 Python 的 round")
    sp, _stats = real_files()
    if sp is None:
        info("没找到项目里的 splits.json，跳过“复现真实划分”这一项")
    else:
        t34 = sp["tasks"]["34"]
        ids = sorted(t34["train"] + t34["val"] + t34["test"])
        r = mod.s01_split_by_episode(ids, sp["meta"]["seed"], sp["meta"]["ratios"]["val"], sp["meta"]["ratios"]["test"])
        check("复现项目里真实冻结的任务 34 划分（splits.json）", all(r[k] == t34[k] for k in ("train", "val", "test")),
              "随机数的使用顺序必须和项目一致：先排序、default_rng(seed)、shuffle，然后先取测试、再取验证")


@exercise(2, "窗口是否合法")
def _():
    """检查第 2 题：窗口是否合法，包含既有的边界和反向用例。"""
    ep = np.array([0, 0, 0, 1, 1, 2])
    cases = [((0, 2), True), ((1, 2), False), ((2, 1), False), ((3, 1), True), ((4, 1), False), ((5, 1), False), ((0, 0), True), ((4, 0), True),
             ((-1, 1), False), ((-6, 2), False), ((0, 5), False), ((0, 6), False)]
    for (start, H), want in cases:
        r = mod.s02_window_ok(ep, start, H)
        check(f"start={start}, H={H} → {want}", is_bool(r) and bool(r) == want,
              f"实际 {r!r}。要同时满足：start>=0（负下标不报错，会绕到末尾）、start+H<len(episode)（别越界）、首尾 episode 相同")


@exercise(3, "窗口总数")
def _():
    """检查第 3 题：窗口总数，包含既有的边界和反向用例。"""
    for lengths, H, want in (([84, 3, 5], 5, 79), ([10], 1, 9), ([], 3, 0), ([3, 3], 5, 0), ([6, 5, 4], 5, 1), ([84, 70], 1, 83 + 69)):
        r = mod.s03_n_windows(lengths, H)
        check(f"lengths={lengths}, H={H} → {want}", r == want and isinstance(r, (int, np.integer)),
              f"实际 {r!r}。每个 episode 贡献 max(0, L-H)；L<H 时必须算 0，不能算成负数")
    sp, _s = real_files()
    if sp is None:
        return
    try:
        sys.path.insert(0, str(LEARN / "src"))
        import data_windows as dw
        table = dw.load_table()
        tr = [e for t in sp["tasks"].values() for e in t["train"]]
        lens = [table.length[e] for e in tr]
        check("项目里真实的训练分区：H=1 → 6695，H=5 → 6443", mod.s03_n_windows(lens, 1) == 6695 and mod.s03_n_windows(lens, 5) == 6443,
              f"实际 H=1: {mod.s03_n_windows(lens, 1)}，H=5: {mod.s03_n_windows(lens, 5)}")
    except Exception as e:
        info(f"读真实数据失败，跳过这一项（{type(e).__name__}）")


@exercise(4, "只用训练集的统计量")
def _():
    """检查第 4 题：只用训练集的统计量，包含既有的边界和反向用例。"""
    rng = np.random.default_rng(0)
    ep = np.repeat(np.arange(10), 20)
    x = rng.normal(5, 2, (200, 3))
    x[ep >= 7] += 50.0                                                                # 验证／测试 episode（7、8、9）整体偏移很大
    train = [0, 1, 2, 3, 4, 5, 6]
    mean, std = mod.s04_train_only_stats(x, ep, train)
    mean, std = np.asarray(mean), np.asarray(std)
    check("形状 (3,)", mean.shape == (3,) and std.shape == (3,), f"实际 {mean.shape} 和 {std.shape}；沿着行取平均（axis=0）")
    m = ep < 7
    check("均值、标准差等于只用训练行的结果", np.allclose(mean, x[m].mean(0), atol=1e-12) and np.allclose(std, x[m].std(0), atol=1e-12),
          f"你的均值 {np.round(mean, 2).tolist()}，应为 {np.round(x[m].mean(0), 2).tolist()}。如果你的均值明显偏大（≈ 15），说明把验证／测试行也算进去了")
    mean2, _s2 = mod.s04_train_only_stats(x, ep, [6, 3, 1, 0, 2, 5, 4])
    check("train_eps 的顺序不影响结果", np.allclose(mean, mean2), "用 np.isin 取行，不要依赖顺序")
    sp, stats = real_files()
    if sp is None:
        return
    try:
        sys.path.insert(0, str(LEARN / "src"))
        import data_windows as dw
        table = dw.load_table()
        tr = [e for t in sp["tasks"].values() for e in t["train"]]
        mm, ss = mod.s04_train_only_stats(table.state, table.episode, tr)
        check("复现项目里真实的 train_stats.json（状态的均值与标准差）", np.allclose(mm, stats["state"]["mean"], atol=1e-12) and np.allclose(ss, stats["state"]["std"], atol=1e-12),
              "只取训练 episode 的行（63 个 episode、6758 帧）")
    except Exception as e:
        info(f"读真实数据失败，跳过这一项（{type(e).__name__}）")


@exercise(5, "零方差维度（浮点陷阱）")
def _():
    """检查第 5 题：零方差维度（浮点陷阱），包含既有的边界和反向用例。"""
    rng = np.random.default_rng(1)
    x = np.stack([np.full(100, 0.1), rng.normal(size=100), np.full(100, 3.0), 1e-6 * rng.normal(size=100)], axis=1)
    r = mod.s05_zero_variance_dims(x)
    check("返回 Python int 列表", isinstance(r, list) and all(type(i) is int for i in r), f"实际 {r!r}")
    check("整列常数的 0 号（0.1）和 2 号（3.0）被找出来；真实但很小的变化（3 号，标准差约 1e-6）不算", r == [0, 2],
          f"实际 {r}。整列 0.1 算出来的标准差是 2.8e-17 而不是 0，用 `std == 0` 会漏掉它；改用 std < tol")
    check("没有零方差列时返回空列表", mod.s05_zero_variance_dims(rng.normal(size=(50, 3))) == [], "")


@exercise(6, "同一个 episode 内的变化量")
def _():
    """检查第 6 题：同一个 episode 内的变化量，包含既有的边界和反向用例。"""
    rng = np.random.default_rng(2)
    lengths = [4, 3, 5]
    ep = np.repeat(np.arange(3), lengths)
    state = rng.normal(0, 0.1, (12, 2)) + (ep * 1000.0)[:, None]                       # 每个 episode 整体偏移 1000：跨 episode 的“变化”会非常大
    got = np.asarray(mod.s06_within_episode_deltas(state, ep))
    want = np.array([state[i + 1] - state[i] for i in range(11) if ep[i] == ep[i + 1]])
    check("个数 = 12 - 3 = 9", got.shape == (9, 2), f"实际 {got.shape}。state[1:] - state[:-1] 有 11 个，其中 2 个跨了 episode，要去掉")
    check("每一个都是同一 episode 内相邻两行之差", got.shape == want.shape and np.allclose(got, want), "用 same = episode[1:] == episode[:-1] 当掩码")
    check("没有出现几百几千的巨大跳变", got.size > 0 and np.abs(got).max() < 5, "")


@exercise(7, "分区检查：无交集、不遗漏")
def _():
    """检查第 7 题：分区检查：无交集、不遗漏，包含既有的边界和反向用例。"""
    allv = list(range(10))
    cases = [({"train": [0, 1, 2, 3, 4, 5], "val": [6, 7], "test": [8, 9]}, (True, True), "正常"),
             ({"train": [0, 1, 2, 3, 4, 5, 6], "val": [6, 7], "test": [8, 9]}, (False, True), "验证 episode 6 混进了训练集"),
             ({"train": [0, 1, 2, 3, 4, 5], "val": [6, 7], "test": [8]}, (True, False), "丢了一个测试 episode 9"),
             ({"train": [0, 1, 2, 3, 4, 5], "val": [6, 7], "test": [8, 9, 99]}, (True, False), "混进了一个不存在的 episode 99"),
             ({"train": [0, 1, 2, 3], "val": [3, 4, 5, 6, 7], "test": [8, 9]}, (False, True), "训练和验证共有 episode 3"),
             ({"train": [0, 1, 2, 3, 4, 5], "val": [6, 7, 8], "test": [8, 9]}, (False, True), "验证和测试共有 episode 8")]
    for parts, want, desc in cases:
        r = mod.s07_partition_checks(parts, allv)
        ok = isinstance(r, tuple) and len(r) == 2 and all(is_bool(v) for v in r) and tuple(bool(v) for v in r) == want
        check(f"{desc} → (disjoint, complete) = {want}", ok, f"实际 {r!r}。disjoint：三份两两交集为空；complete：三份的并集 == 全集")


# ---------------------------------------------------------------- S08 选择题
_KEYS = {"q1": "d01e0d2123c2608d", "q2": "c85dcf1566dc5c04", "q3": "2501e2fe43d858f1", "q4": "b634a8333266441f",
         "q5": "e3c6d5ddd4459209", "q6": "70425e0bfb4a573a", "q7": "16dd052a869d89a8", "q8": "89443923f22dc808"}
_WHY = {
    "q1": ("相邻帧几乎一样（状态变化只有全体标准差的 2.6%–6.2%），按帧划分会让同一条轨迹同时在训练和验证里，成绩虚高；独立的单位是 episode。",
           "想想：轨迹的第 10 帧在训练里、第 11 帧在验证里，验证题难吗？"),
    "q2": ("可复现只说明代码是确定的（同输入同输出），不说明划分合理；合理性要另外看每任务的计数、分布。", "再想想：一个糟糕的划分，换同一个种子也会得到同样糟糕的划分。"),
    "q3": ("分层保证每个任务在验证和测试里都有代表；混在一起随机分，可能某个任务在验证集里一条都没有。", "想想：如果随机分，某个任务有可能整个落在训练集里吗？"),
    "q4": ("起点可以取 0 到 L−1−H，共 L−H = 79 个；80 是常见的差一错误（把 L−H+1 当成了窗口数）。", "窗口要用到第 t 行到第 t+H 行，最后一个合法起点是哪一行？"),
    "q5": ("统计量里混进了验证集，训练阶段就“看到”了验证数据的分布，验证成绩偏好看，属于泄漏。", "真实使用时，新数据来之前你能拿到它的均值吗？"),
    "q6": ("一个永远不会失败的断言等于没有断言（比如曾写成 `... or True`）；只有故意制造错误，才能证明它真的抓得住。", "想想：如果断言永远通过，它能保护你吗？你怎么知道它不是这样？"),
    "q7": ("示教测试分区是离线数据里留出的 episode；闭环评测的测试 init 池是仿真官方初始状态划出的，两者口径不同，报告里要写清楚。", "两者的数据来源一样吗？评测方式一样吗？"),
    "q8": ("样本少，数字会晃；要说明这一点（可用按 episode 重抽样的区间），也说明只用了一个种子；不能为了好看换验证集。", "7 个 episode 的结果，换一批会不会差很多？"),
}


@exercise(8, "选择题：划分与泄漏的判断（填 QUIZ_SPLITS）")
def _():
    """检查第 8 题：选择题：划分与泄漏的判断（填 QUIZ_SPLITS），包含既有的边界和反向用例。"""
    quiz = mod.QUIZ_SPLITS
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
    print(f"\n== S{num:02d} {title}")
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
todo = [f"S{n:02d}" for n, s in status.items() if s == "todo"]
fail = [f"S{n:02d}" for n, s in status.items() if s == "fail"]
print(f"\n== 汇总：{n_pass}/{len(status)} 题通过" + (f"；未通过：{' '.join(fail)}" if fail else "") + (f"；尚未做：{' '.join(todo)}" if todo else ""))
raise SystemExit(0 if n_pass == len(status) else 1)
