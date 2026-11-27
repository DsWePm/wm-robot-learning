"""对比历史世界模型连续训练与暂停续训，检查参数和曲线是否一致。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/check_wm_resume.py [--variant mse] [--variant diffusion]

做法（每个变体）：在临时目录里训 200 步（每 50 步验证一次）三次，都打开“确定性算法”（--deterministic）：
  A 一口气训完；B 在第 120 步（不是验证步，训练损失的累加只累了一半）收到暂停 → 退出码 75、留下续训文件 → 再启动接着训完；
  C 再一口气训一次，量出“同样的训练跑两次差多少”（底线）。
为什么要确定性算法：默认情况下显卡上有些运算（例如并行求和、注意力的反向）的顺序不固定，同样的训练跑两次权重就差约 5e-4；
少恢复 dropout 的随机数这类错误造成的差别也是这个量级，会被淹没（实测：不开确定性时这种改坏的版本抓不到）。
打开后底线是 0，续训必须逐位相同。
通过的标准：B 与 A 的差别不超过 C 与 A 的差别（再加一点点余量）——比较最好权重、意图最好权重、每段训练损失、每次验证损失；
并且退出码、续训文件的留与删、最好的步数、曲线的验证步都对。监视数据写到临时目录，不会出现在监视网页上。
早停计数在 200 步内一直是 0，比结果看不出恢复没恢复，所以另做一份把计数改成 3 的续训文件（D），看续训时读到的是不是 3。
本检查自己也核对过：故意改坏续训（每次少恢复一样：优化器、学习率进度、取样随机数、dropout 随机数、训练损失累加、早停计数），
6 种都被抓到（见 logbook 2026-11-20）。"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

TRAIN = os.environ.get("WM_TRAIN_SCRIPT", "/home/denni/Job/learning/scripts/train_wm.py")   # 可换成故意改坏的版本，验证本检查能抓到


def run(args, out, mon, expect):
    """在指定独立监视目录启动续训检查命令，并传入确定性环境设置。"""
    env = dict(os.environ, RUN_MONITOR_DIR=str(mon), CUBLAS_WORKSPACE_CONFIG=":4096:8")
    env.pop("RUN_MONITOR_QUEUE", None)
    p = subprocess.run([sys.executable, TRAIN, *args, "--max-steps", "200", "--out", str(out), "--deterministic"],
                       env=env, capture_output=True, text=True)
    if p.returncode != expect:
        print(p.stdout[-2000:], p.stderr[-3000:])
        raise SystemExit(f"退出码 {p.returncode}，应该是 {expect}：{args}")
    return p.stdout


def max_diff(a, b):
    """返回两份模型状态逐参数的最大绝对差。"""
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a)


def curve(path):
    """读取 CSV 曲线的列名和数据行。"""
    rows = [line.split(",") for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return rows[0], rows[1:]


def check(variant, root):
    """检查给定条件并记录结果；失败时保留诊断提示。"""
    out, mon = root / variant, root / f"mon_{variant}"
    base = ["--variant", variant, "--seed", "0"]
    run(base + ["--tag", "_A"], out, mon, 0)
    s = run(base + ["--tag", "_B", "--pause-at", "120"], out, mon, 75)
    res = out / "resume" / f"{variant}_seed0_B.pt"
    ok = True

    def say(cond, msg):
        """记录一次续训一致性断言及其失败原因。"""
        nonlocal ok
        ok &= bool(cond)
        print(("  通过  " if cond else "  不通过") + msg)

    say(res.exists() and "已暂停：第 120 步" in s, "第 120 步暂停：退出码 75，留下续训文件")
    rs = torch.load(res, map_location="cpu", weights_only=False)                    # 早停计数：200 步内一直是 0，比结果看不出恢复没恢复，
    rs["loop"]["bad"] = 3                                                             # 所以另做一份把计数改成 3 的续训文件（D），看续训后是不是 3
    torch.save(rs, out / "resume" / f"{variant}_seed0_D.pt")
    s = run(base + ["--tag", "_B"], out, mon, 0)
    say("从第 120 步接着训" in s, "再启动时从第 120 步接着训")
    say(not res.exists(), "训完后续训文件已删除")
    s = run(base + ["--tag", "_D"], out, mon, 0)
    say(f"早停计数 3/{rs['cfg']['train']['patience']}" in s, "早停计数也恢复了（续训文件里改成 3，续训时读到 3）")
    run(base + ["--tag", "_C"], out, mon, 0)
    ck = {t: torch.load(out / "ckpt" / f"{variant}_seed0_{t}.pt", map_location="cpu", weights_only=False) for t in "ABC"}
    ib = {t: torch.load(out / "ckpt" / f"{variant}_seed0_{t}_intentbest.pt", map_location="cpu", weights_only=False) for t in "ABC"}
    cv = {t: curve(out / "curves" / f"{variant}_seed0_{t}.csv") for t in "ABC"}
    cols = cv["A"][0]

    def col_diff(x, y, name):
        """比较指定两份曲线在某个指标列上的最大绝对差。"""
        i = cols.index(name)
        return max(abs(float(r[i]) - float(q[i])) for r, q in zip(cv[x][1], cv[y][1]))

    tests = [("最好权重", lambda x, y: max_diff(ck[x]["state_dict"], ck[y]["state_dict"])),
             ("意图最好权重", lambda x, y: max_diff(ib[x]["state_dict"], ib[y]["state_dict"])),
             ("每段训练损失（含跨暂停的那一段）", lambda x, y: col_diff(x, y, "train_total")),
             ("每次验证损失", lambda x, y: col_diff(x, y, "val_total"))]
    for name, f in tests:
        d_ab, d_ac = f("A", "B"), f("A", "C")
        say(d_ab <= max(1.5 * d_ac, 1e-6), f"{name}：暂停续训 vs 一口气 {d_ab:.1e}，两次一口气之间（底线）{d_ac:.1e}")
    say(ck["A"]["best_step"] == ck["B"]["best_step"] and ck["A"]["steps_run"] == ck["B"]["steps_run"], "最好的步数、总步数一样")
    say([r[0] for r in cv["A"][1]] == [r[0] for r in cv["B"][1]], "曲线的验证步一样（暂停前后都在）")
    return ok


def main():
    """组织本文件执行流程：对比历史世界模型连续训练与暂停续训，检查参数和曲线是否一致。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", default=[])
    a = ap.parse_args()
    ok = True
    with tempfile.TemporaryDirectory() as d:
        for v in a.variant or ["mse", "diffusion"]:
            print(f"== {v}", flush=True)
            ok &= check(v, Path(d))
    print("全部通过" if ok else "有不通过的")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
