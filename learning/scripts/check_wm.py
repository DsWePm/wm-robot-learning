"""检查历史 WM v1 的因果掩码、窗口、教师强制、各输出头及损失接口。

cd ~/Job/wm-robot-lab
  bash scripts/run.sh python ~/Job/learning/scripts/check_wm.py

1. 块因果掩码：同一步的画面、状态互相看得见；看不到同一步的动作（动作 token 自己除外）；看不到下一步的任何 token。
2. 因果性（随机初始化的模型上做）：改未来的帧或动作 → 第 i 步的意图、动力学输出都不变；
   改第 i 步的动作 → 第 i 步的意图不变、动力学变；改第 i 步的画面 → 第 i 步的意图变。
3. 窗口与意图标签：分支窗口的起点 ≥ 分支点 − H；重放点的对照分支只有块内 16 步是示教动作；BC 前缀全部掩掉。
4. 标准化：夹爪动作原样 ±1；训练集上状态标准化后均值≈0、标准差≈1。
5. 滚动预测的第 1 步 = 教师强制下同一位置的预测（同一个模型、同样的输入）。"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/denni/Job/learning/src")
import wm_data as wd
import world_model as wmm

ok_all = True


def check(name, cond, detail=""):
    """检查给定条件并记录结果；失败时保留诊断提示。"""
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'通过' if cond else '失败'}] {name} {detail}")


def main():
    """组织本文件执行流程：检查历史 WM v1 的因果掩码、窗口、教师强制、各输出头及损失接口。"""
    torch.manual_seed(0)
    # 1. 掩码
    n = 3
    M = wmm.block_causal_mask(n)
    pi, ps, pa = wmm.positions(n)
    see = lambda q, k: not bool(M[q, k])
    check("1a 画面 token 看得见同一步的状态", see(int(pi[1, 0]), int(ps[1])))
    check("1b 状态看得见同一步的所有画面格", all(see(int(ps[1]), int(c)) for c in pi[1]))
    check("1c 状态看不见同一步的动作", not see(int(ps[1]), int(pa[1])))
    check("1d 画面看不见同一步的动作", not see(int(pi[1, 5]), int(pa[1])))
    check("1e 动作看得见同一步的画面、状态和自己", see(int(pa[1]), int(pi[1, 15])) and see(int(pa[1]), int(ps[1])) and see(int(pa[1]), int(pa[1])))
    check("1f 动作看不见下一步", not see(int(pa[1]), int(pi[2, 0])) and not see(int(pa[1]), int(ps[2])))
    check("1g 都看得见任务 token 和上一步的动作", see(int(pi[2, 3]), 0) and see(int(ps[2]), int(pa[1])))

    # 2. 因果性
    for head in ("mse", "diffusion"):
        model = wmm.WorldModel(d=64, layers=2, heads=4, dropout=0.0, max_steps=6, img_head=head).eval()
        B, n = 2, 6
        f, s, a = torch.randn(B, n, 16, 128), torch.randn(B, n, 8), torch.randn(B, n, 7)
        task = torch.tensor([0, 1])
        i = 2

        def out(f, s, a):
            """取指定时间位置的编码、意图及动力学输出，用于检查未来输入是否影响过去预测。"""
            h = model.encode(f, s, a, task)
            it, cond, ns = model.heads(h, n)
            return it[:, i], cond[:, i], ns[:, i]

        base = out(f, s, a)
        f2, s2, a2 = f.clone(), s.clone(), a.clone()
        f2[:, i + 1:] += 5; s2[:, i + 1:] += 5; a2[:, i + 1:] += 5
        o = out(f2, s2, a2)
        check(f"2a[{head}] 改未来 → 第 i 步意图、动力学都不变", all(torch.allclose(x, y, atol=1e-5) for x, y in zip(base, o)))
        a3 = a.clone(); a3[:, i] += 5
        o = out(f, s, a3)
        check(f"2b[{head}] 改第 i 步动作 → 意图不变、动力学变", torch.allclose(base[0], o[0], atol=1e-5) and not torch.allclose(base[1], o[1], atol=1e-3)
              and not torch.allclose(base[2], o[2], atol=1e-3))
        f4 = f.clone(); f4[:, i, 7] += 5
        o = out(f4, s, a)
        check(f"2c[{head}] 改第 i 步的一个画面格 → 意图变", not torch.allclose(base[0], o[0], atol=1e-3))

    # 3. 窗口与意图标签
    store, idx = wd.load_store()
    seqs = wd.build_sequences(idx, {"train"}, ("replay", "bc_prefix", "branch"))
    W = wd.window_list(seqs, 24, 8)
    br = [i for i, s in enumerate(seqs) if s["meta"]["kind"] == "branch"]
    starts_ok = all(st >= max(0, seqs[si]["meta"]["t"] - 8) for si, st in W if seqs[si]["meta"]["kind"] == "branch")
    check("3a 分支窗口起点 ≥ t − H", starts_ok)
    ends_ok = all(st + 24 <= len(seqs[si]["rows"]) for si, st in W if seqs[si]["meta"]["kind"] == "branch")
    check("3b 分支窗口不超出序列末尾", ends_ok)
    ctrl = [seqs[i] for i in br if seqs[i]["meta"]["branch_kind"] == "control" and seqs[i]["meta"]["point_src"] == "replay"]
    c = ctrl[0]; t = c["meta"]["t"]
    check("3c 重放点对照分支：前缀 t 步 + 块内 16 步是示教，之后掩掉", c["intent"][:t + 16].all() and not c["intent"][t + 16:].any(), f"(t={t})")
    tr_ = [seqs[i] for i in br if seqs[i]["meta"]["branch_kind"] == "translate" and seqs[i]["meta"]["point_src"] == "replay"][0]
    check("3d 重放点平移分支：只有前缀是示教", tr_["intent"][:tr_["meta"]["t"]].all() and not tr_["intent"][tr_["meta"]["t"]:].any())
    bcs = [seqs[i] for i in br if seqs[i]["meta"]["point_src"] == "bc"]
    check("3e BC 点的分支：全部掩掉", not any(s["intent"].any() for s in bcs))
    check("3f BC 前缀：全部掩掉", not any(s["intent"].any() for s in seqs if s["meta"]["kind"] == "bc_prefix"))
    # 分支序列拼接：前缀最后一帧的下一帧 = 分支第 0 帧，状态与来源轨迹第 t 帧逐位相同（D4 已核对，这里再核一次拼接下标）
    src = {(r["task"], r["episode"], r["name"]): r for r in idx}
    bad = 0
    for i in br[:200]:
        m = seqs[i]["meta"]; rows = seqs[i]["rows"]
        sr = src[(m["task"], m["episode"], "replay" if m["point_src"] == "replay" else "bc_prefix")]
        bad += not np.array_equal(store["states"][rows[m["t"]]], store["states"][sr["row"] + m["t"]])
    check("3g 拼接：分支第 0 帧状态 = 来源轨迹第 t 帧（抽 200 条）", bad == 0, f"(不一致 {bad})")

    # 4. 标准化
    norm = wd.make_normalizer(store, idx)
    check("4a 夹爪动作不标准化", norm.a_mean[6] == 0 and norm.a_std[6] == 1)
    samp = wd.WindowSampler(store, seqs, norm, 24, 8, "cpu")
    b = samp.batch(np.arange(0, len(samp), 97))
    sv = b["states"][b["rows"] >= 0]
    check("4b 状态标准化后均值≈0、标准差≈1（抽样窗口）", sv.mean(0).abs().max() < 0.3 and (sv.std(0) - 1).abs().max() < 0.3,
          f"(均值最大 {sv.mean(0).abs().max():.2f}，标准差偏差最大 {(sv.std(0) - 1).abs().max():.2f})")
    g = b["actions"][..., 6][b["intent_mask"]]
    check("4c 示教步的夹爪动作只取 ±1", bool(((g == 1) | (g == -1)).all()))
    print(f"    img_scale {norm.img_scale:.3f}，delta_scale {norm.delta_scale:.4f}（复制上一帧的一步误差 = delta_scale² = {norm.delta_scale ** 2:.4f}）")

    # 5. 滚动第 1 步 = 教师强制
    model = wmm.WorldModel(d=64, layers=2, heads=4, dropout=0.0, max_steps=24).eval()
    b = samp.batch(np.array([0, 1, 2]))
    h = model.encode(b["feats"][:, :9], b["states"][:, :9], b["actions"][:, :9], b["task"])
    _, cond, ns = model.heads(h, 9)
    tf_img, tf_s = model.dyn_img(cond[:, 8]), ns[:, 8]
    rf, rs, _ = model.rollout(b["feats"][:, :9], b["states"][:, :9], b["actions"][:, :8], b["task"], 1, future_actions=b["actions"][:, 8:9])
    check("5 滚动第 1 步 = 教师强制同一位置", torch.allclose(rf[:, 0], tf_img, atol=1e-5) and torch.allclose(rs[:, 0], tf_s, atol=1e-5))
    print("全部通过" if ok_all else "有失败项")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
