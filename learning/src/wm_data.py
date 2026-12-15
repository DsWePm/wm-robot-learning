"""加载 D4 空间特征缓存，组装回放序列、标准化数据并采样带有效掩码的时间窗口。

数据来源：wm-robot-lab/data/wm_features/（encode_wm_features.py 生成）：
  wm_store.npz        feats (N,16,128) float16（固定 PCA 后的空间特征）、states (N,8)、actions (N,7)（第 r 行 = 在第 r 帧执行的动作；
                      每条轨迹最后一帧没有动作，是 NaN）、success、objects（物体位置，只用于诊断）
  wm_store_index.csv  每条轨迹一行：kind = replay / bc_prefix / branch，row、length；分支还有 point_src、t、branch_kind 等。
序列：
  replay      示教重放的全部帧；动作是示教动作 → 意图标签全部有效。
  bc_prefix   BC 前缀（先“不动”10 步再 BC 跑一段）；动作不是示教 → 意图标签全部掩掉。
  branch      前缀（来源轨迹的第 0..t−1 帧）+ 分支的 49 帧（分支点 + 48 步）。前缀来自 replay 时意图有效；
              分支部分只有“重放点的对照分支”的前 16 步是示教动作（意图有效），其余（扰动块、BC 接续）都掩掉（U9）。
窗口：长 T = H + k = 24 步。replay、bc_prefix 取全部起点（短于 T 的在末尾补齐并掩掉）；
      branch 的起点限定在 [t − H, 末尾 − T]：窗口至少带着分支点前的 H 步历史，并且落在分支里——不重复取前缀那段。"""
import csv
from pathlib import Path

import numpy as np
import torch

STORE = Path("/home/denni/Job/wm-robot-lab/data/wm_features")
TASK_INDEX = {34: 0, 38: 1}


class Normalizer:
    """画面特征：PCA 坐标已经以训练集均值为中心，整体除以一个标量 img_scale（保持各方向的相对大小，误差仍对应原特征空间的距离）；
    状态：每维减均值除标准差；动作：前 6 维同状态，夹爪（第 7 维）原样 ±1；
    delta_scale：target = delta 时，“下一帧 − 当前帧”（已标准化的画面）再除以它。全部只用训练分区的帧计算。"""

    def __init__(self, img_scale, s_mean, s_std, a_mean, a_std, delta_scale):
        """保存视觉缩放系数和训练集状态／动作统计量，供统一归一化与还原使用。"""
        self.img_scale, self.delta_scale = float(img_scale), float(delta_scale)
        self.s_mean, self.s_std = np.asarray(s_mean, np.float32), np.asarray(s_std, np.float32)
        self.a_mean, self.a_std = np.asarray(a_mean, np.float32), np.asarray(a_std, np.float32)

    @classmethod
    def fit(cls, feats, states, actions, next_ok):
        """只由指定训练序列拟合状态与动作统计量，夹爪维不做尺度标准化。"""
        f = feats.astype(np.float32)
        img_scale = float(np.sqrt((f ** 2).mean()))
        d = (f[1:][next_ok] - f[:-1][next_ok]) / img_scale
        a = actions[~np.isnan(actions).any(1)]
        a_mean, a_std = a.mean(0), a.std(0) + 1e-6
        a_mean[6], a_std[6] = 0.0, 1.0
        return cls(img_scale, states.mean(0), states.std(0) + 1e-6, a_mean, a_std, float(np.sqrt((d ** 2).mean())))

    def state_dict(self):
        """把标准化统计量导出为可保存和复用的状态字典。"""
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in vars(self).items()}

    @classmethod
    def from_state_dict(cls, d):
        """从权重文件中的标准化状态恢复配置。"""
        return cls(d["img_scale"], d["s_mean"], d["s_std"], d["a_mean"], d["a_std"], d["delta_scale"])

    def to_torch(self, dev):
        """将标准化参数转换到指定设备的浮点张量。"""
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
        return {"img_scale": self.img_scale, "s_mean": t(self.s_mean), "s_std": t(self.s_std), "a_mean": t(self.a_mean), "a_std": t(self.a_std)}


def load_store(store=STORE):
    """加载空间特征、状态、动作缓存与序列索引，返回数组及元数据。"""
    with (store / "wm_store_index.csv").open(encoding="utf-8", newline="") as stream:
        idx = list(csv.DictReader(stream))
    for r in idx:
        r["row"], r["length"], r["task"], r["episode"] = int(r["row"]), int(r["length"]), int(r["task"]), int(r["episode"])
        if r["kind"] == "branch":
            r["t"], r["point"] = int(r["t"]), int(r["point"])
    with np.load(store / "wm_store.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}, idx


def build_sequences(idx, splits, kinds):
    """返回序列列表：rows（帧在 store 里的行号）、intent（每步动作是不是示教）、task、元信息。"""
    by_name = {(r["task"], r["episode"], r["name"]): r for r in idx}
    seqs = []
    for r in idx:
        if r["split"] not in splits or r["kind"] not in kinds:
            continue
        rows = np.arange(r["row"], r["row"] + r["length"])
        if r["kind"] == "replay":
            intent, start_lo = np.ones(len(rows), bool), 0
        elif r["kind"] == "bc_prefix":
            intent, start_lo = np.zeros(len(rows), bool), 0
        else:
            src = by_name[(r["task"], r["episode"], "replay" if r["point_src"] == "replay" else "bc_prefix")]
            t = r["t"]
            pre = np.arange(src["row"], src["row"] + t)
            br_int = np.zeros(len(rows), bool)
            if r["point_src"] == "replay" and r["branch_kind"] == "control":
                br_int[:16] = True
            intent = np.concatenate([np.full(t, r["point_src"] == "replay"), br_int])
            rows = np.concatenate([pre, rows])
            start_lo = t                                     # 真正的起点下限 = t − H，由取窗口时减去 H
        seqs.append({"rows": rows, "intent": intent, "task": TASK_INDEX[r["task"]], "meta": r, "branch_t": start_lo if r["kind"] == "branch" else None})
    return seqs


def window_list(seqs, T, H):
    """按序列长度和历史要求枚举窗口起点，禁止跨序列取样。"""
    out = []
    for si, s in enumerate(seqs):
        n = len(s["rows"])
        lo = max(0, s["branch_t"] - H) if s["branch_t"] is not None else 0
        hi = max(lo, n - T)
        out += [(si, st) for st in range(lo, hi + 1)]
    return np.array(out, dtype=np.int64)


class WindowSampler:
    """把序列放进 GPU 上的补齐矩阵，按 (序列, 起点) 一次取一批窗口。"""

    def __init__(self, store, seqs, norm, T=24, H=8, dev="cuda"):
        """缓存序列数组、任务编号与采样起点，并准备设备上的标准化张量。"""
        self.T, self.H, self.dev, self.seqs = T, H, dev, seqs
        self.windows = window_list(seqs, T, H)
        maxlen = max(len(s["rows"]) for s in seqs) + T
        R = np.full((len(seqs), maxlen), -1, np.int64)
        I = np.zeros((len(seqs), maxlen), bool)
        for i, s in enumerate(seqs):
            R[i, :len(s["rows"])], I[i, :len(s["intent"])] = s["rows"], s["intent"]
        self.R, self.I = torch.as_tensor(R, device=dev), torch.as_tensor(I, device=dev)
        self.task = torch.as_tensor([s["task"] for s in seqs], device=dev)
        nt = norm.to_torch(dev)
        self.feats = torch.as_tensor(store["feats"], device=dev)                       # float16，用时再标准化
        self.img_scale = nt["img_scale"]
        st = torch.as_tensor(store["states"], device=dev)
        self.states = (st - nt["s_mean"]) / nt["s_std"]
        ac = torch.as_tensor(store["actions"], device=dev)
        self.act_ok = ~torch.isnan(ac).any(1)
        self.actions = torch.nan_to_num((ac - nt["a_mean"]) / nt["a_std"], nan=0.0)

    def __len__(self):
        """返回可供训练或验证的窗口数量。"""
        return len(self.windows)

    def batch(self, widx, *, window_size=None):
        """按窗口编号读取并标准化数据，同时提供帧、转移和历史的有效位置掩码。"""
        w = torch.as_tensor(self.windows[widx], device=self.dev)
        size = self.T if window_size is None else window_size
        cols = w[:, 1:2] + torch.arange(size, device=self.dev)[None]
        before_start = cols < 0
        cols = cols.clamp_min(0)
        rows = self.R[w[:, :1], cols].masked_fill(before_start, -1)                    # (B,T)，−1 = 补齐
        ok = rows >= 0
        r = rows.clamp(min=0)
        feats = self.feats[r].float() / self.img_scale * ok[..., None, None]
        states = self.states[r] * ok[..., None]
        act_ok = self.act_ok[r] & ok
        actions = self.actions[r] * act_ok[..., None]
        trans = act_ok.clone()
        trans[:, :-1] &= ok[:, 1:]
        trans[:, -1] = False
        intent = self.I[w[:, :1], cols] & act_ok
        return {"feats": feats, "states": states, "actions": actions, "task": self.task[w[:, 0]],
                "trans_mask": trans, "intent_mask": intent, "rows": rows}


def make_normalizer(store, idx):
    """只用训练分区的帧（每帧一次）。next_ok：同一条轨迹里相邻的两帧（算 delta 用）。"""
    tr = [r for r in idx if r["split"] == "train"]
    rows = np.concatenate([np.arange(r["row"], r["row"] + r["length"]) for r in tr])
    nxt = np.concatenate([np.r_[np.ones(r["length"] - 1, bool), False] for r in tr])
    f = store["feats"][rows]
    return Normalizer.fit(f, store["states"][rows], store["actions"][rows], nxt[:-1])
