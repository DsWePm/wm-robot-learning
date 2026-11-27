"""实现历史 WM v1 的空间视觉编码、因果 Transformer 和意图／动力学头；当前路线一复用其维度约定与空间编码器。

learning/reports/wm-design-overview.md（W1–W9 于 2026-11-19 按建议确定）。

序列（W1）：[任务] + 每一步 i 的 [画面 16 个 token（4×4 格，每格 PCA 128 维）, 状态 1 个, 动作 1 个]，即每步 18 个 token。
注意力（块因果）：第 i 步的画面和状态 token 能看到任务、第 0..i−1 步的全部 token、以及第 i 步的画面和状态（同一时刻的观测互相看得见）；
               第 i 步的动作 token 还能看到它自己。谁都看不到未来。
两个头（U1 的读法）：
  意图头    在第 i 步的“状态”位置读出 → 预测第 i 步的动作 a_i（示教者接下来会做什么；只在示教动作的步上算损失）。
            状态位置看得到当前画面和过去的一切，但看不到 a_i 本身。
  动力学头  在第 i 步的“动作”位置读出 → 预测第 i+1 步的观测（全部数据都算损失）。
            画面按格预测：第 j 格 = 解码器([动作位置的隐向量, 第 i 步第 j 格的隐向量])——前者带着动作和全局信息，
            后者带着这一格现在的样子，空间细节不必挤进一个向量。状态 = 解码器([动作位置, 状态位置])。
  画面的解码器两种（W6）：mse（直接回归）或 diffusion（以上面的拼接为条件、16 格一起去噪的小 Transformer）。
数值约定：输入和目标都已标准化（见 wm_data.Normalizer）；动作第 7 维夹爪是 ±1，不标准化。"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_CELLS, F_DIM, S_DIM, A_DIM = 16, 128, 8, 7
PER_STEP = N_CELLS + 2                 # 16 画面 + 状态 + 动作
IMG, STATE, ACT = 0, 1, 2              # token 类型


def block_causal_mask(n_steps):
    """(L, L) 布尔矩阵，True = 不许看。L = 1 + 18·n_steps。"""
    L = 1 + PER_STEP * n_steps
    step = torch.full((L,), -1, dtype=torch.long)
    is_act = torch.zeros(L, dtype=torch.bool)
    for i in range(n_steps):
        b = 1 + PER_STEP * i
        step[b:b + PER_STEP] = i
        is_act[b + PER_STEP - 1] = True
    q, k = step[:, None], step[None, :]
    allowed = (k < q) | ((k == q) & ~is_act[None, :]) | ((k == q) & is_act[:, None])
    allowed |= (step[None, :] == -1)                                  # 任务 token 谁都能看
    return ~allowed


def positions(n_steps):
    """各类 token 在序列里的下标：img (n,16)、state (n,)、act (n,)。"""
    base = 1 + PER_STEP * torch.arange(n_steps)
    return base[:, None] + torch.arange(N_CELLS)[None], base + N_CELLS, base + N_CELLS + 1


def mlp(d_in, d_hid, d_out):
    """按输入、隐藏和输出维度构建两层感知机。"""
    return nn.Sequential(nn.Linear(d_in, d_hid), nn.GELU(), nn.Linear(d_hid, d_out))


# ------------------------------------------------------------------ 扩散解码器（画面特征）
# 扩散采样的起点。最初写的是 1.0，评估时一步误差约 400（复制当前帧只有 0.06）：t = 1 时 ᾱ 被截到 1e-5，
# x0 = (x − √(1−ᾱ)·ε̂)/√ᾱ 把 ε̂ 约 0.008 的误差放大成约 800，10 步 DDIM 回不来。原始 DDIM 的 10 步序列从 t = 0.9 起步；
# 这里在验证分区上扫 t_max（scripts/sweep_diffusion_tmax.py），3 个种子都是 0.95 最好（见 logbook 2026-11-20）。
DIFF_TMAX = 0.95


def cosine_alpha_bar(t):
    """t ∈ [0,1] → ᾱ(t)（余弦噪声表，Nichol & Dhariwal 2021）。"""
    s = 0.008
    return torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2 / math.cos(s / (1 + s) * math.pi / 2) ** 2


def timestep_embedding(t, dim):
    """将扩散时间编码成正余弦向量，作为动力学头的时间条件。"""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * 1000 * freqs[None]
    return torch.cat([a.sin(), a.cos()], -1)


class FrameDenoiser(nn.Module):
    """16 格一起去噪：输入带噪的 (B,16,128) + 条件 (B,16,cond) + 噪声时刻 → 预测噪声 ε。2 层、宽 256 的小 Transformer。"""

    def __init__(self, cond_dim, d=256, layers=2, heads=4):
        """构建逐空间格子的条件去噪网络及扩散时间投影。"""
        super().__init__()
        self.x_in, self.c_in = nn.Linear(F_DIM, d), nn.Linear(cond_dim, d)
        self.cell = nn.Parameter(torch.zeros(N_CELLS, d))
        self.t_mlp = mlp(d, d, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, F_DIM))
        nn.init.normal_(self.cell, std=0.02)

    def forward(self, x_t, cond, t):
        """把带噪视觉、条件表示和时间嵌入相加，预测每个格子的噪声分量。"""
        h = self.x_in(x_t) + self.c_in(cond) + self.cell + self.t_mlp(timestep_embedding(t, self.cell.shape[1]))[:, None]
        return self.out(self.body(h))

    def loss(self, x0, cond, gen=None):
        """采样扩散噪声层级并计算噪声预测损失，保持历史训练的加权约定。"""
        t = torch.rand(x0.shape[0], device=x0.device, generator=gen)
        ab = cosine_alpha_bar(t).clamp(1e-5, 1.0)[:, None, None]
        eps = torch.randn(x0.shape, device=x0.device, generator=gen)
        x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        return F.mse_loss(self.forward(x_t, cond, t), eps)

    @torch.no_grad()
    def sample(self, cond, steps=10, gen=None, tmax=None):
        """DDIM（η = 0）：从纯噪声出发，从 t = tmax 走 steps 步到 t = 0。随机性只来自起始噪声。
        tmax 不能取 1：那里 ᾱ ≈ 0，由预测的噪声反推干净画面要除以 √ᾱ，噪声预测的小误差会被放大几百倍（见 DIFF_TMAX）。"""
        tmax = DIFF_TMAX if tmax is None else tmax
        B = cond.shape[0]
        x = torch.randn(B, N_CELLS, F_DIM, device=cond.device, generator=gen)
        ts = torch.linspace(tmax, 0.0, steps + 1, device=cond.device)
        for a, b in zip(ts[:-1], ts[1:]):
            ab_a, ab_b = cosine_alpha_bar(a).clamp(1e-5, 1.0), cosine_alpha_bar(b).clamp(1e-5, 1.0)
            eps = self.forward(x, cond, a.expand(B))
            x0 = (x - (1 - ab_a).sqrt() * eps) / ab_a.sqrt()
            x = ab_b.sqrt() * x0 + (1 - ab_b).sqrt() * eps
        return x


# ------------------------------------------------------------------ WM
class WorldModel(nn.Module):
    def __init__(self, d=256, layers=4, heads=4, dropout=0.1, max_steps=24, n_tasks=2, img_head="mse", target="abs"):
        """按历史变体建立空间位置编码、因果 Transformer、意图和动力学输出头。"""
        super().__init__()
        assert img_head in ("mse", "diffusion") and target in ("abs", "delta")
        self.d, self.max_steps, self.img_head, self.target = d, max_steps, img_head, target
        self.img_in, self.state_in, self.act_in = nn.Linear(F_DIM, d), nn.Linear(S_DIM, d), nn.Linear(A_DIM, d)
        self.task = nn.Embedding(n_tasks, d)
        self.cell = nn.Parameter(torch.zeros(N_CELLS, d))
        self.kind = nn.Parameter(torch.zeros(3, d))
        self.time = nn.Parameter(torch.zeros(max_steps, d))
        for p in (self.cell, self.kind, self.time):
            nn.init.normal_(p, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.intent = mlp(d, d, A_DIM)
        self.dyn_state = mlp(2 * d, d, S_DIM)
        if img_head == "mse":
            self.dyn_img = mlp(2 * d, d, F_DIM)
        else:
            self.denoiser = FrameDenoiser(2 * d)
        self.register_buffer("mask", block_causal_mask(max_steps), persistent=False)
        self.register_buffer("delta_scale", torch.tensor(1.0))                    # target = delta 时“下一帧 − 当前帧”的尺度（来自 Normalizer）

    def encode(self, feats, states, actions, task):
        """feats (B,n,16,128)、states (B,n,8)、actions (B,n,7)、task (B,) → 隐向量 h (B,L,d)。n ≤ max_steps。"""
        B, n = states.shape[:2]
        img = self.img_in(feats) + self.cell + self.kind[IMG]                         # (B,n,16,d)
        st = (self.state_in(states) + self.kind[STATE])[:, :, None]                   # (B,n,1,d)
        ac = (self.act_in(actions) + self.kind[ACT])[:, :, None]
        x = torch.cat([img, st, ac], 2) + self.time[:n, None]                          # (B,n,18,d)
        x = torch.cat([(self.task(task))[:, None], x.reshape(B, n * PER_STEP, self.d)], 1)
        L = x.shape[1]
        return self.norm(self.body(x, mask=self.mask[:L, :L]))

    def heads(self, h, n):
        """从 h 读出：意图 (B,n,7)、动力学条件 cond_img (B,n,16,2d)、下一步状态 (B,n,8)。"""
        pi, ps, pa = (p.to(h.device) for p in positions(n))
        h_img, h_s, h_a = h[:, pi], h[:, ps], h[:, pa]                                  # (B,n,16,d) (B,n,d) (B,n,d)
        intent = self.intent(h_s)
        cond_img = torch.cat([h_a[:, :, None].expand(-1, -1, N_CELLS, -1), h_img], -1)
        next_state = self.dyn_state(torch.cat([h_a, h_s], -1))
        return intent, cond_img, next_state

    def img_from_cond(self, cond_img, feats_now, steps=10, gen=None, tmax=None):
        """动力学头的画面输出：mse 直接回归；diffusion 采样一次。target = delta 时加回当前帧。"""
        if self.img_head == "mse":
            out = self.dyn_img(cond_img)
        else:
            sh = cond_img.shape
            out = self.denoiser.sample(cond_img.reshape(-1, N_CELLS, sh[-1]), steps, gen, tmax).reshape(*sh[:-1], F_DIM)
        return out * self.delta_scale + feats_now if self.target == "delta" else out

    def loss(self, batch, lam=1.0, gen=None):
        """教师强制：一次前向，所有位置同时算损失。batch 来自 wm_data.WindowSampler。"""
        f, s, a, task = batch["feats"], batch["states"], batch["actions"], batch["task"]
        n = s.shape[1]
        h = self.encode(f, s, a, task)
        intent, cond_img, next_state = self.heads(h, n)
        tm, im = batch["trans_mask"], batch["intent_mask"]                              # (B,n) 布尔
        tgt_img = (f[:, 1:] - f[:, :-1]) / self.delta_scale if self.target == "delta" else f[:, 1:]
        sel = tm[:, :-1]
        l_state = F.mse_loss(next_state[:, :-1][sel], s[:, 1:][sel])
        if self.img_head == "mse":
            l_img = F.mse_loss(self.dyn_img(cond_img[:, :-1][sel]), tgt_img[sel])
        else:
            l_img = self.denoiser.loss(tgt_img[sel], cond_img[:, :-1][sel], gen)
        l_int = F.mse_loss(intent[im], a[im]) if im.any() else intent.sum() * 0
        total = l_img + l_state + lam * l_int
        return total, {"img": l_img.detach(), "state": l_state.detach(), "intent": l_int.detach()}

    # -------------------------------------------------------------- 往前想（滚动预测）
    @torch.no_grad()
    def rollout(self, feats, states, actions_ctx, task, k, future_actions=None, diff_steps=10, gen=None, grip_sign=True):
        """给定上下文（feats (B,h,16,128)、states (B,h,8)、actions_ctx (B,h−1,7)：上下文里已经执行过的动作），
        往后预测 k 步。future_actions (B,k,7) 给出时 = 给定动作的动力学（反事实测试用）；None 时 = 路 A：
        每一步先用意图头提出动作（夹爪取符号），再用动力学头预测下一步。上下文超过 max_steps 时只保留最近的。
        返回 feats (B,k,16,128)、states (B,k,8)、actions (B,k,7)（实际用的动作）。"""
        F_, S_, A_ = feats, states, actions_ctx
        out_f, out_s, out_a = [], [], []
        for i in range(k):
            acts = torch.cat([A_, S_.new_zeros(S_.shape[0], 1, A_DIM)], 1)          # 最新一步的动作位置先占位
            keep = min(self.max_steps, S_.shape[1])
            f_, s_, a_ = F_[:, -keep:], S_[:, -keep:], acts[:, -keep:]
            if future_actions is not None:
                a_now = future_actions[:, i]
            else:
                h = self.encode(f_, s_, a_, task)
                a_now = self.heads(h, keep)[0][:, -1]
                if grip_sign:
                    a_now = torch.cat([a_now[:, :6], torch.where(a_now[:, 6:] > 0, 1.0, -1.0)], -1)
            a_[:, -1] = a_now
            h = self.encode(f_, s_, a_, task)
            _, cond_img, next_state = self.heads(h, keep)
            nf = self.img_from_cond(cond_img[:, -1:], f_[:, -1:], diff_steps, gen)[:, 0]
            ns = next_state[:, -1]
            out_f.append(nf); out_s.append(ns); out_a.append(a_now)
            F_, S_, A_ = torch.cat([F_, nf[:, None]], 1), torch.cat([S_, ns[:, None]], 1), torch.cat([A_, a_now[:, None]], 1)
        return torch.stack(out_f, 1), torch.stack(out_s, 1), torch.stack(out_a, 1)
