"""读取示教表，按完整回合划分数据，建立不跨回合的窗口并计算训练集统计量。

约定（与 reports/data-audit.md 一致）：
- 每个 episode 的第 t 行 = (s_t, a_t)；单步转移是 (s_t, a_t) -> s_{t+1}，最后一行的动作没有下一个状态，不参与。
- 长度为 H 的窗口从第 t 行开始：状态取 s_t .. s_{t+H}（H+1 个），动作取 a_t .. a_{t+H-1}（H 个）。
  所以窗口要求 t..t+H 这些行都在同一个 episode 里；H=1 即单步转移。
- 划分以 episode 为单位，不以帧为单位。"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("/home/denni/Job/wm-robot-lab/data/libero_demonstrations/lerobot_libero")
TASK_IDS = (34, 38)
EPS = 1e-6        # 标准化时加在标准差上，防止零方差维度除以零


@dataclass
class EpisodeTable:
    state: np.ndarray       # (N, 8)
    action: np.ndarray      # (N, 7)
    episode: np.ndarray     # (N,)
    frame: np.ndarray       # (N,)
    task: np.ndarray        # (N,)
    first_row: dict         # episode_id -> 该 episode 第一行在表里的位置
    length: dict            # episode_id -> 帧数

    def episodes_by_task(self):
        """把表中回合按任务编号分组，返回各任务排序后的回合列表。"""
        out = {}
        for e in self.length:
            out.setdefault(int(self.task[self.first_row[e]]), []).append(int(e))
        return {t: sorted(v) for t, v in out.items()}


def load_table(data_dir=DATA_DIR, task_ids=TASK_IDS):
    """加载指定任务的示教表，按回合与帧排序并建立每个回合的行号索引。"""
    df = pd.concat([pd.read_parquet(p) for p in sorted((Path(data_dir) / "data").rglob("*.parquet"))], ignore_index=True)
    df = df[df.task_index.isin(task_ids)].sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    episode = df.episode_index.to_numpy()
    frame = df.frame_index.to_numpy()
    first_row, length = {}, {}
    for e in np.unique(episode):
        rows = np.where(episode == e)[0]
        assert (np.diff(rows) == 1).all(), f"episode {e} 的行不连续"
        assert (frame[rows] == np.arange(len(rows))).all(), f"episode {e} 的 frame_index 不是 0..L-1"
        first_row[int(e)], length[int(e)] = int(rows[0]), int(len(rows))
    return EpisodeTable(
        state=np.stack(df["observation.state"].to_numpy()).astype(np.float64),
        action=np.stack(df["action"].to_numpy()).astype(np.float64),
        episode=episode, frame=frame, task=df.task_index.to_numpy(),
        first_row=first_row, length=length)


def split_episodes(episodes_by_task, seed=7, val_frac=0.15, test_frac=0.15):
    """每个任务分别随机划分（任务分层）；每任务至少 1 个验证、1 个测试 episode。"""
    rng = np.random.default_rng(seed)
    out = {}
    for task in sorted(episodes_by_task):
        eps = np.array(sorted(episodes_by_task[task]))
        rng.shuffle(eps)
        n = len(eps)
        n_val, n_test = max(1, round(val_frac * n)), max(1, round(test_frac * n))
        out[task] = {"test": sorted(int(e) for e in eps[:n_test]),
                     "val": sorted(int(e) for e in eps[n_test:n_test + n_val]),
                     "train": sorted(int(e) for e in eps[n_test + n_val:])}
    return out


def window_starts(table, episodes, horizon):
    """返回窗口起点（在表中的行号）：对每个 episode，t = 0 .. L-1-horizon；长度不足的 episode 不产生窗口。"""
    starts = []
    for e in sorted(int(x) for x in episodes):
        r0, L = table.first_row[e], table.length[e]
        if L > horizon:
            starts.append(r0 + np.arange(0, L - horizon))
    return np.concatenate(starts) if starts else np.zeros(0, dtype=int)


def get_window(table, row, horizon):
    """取起点 row 的窗口：states (H+1, 8)、actions (H, 7)；若越界或跨 episode 立即报错。"""
    end = row + horizon
    assert end < len(table.episode), "窗口越过表的末尾"
    assert table.episode[row] == table.episode[end], "窗口跨 episode"
    assert table.frame[end] - table.frame[row] == horizon
    return table.state[row:end + 1], table.action[row:end]


def episodes_digest(episodes):
    """对排序后的回合编号计算摘要，用于检查数据划分是否发生变化。"""
    return hashlib.sha256(json.dumps(sorted(int(e) for e in episodes)).encode()).hexdigest()


def compute_stats(table, episodes):
    """只用给定 episode（应为训练分区）的帧计算均值与标准差；delta 为单步状态变化 s_{t+1}-s_t。"""
    eps = set(int(e) for e in episodes)
    in_part = np.isin(table.episode, list(eps))
    S, A = table.state[in_part], table.action[in_part]
    nxt = np.zeros(len(table.episode), dtype=bool)
    nxt[:-1] = (table.episode[:-1] == table.episode[1:]) & in_part[:-1]       # 行 i 与 i+1 同属一个（分区内的）episode
    D = (table.state[1:] - table.state[:-1])[nxt[:-1]]
    stat = lambda x: {"mean": x.mean(0).tolist(), "std": x.std(0).tolist()}
    zero = lambda x: [int(i) for i in np.where(x.std(0) < 1e-12)[0]]
    return {"state": stat(S), "action": stat(A), "delta_state": stat(D),
            "zero_variance_dims": {"state": zero(S), "action": zero(A), "delta_state": zero(D)},
            "n_frames": int(len(S)), "n_transitions": int(len(D)), "n_episodes": len(eps),
            "episodes_sha256": episodes_digest(eps), "eps": EPS}


def normalize(x, mean, std, eps=EPS):
    """按给定均值和标准差进行标准化，加入小量避免除零。"""
    return (x - np.asarray(mean)) / (np.asarray(std) + eps)
