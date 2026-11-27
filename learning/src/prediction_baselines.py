"""实现复制与岭回归的一步预测基线，包括训练集标准化、按回合交叉验证和误差统计。

任务：已知 (z_t, s_t, a_t)，预测下一步的 (z_{t+1}, s_{t+1})。
  z = 冻结 ResNet18 的 512 维视觉特征（d2-h5 缓存），s = 8 维机器人状态，a = 7 维动作。
  转移 = 同一个 episode 里相邻的两行 (t, t+1)，索引沿用 d2-h4 的 data_windows.window_starts(horizon=1)。

两个基线（后面所有世界模型都要先打败它们）：
  1. 复制：预测"下一步和这一步一样"，即 ẑ_{t+1}=z_t、ŝ_{t+1}=s_t。它什么都没学，量出的是"不预测"的误差。
  2. 线性残差回归：用 [z_t, s_t, a_t] 线性地预测"变化量" Δz=z_{t+1}-z_t、Δs=s_{t+1}-s_t，
     再加回去 ẑ_{t+1}=z_t+Δẑ。带 L2 正则（岭回归），截距不惩罚。
     预测变化量而不是下一步本身：变化量小、好学，而且"全预测 0"正好退化成复制基线，两者可以直接比较。

统一约定（两个基线必须一致，否则比较没有意义）：
  - 同一批验证转移、同一套单位：误差除以训练分区里该量自己的标准差（z 的每一维除以训练 z 的标准差，状态同理）；
  - 所有均值/标准差只用训练分区的 episode 计算；测试分区在这一步完全不碰；
  - 岭回归的正则强度 λ 用"训练 episode 内部的分组交叉验证"选，不用验证集挑（验证集只用来报告）；
  - 为了让"latent"和"state"分开报告，Δz 和 Δs 各拟合一个岭回归（输入相同，λ 各自选）。"""
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import data_windows as dw

FEATURE_DIR = Path("/home/denni/Job/wm-robot-lab/data/features")
CAMERAS = {"image": "agentview", "image2": "wrist"}
EPS = dw.EPS


# ------------------------------------------------------------------ 数据：特征与转移
def load_feature_rows(table, camera, episodes, feature_dir=FEATURE_DIR):
    """把缓存的特征摆成与表 (table) 的行一一对应的矩阵 (N, 512)。

    只填 `episodes` 里的 episode，其余行填 NaN——这样万一误用了没加载的 episode（例如测试分区），
    结果会是 NaN，会被"有限值"检查立刻抓住，而不是悄悄算出一个数。
    """
    rows = np.full((len(table.episode), 512), np.nan)
    for e in sorted(int(x) for x in episodes):
        f = np.load(Path(feature_dir) / f"{camera}_ep{e:04d}.npz")
        z = f["features"].astype(np.float64)
        assert z.shape[0] == table.length[e], f"episode {e}：特征 {z.shape[0]} 帧 != 表里 {table.length[e]} 帧"
        assert (f["frame_index"] == np.arange(z.shape[0])).all() and int(f["episode_index"]) == e
        rows[table.first_row[e]: table.first_row[e] + table.length[e]] = z
    return rows


@dataclass
class Transitions:
    z: np.ndarray          # (n, 512)  z_t
    z_next: np.ndarray     # (n, 512)  z_{t+1}
    s: np.ndarray          # (n, 8)    s_t
    s_next: np.ndarray     # (n, 8)    s_{t+1}
    a: np.ndarray          # (n, 7)    a_t
    episode: np.ndarray    # (n,)
    frame: np.ndarray      # (n,)      t
    task: np.ndarray       # (n,)
    row: np.ndarray        # (n,)      t 在表里的行号

    def __len__(self):
        """返回当前转移集合中的样本数。"""
        return len(self.row)

    def take(self, mask):
        """按给定下标同步切分转移字段，保持状态、动作、特征和回合编号对应。"""
        return Transitions(**{k: v[mask] for k, v in self.__dict__.items()})


def build_transitions(table, z_rows, episodes):
    """单步转移 (t -> t+1)：每个 episode 取 t = 0 .. L-2，下一步一定在同一个 episode 里。"""
    row = dw.window_starts(table, episodes, 1)
    assert (table.episode[row + 1] == table.episode[row]).all(), "转移跨了 episode"
    assert (table.frame[row + 1] == table.frame[row] + 1).all(), "下一步不是 t+1"
    return Transitions(z=z_rows[row], z_next=z_rows[row + 1], s=table.state[row], s_next=table.state[row + 1],
                       a=table.action[row], episode=table.episode[row], frame=table.frame[row], task=table.task[row], row=row)


# ------------------------------------------------------------------ 标准化：只用训练分区
@dataclass
class Scales:
    z_mean: np.ndarray
    z_std: np.ndarray
    s_mean: np.ndarray
    s_std: np.ndarray
    a_mean: np.ndarray
    a_std: np.ndarray
    dz_mean: np.ndarray
    dz_std: np.ndarray
    ds_mean: np.ndarray
    ds_std: np.ndarray


def fit_scales(table, z_rows, train_episodes, train_T):
    """z/s/a 的均值和标准差取训练 episode 的全部帧（与 d2-h4 的 train_stats.json 同口径）；Δ 的统计取训练转移。"""
    m = np.isin(table.episode, [int(e) for e in train_episodes])
    dz, ds = train_T.z_next - train_T.z, train_T.s_next - train_T.s
    return Scales(z_rows[m].mean(0), z_rows[m].std(0), table.state[m].mean(0), table.state[m].std(0),
                  table.action[m].mean(0), table.action[m].std(0), dz.mean(0), dz.std(0), ds.mean(0), ds.std(0))


def design_matrix(T, sc, use_action=True):
    """输入 X = 标准化后的 [z_t, s_t, (a_t)]。"""
    cols = [dw.normalize(T.z, sc.z_mean, sc.z_std), dw.normalize(T.s, sc.s_mean, sc.s_std)]
    if use_action:
        cols.append(dw.normalize(T.a, sc.a_mean, sc.a_std))
    return np.concatenate(cols, axis=1)


def delta_targets(T, sc):
    """回归目标：标准化后的变化量 (Δ-均值)/标准差。让每一维在损失里权重相当，不被"变化大的维"淹没。"""
    return (dw.normalize(T.z_next - T.z, sc.dz_mean, sc.dz_std),
            dw.normalize(T.s_next - T.s, sc.ds_mean, sc.ds_std))


# ------------------------------------------------------------------ 基线 1：复制
def copy_predict(T):
    """复制基线：预测下一步 = 这一步。"""
    return T.z.copy(), T.s.copy()


# ------------------------------------------------------------------ 基线 2：线性残差回归（岭回归）
class Ridge:
    """闭式岭回归：W = (XᵀX + λI)⁻¹ XᵀY，X、Y 先各自减去训练均值，所以截距不被惩罚。"""

    def __init__(self, lam):
        """保存岭回归正则系数。"""
        self.lam = float(lam)

    def fit(self, X, Y):
        """中心化输入与标签后拟合岭回归，保存均值和回归系数。"""
        self.xm, self.ym = X.mean(0), Y.mean(0)
        Xc, Yc = X - self.xm, Y - self.ym
        self.W = np.linalg.solve(Xc.T @ Xc + self.lam * np.eye(X.shape[1]), Xc.T @ Yc)
        return self

    def predict(self, X):
        """应用已拟合的中心化线性模型，返回原标签单位的预测。"""
        return (X - self.xm) @ self.W + self.ym


def _path_by_lambda(Xc, Yc, lambdas):
    """一次特征分解，算出一串 λ 对应的 W（交叉验证时不用对每个 λ 重新求逆）。"""
    w, Q = np.linalg.eigh(Xc.T @ Xc)
    B = Q.T @ (Xc.T @ Yc)
    for lam in lambdas:
        yield lam, Q @ (B / (np.maximum(w, 0) + lam)[:, None])


def choose_lambda(X, Y, episode, lambdas, folds=5, seed=7):
    """训练分区内部的"按 episode 分组"K 折交叉验证：每折留出几个完整 episode，用其余的拟合，在留出的上评估。

    按 episode 分组而不是随机抽帧：相邻帧几乎一样，抽帧会让留出集和训练集"同一条轨迹"，选出的 λ 偏小。
    评估量：留出折上、标准化变化量空间的均方误差（对所有维取平均）。
    简化：X 的标准化用的是整个训练分区的均值/标准差（没按折重算），只在训练分区内部，没接触验证/测试。
    返回 (最佳 λ, {λ: 交叉验证误差})。
    """
    eps = np.array(sorted(set(int(e) for e in episode)))
    rng = np.random.default_rng(seed)
    rng.shuffle(eps)
    fold_of = {int(e): i % folds for i, e in enumerate(eps)}
    fid = np.array([fold_of[int(e)] for e in episode])
    sums = {float(l): 0.0 for l in lambdas}
    n_total = 0
    for k in range(folds):
        tr, ho = fid != k, fid == k
        xm, ym = X[tr].mean(0), Y[tr].mean(0)
        Xc, Yc = X[tr] - xm, Y[tr] - ym
        for lam, W in _path_by_lambda(Xc, Yc, lambdas):
            err = (X[ho] - xm) @ W + ym - Y[ho]
            sums[float(lam)] += float((err ** 2).mean(1).sum())
        n_total += int(ho.sum())
    cv = {l: s / n_total for l, s in sums.items()}
    return min(cv, key=cv.get), cv


class LinearResidual:
    """用 [z, s, (a)] 线性预测 Δz 和 Δs 的模型（两个岭回归，输入相同，λ 各自选）。"""

    def __init__(self, lam_z, lam_s, use_action=True):
        """保存视觉和状态各自的正则系数，以及是否使用动作条件。"""
        self.lam_z, self.lam_s, self.use_action = lam_z, lam_s, use_action

    def fit(self, T, sc):
        """为视觉与机械臂状态分别拟合标准化变化量模型，并保存训练统计量。"""
        self.sc = sc
        X = design_matrix(T, sc, self.use_action)
        Yz, Ys = delta_targets(T, sc)
        self.rz, self.rs = Ridge(self.lam_z).fit(X, Yz), Ridge(self.lam_s).fit(X, Ys)
        self.n_params = self.rz.W.size + self.rs.W.size + Yz.shape[1] + Ys.shape[1]
        return self

    def predict(self, T):
        """分别预测视觉与状态变化并还原尺度，返回下一帧特征和状态。"""
        sc = self.sc
        X = design_matrix(T, sc, self.use_action)
        dz = self.rz.predict(X) * (sc.dz_std + EPS) + sc.dz_mean        # 把标准化的变化量还原成原单位
        ds = self.rs.predict(X) * (sc.ds_std + EPS) + sc.ds_mean
        return T.z + dz, T.s + ds                                       # 残差：预测 = 当前 + 变化量


def select_lambdas(T_train, sc, lambdas, use_action=True, folds=5, seed=7):
    """分别为 latent 目标和 state 目标选 λ（用训练分区内部的分组交叉验证）。"""
    X = design_matrix(T_train, sc, use_action)
    Yz, Ys = delta_targets(T_train, sc)
    lam_z, cv_z = choose_lambda(X, Yz, T_train.episode, lambdas, folds, seed)
    lam_s, cv_s = choose_lambda(X, Ys, T_train.episode, lambdas, folds, seed)
    return lam_z, lam_s, {"latent": cv_z, "state": cv_s}


# ------------------------------------------------------------------ 评估
def mse_per_dim(T, z_next_hat, s_next_hat, sc):
    """每一维的均方误差，单位 = 训练分区里该量自己的标准差（所以不同方法、不同维可以直接比）。"""
    ez = (z_next_hat - T.z_next) / (sc.z_std + EPS)
    es = (s_next_hat - T.s_next) / (sc.s_std + EPS)
    return (ez ** 2).mean(0), (es ** 2).mean(0)


def sq_err_per_transition(T, z_next_hat, s_next_hat, sc):
    """每个转移一个数：该转移上所有维的平方误差的平均（单位同 mse_per_dim），latent 和 state 各一列。"""
    ez = (z_next_hat - T.z_next) / (sc.z_std + EPS)
    es = (s_next_hat - T.s_next) / (sc.s_std + EPS)
    return (ez ** 2).mean(1), (es ** 2).mean(1)


def bootstrap_ratio(err_method, err_reference, episode, n_boot=2000, seed=7):
    """误差比值 Σerr_method / Σerr_reference 的 95% 区间。按 episode 整条重抽样（有放回）：
    同一条轨迹里的相邻转移高度相关，按转移抽样会把区间画得太窄。返回 (下限, 上限)。"""
    _, inv = np.unique(episode, return_inverse=True)
    s_m, s_r = np.bincount(inv, err_method), np.bincount(inv, err_reference)       # 每个 episode 的误差总和
    pick = np.random.default_rng(seed).integers(0, len(s_m), size=(n_boot, len(s_m)))
    r = s_m[pick].sum(1) / s_r[pick].sum(1)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def fit_and_time(T_train, sc, lambdas, use_action, folds=5, seed=7):
    """选 λ、拟合，并记录训练预算（耗时、参数个数）。"""
    t0 = time.perf_counter()
    lam_z, lam_s, cv = select_lambdas(T_train, sc, lambdas, use_action, folds, seed)
    model = LinearResidual(lam_z, lam_s, use_action).fit(T_train, sc)
    return model, {"lambda_latent": lam_z, "lambda_state": lam_s, "cv": cv, "fit_seconds": time.perf_counter() - t0,
                   "n_params": int(model.n_params), "input_dim": int(design_matrix(T_train.take(np.arange(len(T_train)) < 1), sc, use_action).shape[1])}
