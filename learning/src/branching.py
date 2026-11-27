"""生成 D4 扰动动作块、检查分支起点并统计真实后果；扰动动作不作为当前联合生成的模仿标签。

术语（见 exercises/notes/concept-branch-design-issues.md）：
- 分支点 t：轨迹上的第 t 个状态（已执行了动作 0..t-1）。从这里执行不同的动作块，得到不同的真实后果。
- 动作块：16 步 × 7 维连续动作（位置增量 3、姿态增量 3、夹爪 1）。
- 每个分支点 4 条分支：control（不扰动）、translate（整块平移偏置）、gripper（夹爪翻转一个窗口）、其他一种。

所有数值常量都在这里，取值与理由记在 logbook 的 D4 决策表里。"""
import numpy as np

CHUNK = 16                     # 动作块长度 n（与策略输出的动作块一致）
CONT = 32                      # 扰动块之后 BC 策略接着跑的步数（分支共 48 步，k ≤ 48 都能用）
OFFSET_MAX = 24                # 分支点取在关键时刻之前 0..24 步
# 实测（D4 标定）：恒定动作 1.0 连续执行 16 步，末端沿 x、y、z 的位移（厘米）；0.25 时约为四分之一，近似线性
GAIN_CM_PER_UNIT_16 = np.array([17.8, 19.7, 19.4])
TRANSLATE_CM = (1.0, 3.0)      # 平移偏置让末端在一个块内偏 1–3 cm
TRANSLATE_Z_MAX = 0.3          # 偏置方向以水平为主：方向向量的 z 分量在 ±0.3 内（归一化前）
FLIP_LEN = (3, 8)              # 夹爪翻转窗口长度（步）
NOISE_SIGMA = (0.10, 0.05)     # 相关噪声的标准差（动作单位）：位置 3 维、姿态 3 维
NOISE_KNOTS = 4                # 相关噪声：在 4 个等距节点上取随机值，中间线性插值
RANDOM_SCALE = 0.5             # 随机动作块：位置、姿态各维在 [-0.5, 0.5] 均匀取值，夹爪沿用基础块
OTHER_KINDS_REPLAY = (("corr_noise", 0.4), ("bc", 0.4), ("random", 0.2))
OTHER_KINDS_BC = (("corr_noise", 2 / 3), ("random", 1 / 3))
# 物体落稳：官方初始状态里物体悬在空中，开头约 3 步里碗下落约 7 cm（0.970 → 0.898，实测），水平位置不变。
# 所以“碗动没动、抬了多高”的基准取落稳之后：示教重放取第 5 步；BC 那条取落稳 10 步之后。
REST_T = 5
# 前缀检查与后果阶段的阈值（米）
BOWL_STILL_M = 0.01            # 抓取前：碗相对初始位置的移动 < 1 cm
HELD_LIFT_M = 0.02             # 松开前：碗比初始高 2 cm 以上
HELD_DIST_M = 0.08             # 松开前：碗与末端距离 < 8 cm（实测夹着时 4.8–7.0 cm）
LIFT_M = 0.03                  # 后果：碗被抬起 3 cm 以上（与 E1 的失败阶段一致）
OVER_PLATE_XY_M = 0.06         # 后果：抬着时碗到过盘子上方 6 cm 以内（与 E1 一致）
CARRY_LIFT_M = 0.02


def gripper_keypoints(actions):
    """示教动作 (L, 7) → (抓取步, 松开步)。抓取 = 第一次从张开（≤0）变成闭合（>0）的那一步的下标；
    松开 = 抓取之后最后一次从闭合变成张开的那一步的下标；没有就返回 None。"""
    closed = np.asarray(actions)[:, 6] > 0
    up = np.where(~closed[:-1] & closed[1:])[0] + 1
    if closed[0]:
        up = np.r_[0, up]
    if len(up) == 0:
        return None, None
    grasp = int(up[0])
    down = np.where(closed[:-1] & ~closed[1:])[0] + 1
    down = down[down > grasp]
    return grasp, (int(down[-1]) if len(down) else None)


def translate_chunk(base, rng):
    """整块平移偏置：在位置 3 维上加一个恒定偏置，使末端在 16 步内偏 1–3 cm，方向以水平为主。返回 (新块, 参数)。"""
    d_cm = rng.uniform(*TRANSLATE_CM)
    th = rng.uniform(0, 2 * np.pi)
    v = np.array([np.cos(th), np.sin(th), rng.uniform(-TRANSLATE_Z_MAX, TRANSLATE_Z_MAX)])
    v /= np.linalg.norm(v)
    bias = d_cm * v / GAIN_CM_PER_UNIT_16 * (CHUNK / len(base))
    out = np.array(base, dtype=float).copy()
    out[:, :3] = np.clip(out[:, :3] + bias, -1, 1)
    return out, {"offset_cm": round(float(d_cm), 3), "dir": np.round(v, 3).tolist(), "bias": np.round(bias, 4).tolist()}


def flip_gripper_chunk(base, rng):
    """夹爪翻转：在块内随机一个长 3–8 步的窗口里把夹爪命令取反（提前闭合、该闭不闭、中途松开都由此产生）。"""
    n = len(base)
    w = int(rng.integers(FLIP_LEN[0], FLIP_LEN[1] + 1))
    s = int(rng.integers(0, n - w + 1))
    out = np.array(base, dtype=float).copy()
    out[s:s + w, 6] = -out[s:s + w, 6]
    return out, {"flip_start": s, "flip_len": w}


def corr_noise_chunk(base, rng):
    """时间上平滑的噪声：在 4 个等距节点上取正态随机值，中间线性插值，加到位置和姿态上；夹爪不变。"""
    n = len(base)
    knots_t = np.linspace(0, n - 1, NOISE_KNOTS)
    sig = np.r_[[NOISE_SIGMA[0]] * 3, [NOISE_SIGMA[1]] * 3]
    knots = rng.normal(0, 1, (NOISE_KNOTS, 6)) * sig
    noise = np.stack([np.interp(np.arange(n), knots_t, knots[:, d]) for d in range(6)], 1)
    out = np.array(base, dtype=float).copy()
    out[:, :6] = np.clip(out[:, :6] + noise, -1, 1)
    return out, {"sigma": list(NOISE_SIGMA), "knots": NOISE_KNOTS}


def random_chunk(base, rng):
    """随机动作块：位置、姿态各维在 [-0.5, 0.5] 均匀独立取值；夹爪沿用基础块（避免每步乱开合）。"""
    out = np.array(base, dtype=float).copy()
    out[:, :6] = rng.uniform(-RANDOM_SCALE, RANDOM_SCALE, (len(base), 6))
    return out, {"scale": RANDOM_SCALE}


PERTURB = {"translate": translate_chunk, "gripper": flip_gripper_chunk, "corr_noise": corr_noise_chunk, "random": random_chunk}


def choose_other(rng, from_bc):
    """按起点策略来源选择一种已配置的非示教扰动，返回扰动名称。"""
    kinds = OTHER_KINDS_BC if from_bc else OTHER_KINDS_REPLAY
    names, p = zip(*kinds)
    return str(rng.choice(names, p=np.array(p) / np.sum(p)))


def prefix_ok(kind, t, bowl, eef, success, rest=REST_T):
    """分支点前缀是否合理。bowl、eef：(T, 3) 位置轨迹；success：(T,) 布尔；rest：落稳后的基准下标。返回 (是否合理, 原因)。"""
    if success[t]:
        return False, "already_success"
    if kind == "grasp":
        mv = float(np.linalg.norm(bowl[t] - bowl[rest]))
        return (mv < BOWL_STILL_M), f"bowl_moved_{mv * 100:.1f}cm"
    if kind == "release":
        lift = float(bowl[t, 2] - bowl[rest, 2])
        dist = float(np.linalg.norm(bowl[t] - eef[t]))
        return (lift > HELD_LIFT_M and dist < HELD_DIST_M), f"lift_{lift * 100:.1f}cm_dist_{dist * 100:.1f}cm"
    return True, "ok"


def sample_points(L, grasp, release, rng, check, max_tries=3):
    """一条示教（长度 L 个动作）上取 3 个重放分支点：抓取前 2 个、松开前 1 个（没有松开时刻就改为全程均匀 1 个）。
    t 取关键时刻之前 0..24 步，并夹在 [REST_T, L-16]（保证示教的原动作块完整）。check(kind, t) → (ok, reason)。
    不合理就重抽，最多 3 次；仍不合理则跳过。返回 [(kind, t, offset 或 None, reason)]，跳过的 t 为 None。"""
    lo, hi = REST_T, L - CHUNK
    plan = [("grasp", grasp), ("grasp", grasp), ("release", release) if release is not None else ("uniform", None)]
    out = []
    for kind, kp in plan:
        if kind != "uniform" and kp is None:
            out.append((kind, None, None, "no_keypoint"))
            continue
        res = None
        for _ in range(max_tries):
            if kind == "uniform":
                off, t = None, int(rng.integers(lo, hi + 1))
            else:
                off = int(rng.integers(0, OFFSET_MAX + 1))
                t = int(np.clip(kp - off, lo, hi))
            ok, why = check(kind, t)
            if ok:
                res = (kind, t, off, why)
                break
            res = (kind, None, off, why)
        out.append(res)
    return out


def outcome(bowl, plate, success, z_rest):
    """一条分支的后果（与 E1 的失败阶段同一套阈值）：bowl、plate (T, 3)，success (T,)；
    z_rest：碗落稳后放在桌上的高度（不能用分支第一帧——松开前的分支点上碗已经被抬着）。"""
    lift = bowl[:, 2] - z_rest
    xy = np.linalg.norm(bowl[:, :2] - plate[:, :2], axis=1)
    carried = (lift > CARRY_LIFT_M) & (xy < OVER_PLATE_XY_M)
    return {"success_any": bool(np.any(success)), "success_final": bool(success[-1]),
            "max_lift_cm": round(float(lift.max()) * 100, 2), "lifted": bool(lift.max() >= LIFT_M),
            "over_plate": bool(carried.any()), "final_xy_to_plate_cm": round(float(xy[-1]) * 100, 2)}
