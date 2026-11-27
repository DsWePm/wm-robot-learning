"""从仿真几何接触对提取左右手指原始证据；不定义持物标签，不供部署模型读取真值。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class FingerContactGroups:
    """同一仿真模型中的目标、左右指垫及整个手指几何编号。"""

    target: frozenset[int]
    left_pad: frozenset[int]
    right_pad: frozenset[int]
    left_finger: frozenset[int]
    right_finger: frozenset[int]

    def __post_init__(self):
        """拒绝空目标、空指垫、负编号或目标与手指重叠，避免错对象的接触污染数据。"""
        if not self.target or not self.left_pad or not self.right_pad:
            raise ValueError("目标碗和左右指垫都必须有有效几何编号。")
        groups = (self.target, self.left_pad, self.right_pad, self.left_finger, self.right_finger)
        if any(not isinstance(i, int) or i < 0 for group in groups for i in group):
            raise ValueError("几何编号必须为非负整数。")
        if self.target & (self.left_pad | self.right_pad | self.left_finger | self.right_finger):
            raise ValueError("目标碗几何不能同时属于机械臂手指。")


def finger_contact_flags(pairs, groups):
    """按无方向接触对分别标记指垫与全手指接触；双侧接触仅是几何事实。"""
    touched = set()
    for first, second in pairs:
        if first in groups.target:
            touched.add(second)
        if second in groups.target:
            touched.add(first)
    left = bool(touched & groups.left_pad)
    right = bool(touched & groups.right_pad)
    return {
        "left_pad_contact": left,
        "right_pad_contact": right,
        "both_pads_contact": left and right,
        "left_finger_contact": bool(touched & groups.left_finger),
        "right_finger_contact": bool(touched & groups.right_finger),
    }
