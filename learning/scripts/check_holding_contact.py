"""核对接触证据的对象隔离、左右区分与接触方向，不训练模型或执行仿真。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from holding_contact import FingerContactGroups, finger_contact_flags


class ContactExtractionChecks(unittest.TestCase):
    """使用虚构几何编号验证原始接触提取逻辑。"""

    def setUp(self):
        """构造目标、左右指垫和手指外侧的独立几何组。"""
        self.groups = FingerContactGroups(frozenset({10, 11}), frozenset({1}), frozenset({2}),
                                          frozenset({1, 3}), frozenset({2, 4}))

    def test_contact_order_does_not_change_result(self):
        """MuJoCo接触对调换前后顺序时，左右接触仍应相同。"""
        a = finger_contact_flags([(1, 10), (11, 2)], self.groups)
        b = finger_contact_flags([(10, 1), (2, 11)], self.groups)
        self.assertEqual(a, b)
        self.assertTrue(a["both_pads_contact"])

    def test_one_finger_is_not_bilateral(self):
        """仅左指垫碰碗时不能记录为双侧接触。"""
        flags = finger_contact_flags([(1, 10)], self.groups)
        self.assertTrue(flags["left_pad_contact"])
        self.assertFalse(flags["right_pad_contact"])
        self.assertFalse(flags["both_pads_contact"])

    def test_other_object_does_not_count_as_target(self):
        """手指接触其他碗或桌子不能污染目标碗的证据。"""
        flags = finger_contact_flags([(1, 20), (20, 2), (3, 4)], self.groups)
        self.assertFalse(any(flags.values()))

    def test_finger_body_is_distinct_from_pad(self):
        """整个手指外侧的接触与指垫接触分别保留，不互相冒充。"""
        flags = finger_contact_flags([(3, 10), (11, 4)], self.groups)
        self.assertTrue(flags["left_finger_contact"] and flags["right_finger_contact"])
        self.assertFalse(flags["both_pads_contact"])

    def test_empty_contacts_remain_false(self):
        """无目标接触的观测应完整保留为全假原始证据。"""
        self.assertFalse(any(finger_contact_flags([], self.groups).values()))

    def test_bad_geometry_groups_are_rejected(self):
        """空目标或与手指重叠的配置必须报错，不能静默采错对象。"""
        with self.assertRaises(ValueError):
            FingerContactGroups(frozenset(), frozenset({1}), frozenset({2}),
                                frozenset({1}), frozenset({2}))
        with self.assertRaises(ValueError):
            FingerContactGroups(frozenset({1}), frozenset({1}), frozenset({2}),
                                frozenset({1}), frozenset({2}))


if __name__ == "__main__":
    unittest.main()
