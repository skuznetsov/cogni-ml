"""Guard the single-click comparison against mismatched poses and measurements."""

import unittest

from qwen4_vision_prefix_bench import check_readout, stats


class PrefixBenchTests(unittest.TestCase):
    def test_check_readout(self):
        click = dict(id="frame", palm=[20, 35])
        joints = dict(elbow=[44, 55], shoulder=[75, 88])
        arm = dict(**click, image=joints)
        prediction = dict(**click, **joints)
        self.assertEqual(check_readout([click], [arm], [prediction]), 0)
        for change in (
            dict(id="other"),
            dict(palm=[20, 36]),
            dict(elbow=[44.00001, 55]),
            dict(shoulder=[75, float("nan")]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_readout([click], [arm], [prediction | change])
        with self.assertRaises(ValueError):
            check_readout([click], [arm], [])

    def test_timing_summary(self):
        self.assertEqual(stats([3, 9, 1, 4]), dict(count=4, min_ms=1, median_ms=3.5))
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                stats([1, invalid])
