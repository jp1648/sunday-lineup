import unittest
import pandas as pd
from v3 import simulate, alert, infer


class V3Tests(unittest.TestCase):
    def test_range_is_seeded_and_centered(self):
        m = {"cuts": [10], "pools": {"0": [-3, 0, 2], "1": [-9, 0, 7]}}
        args = ("a", 2026, 1, 11, "RB", m, 100000)
        self.assertEqual(simulate(*args), simulate(*args))
        self.assertEqual(simulate(*args), [2, 11, 18])

    def test_alert(self):
        self.assertFalse(alert({"v3": 10}, 9, None, 12, None))
        a = alert({"v3": 10, "v2": 8, "v3Role": {"share": 0.6}}, 9, 13, 12, None)[
            "v3Alert"
        ]
        self.assertEqual((a["lowModel"], a["highModel"]), ("V2", "Independent"))
        self.assertIn("backfield", a["reason"])
        self.assertFalse(alert({}, 1, 25, 19, None))

    def test_tree_missing_values(self):
        x = pd.DataFrame({"sleeper": [2, 3, None]})
        m = dict(
            cols=["sleeper"],
            fill=[2],
            trees=[[[0, 2, 1, 2], [-1, 1, 0, 0], [-1, 2, 0, 0]]],
            depth=1,
            bias=0.5,
        )
        self.assertEqual(infer(x, m).tolist(), [1.5, 2.5, 1.5])
