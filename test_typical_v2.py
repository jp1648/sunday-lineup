"""Optional V2 research tests."""

import unittest
from importlib.util import find_spec

import numpy as np
import pandas as pd


@unittest.skipUnless(find_spec("catboost"), "Install optional V2 dependencies")
class V2Tests(unittest.TestCase):
    def test_asof_history(self):
        from typical_v2 import recent

        x = pd.DataFrame(
            {
                "season": [2025] * 3,
                "week": [1, 2, 3],
                "id": "a",
                "pos": "WR",
                "opp": "A",
                "actual": [10, 20, 7],
                "sleeper": 8,
                "played": True,
                "rec_tgt": 4,
                "rush_yd": 0,
                "actual_rec_tgt": [1, 2, 3],
                "actual_rush_yd": 0,
            }
        )
        before = recent(x)
        x.loc[1, "actual"] = 1000
        x.loc[1, "actual_rec_tgt"] = 55
        after = recent(x)
        for col in [
            "past_error_2",
            "volatility",
            "defense",
            "target_change",
            "emerging",
        ]:
            np.testing.assert_allclose(before[col][:2], after[col][:2])
        self.assertNotEqual(before.defense[2], after.defense[2])
        self.assertAlmostEqual(before.past_error_2[2], 7)

    def test_assign_flex(self):
        from typical_v2 import best

        picks = best(
            ["WR", "FLEX", "RB"], ["WR", "WR", "RB", "TE", "RB"], [14, 5, 9, 12, 3]
        )
        self.assertEqual(picks.tolist(), [0, 3, 2])

    def test_strict_cutoff_and_order(self):
        from typical_v2 import quantiles

        g = pd.DataFrame(
            {
                "season": 2024,
                "week": 2,
                "actual": range(60),
                "sleeper": np.arange(60) + 4.0,
            }
        )
        with self.assertRaises(ValueError):
            quantiles(g, g, 3, 3)
        test = g.assign(season=2025)
        a = quantiles(g, test, 3, 3)
        np.testing.assert_allclose(a, quantiles(g, test.assign(actual=-100), 3, 3))
        self.assertTrue((np.diff(a, axis=1) >= 0).all())
        with self.assertRaises(ValueError):
            quantiles(g.assign(actual_td=0), test, 3, 3)


class RuntimeTests(unittest.TestCase):
    def test_quantiles_missing_and_threshold(self):
        from v2_runtime import evaluate

        x = pd.DataFrame({"sleeper": [5] * 3, "split": [np.nan, 1, 2]})
        model = dict(
            features=["split"],
            scale=[1, [0, 0, 0]],
            trees=[([[0, 1, False]], [1, -1, 0, 0, 1, 2])],
        )
        np.testing.assert_allclose(
            evaluate(x, model), [[2, 5, 8], [2, 5, 8], [5, 8, 11]]
        )

    def test_weekly_update(self):
        from unittest.mock import patch
        import v2_runtime as runtime

        past = pd.DataFrame(
            [
                dict(
                    season=2026,
                    week=15,
                    id="a",
                    pos="WR",
                    opp="B",
                    played=True,
                    sleeper=5,
                    actual=6,
                    actual_rec_tgt=3,
                    actual_rush_yd=0,
                )
            ]
        )
        games = pd.DataFrame(dict(season=2026, week=[16, 17], team="A", opp="B"))
        snapshots = {
            "2026-16-projections": ({"a": {"rec": 7}},),
            "2026-16-stats": ({"a": {"rec": 9, "gp": 1, "rec_tgt": 10}},),
        }
        runtime.history.cache_clear()
        self.addCleanup(runtime.history.cache_clear)
        with (
            patch.object(runtime, "conditions", return_value=games),
            patch.object(runtime.pd, "read_csv", return_value=past),
            patch.object(runtime, "read", side_effect=snapshots.__getitem__),
        ):
            result = runtime.history(2026, 17, 16, (("a", "WR", "A"),))
        self.assertEqual(result.week.tolist(), [17])
        self.assertEqual(result.games.item(), 2)
        self.assertEqual(result.past_actual_2.item(), 7.5)
        self.assertEqual(result.past_actual_rec_tgt_6.item(), 6.5)
