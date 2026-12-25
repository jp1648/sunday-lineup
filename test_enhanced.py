import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from enhanced import simulate, contributions, fit


class EnhancedTests(unittest.TestCase):
    def test_training_cutoff_and_retrospective_exclusion(self):
        rows = pd.DataFrame(dict(season=2025, pos="RB", actual=np.arange(90), mean=12))
        features = pd.DataFrame(
            dict(injury_final_out=np.arange(90), route_snap_share_5=np.arange(90) / 100)
        )
        with self.assertRaises(ValueError):
            fit(rows, features, 2025)
        self.assertEqual(set(fit(rows, features, 2026)["RB"]), {"route_snap_share_5"})

    def test_missing_signals_are_neutral(self):
        rows = pd.DataFrame(dict(pos=["RB"]))
        x = pd.DataFrame(dict(route_share=[np.nan], market_delta=[np.nan]))
        self.assertEqual(
            contributions(rows, x, {"RB": {"route_share": [1, 1, 1]}}).sum().sum(), 0
        )

    def test_teammate_scenario_and_reproducibility(self):
        model = SimpleNamespace(
            ids=["a", "b"], pos=["RB", "WR"], teams=["A", "B"], opps=["B", "A"]
        )
        artifact = {
            "players": {"a": {"features": {}, "terms": {"market": 5}}},
            "script": {"intercept": 0.25, "slope": -0.6},
        }
        scores = np.full((2000, 2), 1200.0)
        loads = np.ones_like(scores)
        loads[:10, 0] = 0

        def run(lift):
            return simulate(
                artifact, model, scores, loads, np.full_like(scores, lift), {}, 0
            )

        base, meta = run(0)
        other, other_meta = run(5)
        np.testing.assert_array_equal(base, run(0)[0])
        np.testing.assert_array_equal(base[:, 1], scores[:, 1])
        self.assertTrue((base[:10, 0] == 0).all())
        self.assertAlmostEqual(base[10:, 0].mean(), 1500, delta=0.5)
        self.assertGreater(other_meta["a"]["scriptSd"], meta["a"]["scriptSd"])
        self.assertAlmostEqual(other[10:, 0].mean(), 1500, delta=0.5)
