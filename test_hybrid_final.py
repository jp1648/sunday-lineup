import unittest

import numpy as np
import pandas as pd

from hybrid_final import blends, fit_weights
from hybrid_review import adaptive


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame(
            {
                "season": 2025,
                "week": [1, 1, 2, 2, 3],
                "pos": ["RB", "WR", "RB", "RB", "WR"],
                "v2": 10,
                "sleeper": 14,
                "v3": 11,
                "candidate": 12,
                "actual": 14,
            }
        )

    def test_no_same_week_feedback(self):
        base, _ = adaptive(self.x)
        self.x.loc[self.x.week >= 2, "actual"] = 0
        edited, _ = adaptive(self.x)
        np.testing.assert_allclose(base, edited)
        self.assertGreater(base.adaptive[2], base.adaptive[0])
        self.assertAlmostEqual(base.adaptive[4], base.adaptive[2])

    def test_reject_overlap(self):
        with self.assertRaises(ValueError):
            blends(self.x, self.x, ["v2", "sleeper"])

    def test_weight_simplex(self):
        weights = fit_weights(self.x, ["v2", "sleeper"], 0.05, np.array([0.5, 0.5]))
        self.assertTrue((weights >= 0).all())
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertGreater(weights[1], weights[0])
