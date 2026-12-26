import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import v4


class Decisions(unittest.TestCase):
    def test_symmetry(self):
        a, b = [dict(rank=x, slope=0.15) for x in (13, 10)]
        self.assertAlmostEqual(v4.chance(a, b) + v4.chance(b, a), 1)
        self.assertEqual(v4.chance(a, a), 0.5)

    def test_peers_use_projections(self):
        x = pd.DataFrame(
            dict(
                pos=["RB"] * 3,
                season=2025,
                week=1,
                team="ABC",
                rush_att=[12, 10, 1],
                id=list("abc"),
                u_days_since_play=[3, 6, 12],
                u_carries_3=1,
                u_starts_5=0,
                actual=[5, 0, 23],
            )
        )
        self.assertEqual(v4.prepare(x).peer_gap.tolist(), [6, 3, 3])

    def test_remap(self):
        d = dict(pos="RB", base=10, shares=[0, 0, 0, 0, 1])
        spec = dict(residuals={"RB": {"cuts": [11, 15], "0": [[-1, 1]] * 5}})
        with patch.object(v4, "artifact", return_value=spec):
            y = np.arange(100)
            active = (y > 5).astype(float)
            a = v4.remap(y, active, d, 12)
            np.testing.assert_array_equal(a, v4.remap(y, active, d, 12))
            self.assertFalse(a[:6].any())
            self.assertTrue((np.diff(a) >= 0).all())
            self.assertEqual(np.median(a[6:]), 1000)
