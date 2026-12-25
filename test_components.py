import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import components as c


class ComponentTests(unittest.TestCase):
    def test_prior_fit_and_finite_team_total(self):
        rows = []
        for year in [2025, 2026]:
            for i, pos in enumerate(c.POSITIONS):
                rows.append(
                    dict(
                        season=year,
                        week=3,
                        id=str(i),
                        pos=pos,
                        team="A",
                        rec_tgt=5,
                        rec=3,
                        rec_yd=40,
                        rec_td=0.3,
                        rush_yd=0,
                        rush_td=0,
                        pass_att=0,
                        sleeper=8.8,
                        actual=10.0,
                        played=True,
                        **{"actual_" + k: 1.0 for k in c.FIELDS},
                    )
                )
        frame = pd.DataFrame(rows)
        with (
            patch.object(c.stat_props, "forecast", return_value=frame),
            patch.object(c.target_component, "predict", return_value=4.0),
            patch.object(c.td_component, "predict", return_value=0.2),
        ):
            x = c.inputs(frame)
        model = c.fit(x, 2026)
        x.loc[x.season == 2026, ["actual", "actual_rec", "actual_rec_td"]] = 1000
        self.assertEqual(model, c.fit(x, 2026))
        result = c.estimates(x, model)
        np.testing.assert_allclose(result.groupby("season").rec_tgt.sum(), 12)
        for spec in model.values():
            for weights in spec["weights"].values():
                self.assertAlmostEqual(sum(weights), 1)
                self.assertTrue(min(weights) >= 0)

    def test_gate_closed(self):
        with patch.object(
            c.json, "loads", return_value={"year": c.C["season"], "passed": False}
        ):
            self.assertEqual(c.live({}, {}, []), ({}, None))
