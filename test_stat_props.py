import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data import ppr_rules
from stat_props import forecast, keys


class RollingForecast(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame(
            [
                {"season": 2026, "week": 2, "id": "9", "pos": "RB"},
                {"season": 2026, "week": 2, "id": "10", "pos": "DEF"},
                {"season": 2026, "week": 2, "id": "11", "pos": "WR"},
            ],
            index=[8, 3, 1],
        )
        games = []
        for time, receptions, yards, tds in [
            (202517, 2, 20, 0),
            (202601, 6, 60, 1),
            (202602, 50, 500, 10),
        ]:
            game = {k: 0.0 for k in keys()}
            game.update(
                id="9",
                position="RB",
                time=time,
                rec=receptions,
                rec_yd=yards,
                rush_td=tds,
                rush_att=10,
            )
            games.append(game)
        self.history = pd.DataFrame(games)

    def test_strict_pregame_cutoff_and_component_scoring(self):
        with patch("stat_props.history", return_value=self.history):
            out = forecast(self.rows, decay=1)
            self.assertEqual(out.index.tolist(), [8, 3, 1])
            self.assertAlmostEqual(out.loc[8, "rec"], 4)
            self.assertAlmostEqual(out.loc[8, "rec_yd"], 40)
            self.assertAlmostEqual(out.loc[8, "rush_td"], 0.5)
            self.assertAlmostEqual(out.loc[8, "local"], 11)
            self.assertTrue(np.isnan(out.loc[3, "local"]))
            self.assertTrue(np.isnan(out.loc[1, "local"]))
            self.history.loc[self.history.time == 202602, "rush_td"] = 900
            again = forecast(self.rows, decay=1)
            self.assertEqual(out.loc[8, "local"], again.loc[8, "local"])
            self.assertAlmostEqual(
                out.loc[8, "local"],
                sum(out.loc[8, k] * v for k, v in ppr_rules().items()),
            )

    def test_recency_and_limited_history(self):
        with patch("stat_props.history", return_value=self.history):
            out = forecast(self.rows, games=1, minimum=1)
            self.assertAlmostEqual(out.loc[8, "local"], 18)
            with self.assertRaises(ValueError):
                forecast(self.rows, decay=0)
            with self.assertRaises(ValueError):
                forecast(self.rows.drop(columns="pos"))
            with self.assertRaises(ValueError):
                forecast(pd.concat([self.rows, self.rows]))


if __name__ == "__main__":
    unittest.main()
