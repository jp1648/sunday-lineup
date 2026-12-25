import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from market_lab import features, observations, schedule


class MarketTests(unittest.TestCase):
    def setUp(self):
        self.kick = pd.Timestamp("2025-09-07T17:00:00Z")
        self.game = {"season": 2025, "week": 1, "team": "BUF", "kick": self.kick}
        self.slate = pd.DataFrame([self.game])
        self.quote = {
            "season": 2025,
            "week": 1,
            "team": "BUF",
            "book": "A",
            "id": "100",
            "market": "rushing_yards",
            "line": 40.5,
            "captured_at": "2025-09-07T14:00:00Z",
        }

    def test_pre_kick_and_asof(self):
        q = [
            dict(self.quote, captured_at=t, line=100)
            for t in [
                "2025-09-07T17:00:00Z",
                "2025-09-07T18:00:00Z",
                "2025-09-07T16:00:00Z",
                "2025-09-07T12:00:00",
            ]
        ]
        result = observations(
            pd.DataFrame(q + [self.quote]),
            self.slate,
            self.kick - pd.Timedelta(hours=2),
        )
        self.assertEqual(result.rushing_yards.iloc[0], 40.5)
        self.assertTrue(np.isnan(result.move.iloc[0]))

    def test_same_book_movement_and_median(self):
        q = [
            self.quote,
            dict(self.quote, line=50.5, captured_at="2025-09-07T16:00:00Z"),
            dict(self.quote, book="B", line=60.5),
        ]
        row = observations(pd.DataFrame(q), self.slate, self.kick).iloc[0]
        self.assertEqual(row.rushing_yards, 55.5)
        self.assertEqual(row.books, 2)
        self.assertAlmostEqual(row.move, 1.0)

    def test_touchdown_only_with_two_prices(self):
        q = dict(self.quote, market="anytime_touchdowns", line=0.5)
        self.assertTrue(observations(pd.DataFrame([q]), self.slate, self.kick).empty)
        q.update(over_decimal=3.0, under_decimal=1.5)
        row = observations(pd.DataFrame([q]), self.slate, self.kick).iloc[0]
        self.assertAlmostEqual(row.anytime_touchdowns, 1 / 3)
        self.assertTrue(np.isnan(row.move))

    def test_conflicting_or_wrong_team_is_missing(self):
        q = [self.quote, dict(self.quote, line=60.0), dict(self.quote, team="DEN")]
        self.assertTrue(observations(pd.DataFrame(q), self.slate, self.kick).empty)

    def test_no_lines_returns_nan(self):
        x = pd.DataFrame([dict(self.quote, opp="DEN")], index=[42])
        with patch("market_lab.D") as folder:
            folder.__truediv__.return_value.exists.return_value = False
            f = features(x)
        self.assertTrue(f.isna().all().all())
        self.assertEqual(f.index.tolist(), [42])

    def test_team_lines_direction(self):
        raw = pd.DataFrame(
            [
                {
                    "season": 2025,
                    "week": 1,
                    "home_team": "BUF",
                    "away_team": "DEN",
                    "home_moneyline": -150,
                    "away_moneyline": 130,
                    "game_type": "REG",
                    "total_line": 44.0,
                    "spread_line": 4.0,
                    "gameday": "2025-09-07",
                    "gametime": "13:00",
                }
            ]
        )
        with patch("market_lab.pd.read_csv", return_value=raw):
            result = schedule()
        self.assertEqual(result.team_total.tolist(), [24.0, 20.0])
        self.assertAlmostEqual(result.win.sum(), 1.0)
        self.assertGreater(result.win.iloc[0], 0.5)
        self.assertTrue((result.kick == self.kick).all())

    def test_component_delta_and_index(self):
        frame = pd.DataFrame(
            [
                dict(self.quote, opp="DEN"),
                dict(self.quote, opp="SEA"),
            ],
            index=[10, 5],
        )
        slate = self.slate.assign(
            opp="DEN", total=45.5, team_total=24.0, win=0.55, margin=2.5
        )
        # Both rushing markets are available. Only yardage counts to prevent
        # counting the same workload twice.
        props = pd.DataFrame(
            [self.quote, dict(self.quote, market="rushing_attempts", line=23.0)]
        )
        with (
            patch("market_lab.D") as folder,
            patch("market_lab.schedule", return_value=slate),
            patch("market_lab.pd.read_csv", return_value=props),
            patch(
                "market_lab.read",
                return_value=[{"100": {"rush_yd": 50.5, "rush_att": 2.0}}],
            ),
        ):
            folder.__truediv__.return_value.exists.return_value = True
            result = features(frame)
        self.assertEqual(result.index.tolist(), [10, 5])
        self.assertAlmostEqual(result.loc[10, "market_delta"], -0.25)
        self.assertTrue(result.loc[5].isna().all())
