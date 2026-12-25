import unittest

import pandas as pd

from prop_replay import apply, walk_forward
from stat_props import market_total


class MarketPPR(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            [
                dict(
                    season=y,
                    week=2,
                    team="BUF",
                    id="9",
                    current=15,
                    sleeper=17,
                    local=13,
                    sl_rec=4,
                    db_rec=4,
                    sl_rec_yd=50,
                    db_rec_yd=50,
                    actual=16,
                )
                for y in (2024, 2025, 2026)
            ]
        )
        self.lines = self.frame[["season", "week", "team", "id"]].assign(
            receptions=5.5, receiving_yards=55
        )

    def test_league_scoring_and_component_replacement(self):
        v = apply(self.frame, self.lines)
        self.assertTrue((v.current_props == 15.5).all())
        self.assertTrue((v.local_props == 15).all())
        self.assertEqual(
            market_total(dict(local=13, rec=4, rec_yd=50), self.lines.iloc[0]), 15
        )
        v = apply(self.frame, self.lines.assign(receptions=15))
        self.assertTrue((v.current_props == 16.5).all())

    def test_missing_team_or_market(self):
        v = apply(self.frame, self.lines.assign(team="ARI"))
        self.assertFalse(v.matched.any())
        self.assertTrue((v.current_props == v.current).all())
        self.assertTrue((v.local_props == v.local).all())
        with self.assertRaises(pd.errors.MergeError):
            apply(self.frame, pd.concat([self.lines, self.lines]))

    def test_training_never_reads_test_outcomes(self):
        v = apply(self.frame, self.lines)
        before = walk_forward(v)
        self.assertNotIn("2024", before)
        self.assertEqual(before["2026"]["weight"], 0.5)
        v.loc[v.season == 2026, "actual"] = 400
        self.assertEqual(walk_forward(v)["2026"]["weight"], 0.5)
