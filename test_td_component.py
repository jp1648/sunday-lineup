from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import duckdb
import pandas as pd

import td_component as td


class ReceivingTDTests(TestCase):
    def setUp(self):
        self.prior = pd.DataFrame(
            {
                "week": [1, 1, 2, 2],
                "id": ["veteran"] * 4,
                "pos": ["WR"] * 4,
                "bucket": td.BUCKETS,
                "n": [8, 8, 12, 72],
                "td": [4, 1, 1, 0],
            }
        )
        self.batch = pd.DataFrame(
            {
                "season": 2026,
                "week": [2, 1, 1, 2, 2],
                "id": ["a", "a", "b", "b", "c"],
                "pos": "WR",
                "rec_td": 0.25,
                "competition": [6, 6, 6, 6, 0],
                "rec_tgt": 4,
            },
            index=[8, 4, 4, 1, 0],
        )

    def score(self, games):
        with patch.object(td, "_plays", lambda y: self.prior if y == 2025 else games):
            return td.predict(self.batch)

    def test_no_current_week_or_future_leakage(self):
        games = self.prior.assign(id="a")
        result = self.score(games)
        changed = games.copy()
        changed.loc[changed.week >= 2, "n"] = 500
        pd.testing.assert_series_equal(result, self.score(changed))
        self.assertTrue(result.index.equals(self.batch.index))
        self.assertAlmostEqual(result.iloc[1], result.iloc[2])
        self.assertAlmostEqual(result.iloc[2], 6 * 0.06)
        self.assertGreater(result.iloc[0], result.iloc[3])
        self.assertLess(result.iloc[0], 6 * (5 / 16))
        self.assertEqual(result.iloc[4], 0)

    def test_less_valuable_targets_and_missing_history(self):
        games = self.prior.assign(id="a", bucket="other")
        result = self.score(games)
        self.assertLess(result.iloc[0], result.iloc[1])
        with patch.object(td, "_plays", return_value=games.iloc[0:0]):
            self.assertTrue((td.predict(self.batch) == 0.25).all())

    def test_disjoint_zones_and_excluded_plays(self):
        td._plays.cache_clear()
        self.addCleanup(td._plays.cache_clear)
        with (
            TemporaryDirectory(dir=td.D) as tmp,
            patch.object(td, "D", Path(tmp)),
            patch.object(
                td,
                "_directory",
                return_value=(pd.Series({"receiver": "a"}), {"a": "WR"}),
            ),
        ):
            with duckdb.connect() as db:
                db.execute(
                    """COPY (SELECT 1 AS week,'receiver' AS receiver_player_id,
                    'REG' AS season_type, 1 AS pass_attempt,'pass' AS play_type,
                    0 AS pass_touchdown, * FROM (VALUES
                    (20,20,20,0), (18,3,7,0), (80,8,20,0), (55,5,17,0), (2,3,2,1)
                    ) AS t(yardline_100,air_yards,receiving_yards,two_point_attempt))
                    TO ? (FORMAT PARQUET)""",
                    [str(td.D / "pbp-2026.parquet")],
                )
            rows = td._plays(2026)
            self.assertEqual(set(rows.bucket), set(td.BUCKETS))
            self.assertEqual(rows.n.sum(), 4)
