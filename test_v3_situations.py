import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd

import v3_situations as v


class SituationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=v.D)
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        swap = patch.object(v, "D", folder)
        swap.start()
        self.addCleanup(swap.stop)
        v._weekly.cache_clear()
        self.addCleanup(v._weekly.cache_clear)
        (folder / "ids.csv").write_text("gsis_id,sleeper_id\ng1,1\ng2,2\ng3,3\n")
        plays = []
        for w in [1, 2, 3, 5, 6, 7]:
            run = {
                "season": 2025,
                "week": w,
                "posteam": "LA",
                "defteam": "WAS",
                "season_type": "REG",
                "play_type": "run",
                "qb_kneel": 0,
                "qb_spike": 0,
                "two_point_attempt": 0,
                "down": 1,
                "qtr": 1,
                "half_seconds_remaining": 100,
                "yardline_100": 3,
                "score_differential": 7,
                "qb_dropback": 0,
                "rush_attempt": 1,
                "sack": 0,
                "yards_gained": w,
                "air_yards": None,
                "epa": 1,
                "receiver_player_id": None,
                "rusher_player_id": "g1",
                "passer_player_id": None,
            }
            throw = dict(
                run,
                play_type="pass",
                rush_attempt=0,
                qb_dropback=1,
                qtr=2,
                yardline_100=30,
                down=3,
                score_differential=-7,
                air_yards=8,
                receiver_player_id="g1" if w == 1 else "g2",
                rusher_player_id=None,
                passer_player_id="g3",
                yards_gained=12,
            )
            plays.extend(
                [
                    run,
                    throw,
                    dict(run, qb_kneel=1, yards_gained=-100),
                    dict(throw, two_point_attempt=1),
                    dict(throw, season_type="POST"),
                ]
            )
        with duckdb.connect() as db:
            db.register("data", pd.DataFrame(plays))
            db.execute(
                "COPY data TO ? (FORMAT PARQUET)", [str(folder / "pbp-2025.parquet")]
            )

    def requests(self, weeks):
        return pd.DataFrame(
            {
                "season": 2025,
                "week": weeks,
                "team": "LAR",
                "opp": "WSH",
                "id": "1",
                "pos": "RB",
            }
        )

    def test_asof_with_bye_and_duplicate_index(self):
        x = self.requests([8, 1, 2, 5, 2])
        x.index = [5, 4, 3, 3, 1]
        z = v.features(x)
        self.assertTrue(z.index.equals(x.index))
        self.assertTrue(z.iloc[1].isna().all())
        self.assertEqual(z.iloc[0].s_targets_per_dropback, 0)
        self.assertAlmostEqual(z.iloc[0].s_def_yards_per_carry, (2 + 3 + 5 + 6 + 7) / 5)
        self.assertAlmostEqual(z.iloc[3].s_third_share, 1 / 3)
        pd.testing.assert_series_equal(z.iloc[2], z.iloc[-1], check_names=False)
        self.assertTrue(np.isfinite(z.dropna().to_numpy()).all())
        self.assertTrue(all(c.startswith("s_") for c in z))

    def test_opportunities_and_scripts(self):
        x = self.requests([2, 2, 2])
        x["id"] = ["1", "2", "3"]
        z = v.features(x)
        self.assertEqual(z.s_team_plays.tolist(), [2, 2, 2])
        self.assertEqual(z.s_inside_five_share.tolist(), [1, 0, 0])
        self.assertEqual(z.s_two_minute_share.tolist(), [1, 0, 1])
        self.assertEqual(z.s_team_trailing_pass.tolist(), [1, 1, 1])
        self.assertEqual(z.s_team_leading_pass.tolist(), [0, 0, 0])
        self.assertEqual(z.s_def_yards_per_dropback.tolist(), [12, 12, 12])
        self.assertTrue(np.isnan(z.iloc[1].s_yards_per_target))
        self.assertTrue(v.features(self.requests([1])).isna().all().all())
