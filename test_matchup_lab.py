import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import matchup_lab as m
from data import D


class MatchupFeatures(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=D)
        self.path = Path(self.temp.name)
        self.patch = patch.object(m, "D", self.path)
        self.patch.start()
        m._data.cache_clear()
        m._links.cache_clear()
        pd.DataFrame(
            [
                {"sleeper_id": "1", "gsis_id": "g1", "pfr_id": "p1"},
                {"sleeper_id": "2", "gsis_id": "g2", "pfr_id": "p2"},
            ]
        ).to_csv(self.path / "ids.csv", index=False)
        pd.DataFrame(
            [
                {
                    "season": 2025,
                    "week": 3,
                    "home_team": "SEA",
                    "away_team": "LA",
                    "gameday": "2025-09-21",
                    "gametime": "16:05",
                }
            ]
        ).to_csv(self.path / "lines.csv", index=False)
        pd.DataFrame(
            [
                {
                    "season": 2025,
                    "week": w,
                    "team": "SEA",
                    "opp": "LA",
                    "dropbacks": 40,
                    "qb_hits": 4,
                    "sacks": 2,
                    "carries": 20,
                    "rush_yd": 80,
                    "targets": 30,
                }
                for w in (1, 2, 3)
            ]
        ).to_csv(self.path / "matchup-team-2025.csv", index=False)
        pd.DataFrame(
            [
                {"season": 2025, "week": w, "team": "SEA", "gsis": "g1", "targets": n}
                for w, n in ((1, 6), (2, 9), (3, 29))
            ]
        ).to_csv(self.path / "matchup-player-2025.csv", index=False)
        pd.DataFrame(
            [
                {
                    "season": 2025,
                    "week": w,
                    "team": "SEA",
                    "pfr": p,
                    "position": pos,
                    "offense_pct": v,
                }
                for w, p, pos, v in [
                    (1, "p1", "WR", 0.8),
                    (2, "p1", "WR", 0.6),
                    (3, "p1", "WR", 1),
                    (1, "x", "T", 0.8),
                    (1, "y", "G", 0.8),
                    (2, "x", "T", 0.8),
                    (2, "z", "C", 0.8),
                ]
            ]
        ).to_csv(self.path / "matchup-snap-2025.csv", index=False)
        pd.DataFrame(
            [
                {
                    "season": 2024,
                    "team": "SEA",
                    "gsis": "g1",
                    "pass_snaps": 60,
                    "team_dropbacks": 100,
                }
            ]
        ).to_csv(self.path / "matchup-participation-2024.csv", index=False)
        self.rows = pd.DataFrame(
            [
                {
                    "season": 2025,
                    "week": 3,
                    "id": "1",
                    "pos": "WR",
                    "team": "SEA",
                    "opp": "LA",
                    "sleeper": 12,
                }
            ],
            index=[42],
        )

    def tearDown(self):
        self.patch.stop()
        m._data.cache_clear()
        m._links.cache_clear()
        self.temp.cleanup()

    def test_prior_only_and_team_coverage(self):
        f = m.features(self.rows)
        self.assertEqual(f.index.tolist(), [42])
        self.assertAlmostEqual(f.loc[42, "route_target_share_5"], 0.25)
        self.assertAlmostEqual(f.loc[42, "route_target_share_1"], 0.30)
        self.assertAlmostEqual(f.loc[42, "route_snap_share_5"], 0.7)
        self.assertAlmostEqual(f.loc[42, "route_pass_snap_prior_season"], 0.6)
        self.assertAlmostEqual(f.loc[42, "coverage_offense_hit_rate"], 0.1)
        self.assertAlmostEqual(f.loc[42, "coverage_opponent_sack_rate"], 0.05)
        self.assertAlmostEqual(f.loc[42, "coverage_ol_continuity"], 1 / 3)
        self.assertEqual(f.loc[42, "coverage_ol_experience"], 2)

    def test_unavailable_data_remains_missing(self):
        self.rows.loc[42, "id"] = "2"
        f = m.features(self.rows)
        self.assertTrue(np.isnan(f.loc[42, "route_target_share_5"]))
        self.assertTrue(np.isnan(f.loc[42, "route_pass_snap_prior_season"]))

    def test_route_import_requires_known_before_kickoff(self):
        rows = [
            {
                "season": 2025,
                "week": 1,
                "id": "1",
                "team": "SEA",
                "routes": 10,
                "team_dropbacks": 20,
                "observed_at": "2025-09-15T12:00:00Z",
            },
            {
                "season": 2025,
                "week": 2,
                "id": "1",
                "team": "SEA",
                "routes": 18,
                "team_dropbacks": 20,
                "observed_at": "2025-09-22T00:00:00Z",
            },
            {
                "season": 2025,
                "week": 3,
                "id": "1",
                "team": "SEA",
                "routes": 20,
                "team_dropbacks": 20,
                "observed_at": "2025-09-20T00:00:00Z",
            },
            {
                "season": 2025,
                "week": 2,
                "id": "1",
                "team": "SEA",
                "routes": 20,
                "team_dropbacks": 20,
                "observed_at": "2025-09-19 12:00:00",
            },
        ]
        pd.DataFrame(rows).to_csv(self.path / "route_observations.csv", index=False)
        self.assertEqual(m.features(self.rows).loc[42, "route_observed_share_5"], 0.5)

    def test_ambiguous_player_links_are_rejected(self):
        ids = pd.read_csv(self.path / "ids.csv", dtype=str)
        ids.loc[1, "gsis_id"] = "g1"
        ids.to_csv(self.path / "ids.csv", index=False)
        m._links.cache_clear()
        self.assertTrue(np.isnan(m.features(self.rows).loc[42, "route_target_share_5"]))


if __name__ == "__main__":
    unittest.main()
