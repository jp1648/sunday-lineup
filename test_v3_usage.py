"""V3 workload checks with synthetic same-week line changes, transfers and missing work."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import v3_usage as usage


class WorkloadTests(unittest.TestCase):
    def setUp(self):
        self.data = {
            1: {"a": self.game(6, 2, 0), "b": self.game(14, 1, 1)},
            2: {"a": self.game(7, 1, 1)},
        }
        self.calendar = {
            (2025, w, t): (100 + w * 7, "coach")
            for w in range(1, 7)
            for t in ("A", "B")
        }
        schedule = patch.object(usage, "_schedule", return_value=self.calendar)
        history = patch.object(
            usage,
            "_season",
            side_effect=lambda y, n: {
                w: self.data.get(w, {}) if y == 2025 else {} for w in range(1, n)
            },
        )
        for mock in (schedule, history):
            mock.start()
            self.addCleanup(mock.stop)

    @staticmethod
    def game(c, t, started):
        vals = dict(
            snaps=30,
            snap_share=0.5,
            carries=c,
            targets=t,
            starts=started,
            touch_rate=(c + t) / 30,
            rush_yd=4 * c,
        )
        return (
            "A",
            "RB",
            60,
            np.array([vals.get(k, 0) for k in usage.FIELDS], dtype=float),
        )

    @staticmethod
    def rows():
        return pd.DataFrame(
            dict(
                season=2025,
                week=[3, 2, 2],
                id=["a", "a", "c"],
                team="A",
                pos="RB",
                rush_att=[10, 12, 3],
                rec_tgt=[2, 1, 3],
            ),
            index=[13, 7, 8],
        )

    def test_no_same_week_outcomes_and_live_parity(self):
        frame = self.rows()
        before = usage.features(frame)
        self.assertTrue(before.index.equals(frame.index))
        self.assertTrue(all(k.startswith("u_") for k in before))
        self.assertTrue(all(np.issubdtype(t, np.number) for t in before.dtypes))
        self.assertEqual(before.loc[7, "u_carries_1"], 6)
        self.assertEqual(before.loc[13, "u_carries_3"], 6.5)
        now = frame[frame.week == 2]
        pd.testing.assert_frame_equal(before.loc[now.index], usage.features(now))
        self.data[2]["a"] = self.game(50, 9, 1)
        changed = usage.features(frame)
        pd.testing.assert_frame_equal(before.loc[now.index], changed.loc[now.index])
        self.assertEqual(changed.loc[13, "u_carries_1"], 50)

    def test_missing_opportunities_and_new_player(self):
        x = usage.features(self.rows())
        self.assertEqual(x.loc[7, "u_vacated_carries"], 14)
        self.assertEqual(x.loc[7, "u_vacated_targets"], 1)
        self.assertEqual(x.loc[7, "u_competing_carries"], 3)
        self.assertEqual(x.loc[7, "u_competing_targets"], 3)
        self.assertEqual(x.loc[7, "u_proj_carry_share"], 0.8)
        self.assertAlmostEqual(x.loc[7, "u_coach_starter_share"], 15 / 23)
        self.assertTrue(np.isnan(x.loc[8, "u_snaps_1"]))
        self.assertEqual(x.loc[8, "u_room_carries"], 20)

    def test_return_after_transfer(self):
        frame = self.rows().iloc[[0]].assign(team="B", week=6)
        player = usage.features(frame).iloc[0]
        self.assertEqual(player.u_days_since_play, 28)
        self.assertEqual(player.u_return_gap, 1)
        self.assertEqual(player.u_team_change, 1)
        self.assertEqual(player.u_starts_3, 0.5)
        self.assertTrue(np.isnan(player.u_room_carries))

    def test_no_prior_data_schema(self):
        cold = usage.features(self.rows().assign(week=1))
        self.assertTrue(cold.u_snaps_1.isna().all())
        self.assertEqual(
            cold.columns.tolist(), usage.features(self.rows()).columns.tolist()
        )
