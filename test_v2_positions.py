import unittest
from unittest.mock import patch
import pandas as pd
import numpy as np
from types import SimpleNamespace
import v2_positions as vp
from app import Lab


class PositionTests(unittest.TestCase):
    def test_no_current_week_or_other_position_leak(self):
        rows = [
            dict(id=i, pos=p, opp="A", season=2026, week=w, sleeper=10, actual=a)
            for i, p, w, a in [
                ("a", "QB", 1, 15),
                ("b", "QB", 1, 7),
                ("c", "K", 1, 2),
                ("a", "QB", 2, 0),
            ]
        ]
        x = vp.features(rows)
        self.assertTrue(x[x.week == 1].opponent_error.isna().all())
        self.assertEqual(x.iloc[-1].previous_error, 5)
        self.assertAlmostEqual(x.iloc[-1].opponent_error, 1 / 7)
        rows[-1]["actual"] = 100
        np.testing.assert_allclose(x.previous_score, vp.features(rows).previous_score)

    def test_eligibility_and_scoring(self):
        games = pd.DataFrame(
            [
                dict(
                    season=2026,
                    week=1,
                    game_type="REG",
                    home_team="A",
                    away_team="B",
                    home_rest=7,
                    away_rest=7,
                    total_line=44,
                    spread_line=4,
                )
            ]
        )
        players = {
            "d": ("DEF", "A"),
            "k": ("K", "B"),
            "q": ("QB", "B"),
            "other": ("QB", "C"),
        }
        lines = {
            "d": {"pts_allow": 30, "sack": 2},
            "k": {"fgm": 2, "fga": 3, "fgm_yds": 80},
            "q": {"pass_yd": 240},
            "other": {"pass_yd": 300},
        }
        with patch.object(vp, "G", games), patch("model.P", players):
            rows = vp.slate(2026, 1, players, lines)
            self.assertEqual([r["sleeper"] for r in rows], [2, 7, 9.6])
            self.assertEqual(rows[0]["opponent_total"], 20)
            self.assertEqual(rows[1]["team_total"], 20)
            past = vp.slate(
                2026, 1, players, lines, {"d": {"gp": 1, "pts_allow_35p": 1}}
            )
            self.assertEqual([r["actual"] for r in past], [-4])
            self.assertEqual(
                vp.slate(2026, 1, players, {"q": {"pass_yd": 5}, "d": {}}), []
            )

    def test_display_only_when_available(self):
        lab = SimpleNamespace(
            chance={"d": 1},
            meta={"players": {"d": {"pos": "DEF", "sleeper": 2}}},
            adjustment={},
            v2_positions={"d": [-1, 2, 9]},
            typical={},
        )
        self.assertEqual(
            Lab.stat_forecast(lab, "d", {"live": {}}), {"v2": 2, "v2Range": [-1, 2, 9]}
        )
        self.assertFalse(Lab.stat_forecast(lab, "d", {"live": {"d": {}}}))
        lab.chance["d"] = 0
        self.assertFalse(Lab.stat_forecast(lab, "d", {"live": {}}))
