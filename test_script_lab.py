import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd

import script_lab as s


class ScriptFeatures(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame(
            [
                {
                    "season": 2025,
                    "week": 2,
                    "id": "10",
                    "pos": "RB",
                    "team": "SEA",
                    "opp": "LA",
                    "sleeper": 10,
                },
                {
                    "season": 2025,
                    "week": 2,
                    "id": "11",
                    "pos": "WR",
                    "team": "SEA",
                    "opp": "LA",
                    "sleeper": 12,
                },
            ],
            index=[4, 9],
        )
        self.start = pd.Timestamp("2025-09-14 20:00", tz="UTC")
        self.flags = s.flag("Out", "Did Not Participate In Practice")

    @patch(
        "script_lab.team_history",
        return_value={
            "SEA": {
                "script_pace": 60.0,
                "script_pass_rate": 0.6,
                "script_trailing_pass_rate": 0.7,
            }
        },
    )
    @patch("script_lab.previous_players", return_value={"10": "SEA", "11": "SEA"})
    @patch("script_lab.live_context", return_value=({}, None))
    @patch("script_lab.reports")
    @patch("script_lab.schedules")
    def test_unverified_current_is_excluded(
        self, schedule, reports, live, previous, pace
    ):
        schedule.return_value = {(2025, 2, "SEA"): (self.start, 3.0, 46.0)}
        reports.return_value = {
            (2, "10"): (self.flags, False),
            (1, "10"): (self.flags, False),
        }
        a = s.features(self.rows)
        self.assertEqual(a.index.tolist(), [4, 9])
        self.assertTrue(pd.isna(a.loc[4, "injury_current_out"]))
        self.assertEqual(a.loc[4, "injury_previous_out"], 1)
        b = s.features(self.rows, retrospective=True)
        self.assertEqual(b.loc[4, "injury_final_out"], 1)
        self.assertEqual(b.loc[4, "injury_final_timestamp_verified"], 0)
        self.assertNotIn("injury_final_out", a)

    @patch("script_lab.live_context")
    @patch("script_lab.reports", return_value={})
    @patch("script_lab.schedules")
    def test_live_timestamp_before_kickoff(self, schedule, reports, live):
        schedule.return_value = {(2025, 2, "SEA"): (self.start, 3.0, 46.0)}
        live.return_value = (
            {"10": ["Out", "Knee", None, "DNP"]},
            self.start - pd.Timedelta(seconds=1),
        )
        value, known = s.get_injury("10", "SEA", 2025, 2)
        self.assertTrue(known)
        self.assertEqual(value["out"], 1)
        live.return_value = (live.return_value[0], self.start)
        self.assertEqual(s.get_injury("10", "SEA", 2025, 2), (None, False))

    def test_fitted_script_never_reads_evaluation_week(self):
        with tempfile.TemporaryDirectory(dir=s.D) as tmp:
            con = duckdb.connect()
            con.execute("""CREATE TABLE plays AS
              SELECT 'REG' season_type, (i % 2)+1 AS week, 3 AS qtr,
              CAST((i % 11)-5 AS DOUBLE) score_differential,
              CAST(i % 3 > 0 AS INTEGER) pass_attempt,
              CAST(i % 3 = 0 AS INTEGER) rush_attempt,
              0 sack, 0 qb_kneel, 0 qb_spike
              FROM range(4000) AS t(i)""")
            path = Path(tmp) / "pbp-2025.parquet"
            con.execute("COPY plays TO ? (FORMAT PARQUET)", [str(path)])
            with patch.object(s, "D", Path(tmp)):
                s.fit_script.cache_clear()
                one = s.fit_script(2025, 2)
                con.execute(
                    "UPDATE plays SET pass_attempt=1, rush_attempt=0 WHERE week=2"
                )
                con.execute(
                    "COPY plays TO ? (FORMAT PARQUET, OVERWRITE 1)", [str(path)]
                )
                s.fit_script.cache_clear()
                two = s.fit_script(2025, 2)
                self.assertEqual(one, two)
                self.assertEqual(one["plays"], 2000)
                factor = s.fitted_scenario("RB", np.array([-1.0, 1.0]), 0.5, 0, 1, one)
                self.assertAlmostEqual(np.mean(factor), 1)
            s.fit_script.cache_clear()

    def test_availability_excludes_unverified_and_current_week(self):
        flags = s.flag("Questionable", "Did Not Participate In Practice")
        fake = {
            (1, "a"): (flags, True),
            (1, "b"): (flags, False),
            (2, "c"): (flags, True),
        }
        with tempfile.TemporaryDirectory(dir=s.D) as tmp:
            (Path(tmp) / "2025-1-stats.csv").touch()
            (Path(tmp) / "2025-2-stats.csv").touch()
            with (
                patch.object(s, "D", Path(tmp)),
                patch.object(s, "reports", return_value=fake),
                patch.object(
                    s,
                    "report_positions",
                    return_value={"a": "RB", "b": "RB", "c": "RB"},
                ),
                patch.object(
                    s,
                    "read",
                    return_value=[{"a": {"gp": 1}, "b": {"gp": 0}, "c": {"gp": 0}}],
                ),
            ):
                s.fit_availability.cache_clear()
                model = s.fit_availability(2025, 2)
                group = model["groups"]["questionable:dnp"]
                self.assertEqual(group["n"], 1)
                self.assertEqual(group["active"], 1)
                self.assertEqual(s.availability(model, None), None)
                self.assertAlmostEqual(
                    s.availability(model, flags), (1 + 20 * 0.82) / 21
                )
            s.fit_availability.cache_clear()

    def test_shared_game_script_and_active_condition(self):
        z = np.array([-1.0, 1.0])
        rb = s.scenario("RB", z, 0.5, 0)
        wr = s.scenario("WR", z, 0.5, 0)
        self.assertGreater(rb[1], rb[0])
        self.assertLess(wr[1], wr[0])
        self.assertEqual(np.mean(rb), 1)
        self.assertGreater(s.scenario("RB", 0, 0.5, 10), 1)
        self.assertEqual(s.scenario("RB", 0, 0.5, 10, 0), 0)
        self.assertEqual(
            s.injury_group(s.flag("Doubtful", "Limited")), "doubtful:limited"
        )


if __name__ == "__main__":
    unittest.main()
