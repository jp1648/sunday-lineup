import unittest
import pandas as pd

from sleeper_median import fit, predict
from tracker import freeze, settle, report
from datetime import datetime, timezone, timedelta


class MedianTests(unittest.TestCase):
    def test_training_cutoff_and_shrinkage(self):
        rows = pd.DataFrame(
            [
                (2024, "RB", True, 10, 10),
                (2024, "TE", True, 10, 9),
                (2024, "WR", True, 10, 8),
                (2025, "WR", True, 10, 40),
                (2024, "WR", False, 10, 40),
                (2024, "WR", True, 3, 40),
            ],
            columns=["season", "pos", "played", "sleeper", "actual"],
        )
        offsets = fit(rows, 2025)
        self.assertAlmostEqual(offsets["WR"], -102 / 101)
        self.assertEqual(offsets["TE"], -1)
        self.assertEqual(predict(offsets, "TE", 4), 3)
        for pos, value in [
            ("WR", None),
            ("RB", 3.99),
            ("QB", 19),
            ("TE", float("nan")),
        ]:
            self.assertIsNone(predict(offsets, pos, value))

    def test_saved_prior_to_kickoff(self):
        now = datetime.now(timezone.utc)
        kick = now + timedelta(minutes=2)
        card = dict(
            year=2026, week=16, checked=now.isoformat(), rows={}, rules={"rec": 1}
        )
        game = {"A": dict(kick=kick.isoformat(), pre=True, final=False)}
        roster = {
            "one": dict(
                teamCode="A",
                name="Receiver",
                pos="WR",
                side="mine",
                starter=True,
                sleeper=12,
            )
        }
        forecast = {
            "one": dict(sleeperMedian=10, benchmark=11, independent={"ppr": 13})
        }
        freeze(card, game, roster, forecast, now)
        forecast["one"]["sleeperMedian"] = 21
        freeze(card, game, roster, forecast, kick)
        game["A"].update(pre=False, final=True)
        for catches in (5, 6):
            settle(card, game, {"one": dict(gp=1, rec=catches)}, kick)
            row = report(card, kick)["rows"][0]
            self.assertEqual(row["sleeperMedian"], 10)
            self.assertEqual(row["sleeperMedianError"], 10 - catches)
        card["rows"]["one"]["saved"] = kick.isoformat()
        self.assertNotIn("sleeperMedian", report(card, kick)["rows"][0])
