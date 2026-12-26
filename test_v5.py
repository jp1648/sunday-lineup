import unittest
from datetime import datetime, timezone, timedelta
import numpy as np
import v5, tracker
from data import ppr_rules


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.r = dict(
            id="p",
            pos="RB",
            team="A",
            opp="B",
            week=5,
            season=2026,
            sleeper=12,
            rush_yd=45,
            rec=3,
            rush_att=10,
            rec_tgt=4,
            market_rushing_yards=55.5,
            market_move=1,
        )

    def test_cap_and_split(self):
        self.assertEqual(v5.market(self.r, {"rushing_yards": 500})[0], 4)
        self.assertEqual(v5.market(self.r, changed=True), (0.0, []))
        self.assertEqual(v5.projection(self.r, 10, 14, changed=True)[1]["move"], 0)
        self.assertAlmostEqual(v5.market(self.r)[0], 0.775)

    def test_script_range(self):
        spec = {"positions": {"RB": {"cuts": [], "0": [-5, 0, 5]}}}
        a = v5.simulate(self.r, 10, spec, 3000)
        self.assertEqual(a, v5.simulate(self.r, 10, spec, 3000))
        self.assertEqual(a[1], 10)
        self.assertLess(a[0], 10)
        self.assertGreater(a[2], 10)

    def test_missing_market(self):
        for pos in ["RB", "WR", "TE", "QB", "K", "DEF"]:
            x, d = v5.projection(
                dict(self.r, pos=pos, market_rushing_yards=np.nan), 10, 11
            )
            self.assertTrue(np.isfinite(x))
            self.assertEqual(d["lines"], [])

    def test_no_backfill(self):
        kick = datetime(2026, 10, 1, tzinfo=timezone.utc)
        card = dict(
            year=2026, week=5, checked=kick.isoformat(), rules=ppr_rules(), rows={}
        )
        board = {"A": dict(pre=True, kick=kick.isoformat())}
        roster = {
            "p": dict(
                name="Runner",
                teamCode="A",
                pos="RB",
                side="mine",
                starter=True,
                sleeper=9,
            )
        }
        f = {"p": dict(benchmark=9, independent={"ppr": 8}, v5=10, v5Range=[4, 10, 16])}
        tracker.freeze(card, board, roster, f, kick - timedelta(minutes=3))
        f["p"]["v5"] = 50
        tracker.freeze(card, board, roster, f, kick)
        card["rows"]["p"].update(actual=14, final=True)
        row = tracker.report(card, kick)["rows"][0]
        self.assertEqual(row["v5Error"], 4)
        self.assertTrue(row["v5Covered"])
        card["rows"]["p"]["saved"] = kick.isoformat()
        self.assertNotIn("v5", tracker.report(card, kick)["rows"][0])
