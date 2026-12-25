import unittest
from datetime import datetime, timedelta, timezone

from data import ppr_rules
from tracker import freeze, report, settle


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.kick = datetime(2026, 12, 25, 18, tzinfo=timezone.utc)
        self.early = self.kick - timedelta(minutes=10)
        self.card = dict(year=2026, week=16, checked=self.early.isoformat(),
                         rules=ppr_rules(), rows={})
        self.schedule = {"SEA": dict(kick=self.kick.isoformat(), pre=True, final=False)}
        self.roster = {"1": dict(name="Runner", teamCode="SEA", side="mine", pos="RB",
                                 starter=True, sleeper=11)}
        self.f = {"1": dict(benchmark=13, independent={"ppr": 17})}

    def save(self, now):
        freeze(self.card, self.schedule, self.roster, self.f, now)

    def row(self):
        return report(self.card, self.kick)["rows"][0]

    def test_last_pregame_and_race(self):
        self.save(self.early)
        self.f["1"]["benchmark"] = 15
        self.save(self.kick - timedelta(seconds=2))
        self.f["1"]["benchmark"] = 20
        self.save(self.kick)
        self.assertEqual(self.row()["current"], 15)
        self.assertTrue(self.row()["locked"])

    def test_already_underway(self):
        self.schedule["SEA"]["pre"] = False
        self.save(self.early)
        self.assertNotIn("saved", self.row())
        self.assertNotIn("errors", self.row())

    def test_flexed_earlier(self):
        self.save(self.early)
        self.schedule["SEA"].update(kick=self.early.isoformat(), pre=False)
        settle(self.card, self.schedule, {}, self.kick)
        self.assertNotIn("saved", self.row())

    def test_final_only_ties_and_corrections(self):
        self.save(self.early)
        stats = {"1": dict(gp=1, rec=4, rec_yd=80)}
        settle(self.card, self.schedule, stats, self.kick)
        self.assertNotIn("actual", self.row())
        self.schedule["SEA"].update(pre=False, final=True)
        settle(self.card, self.schedule, stats, self.kick)
        self.assertEqual(self.row()["actual"], 12)
        self.assertEqual(self.row()["best"], ["sleeper", "current"])
        stats["1"]["rec_yd"] = 130
        settle(self.card, self.schedule, stats, self.kick)
        self.assertEqual(self.row()["best"], ["independent"])
        self.assertEqual(self.row()["errors"]["independent"], 0)
        self.assertEqual(self.row()["current"], 13)

    def test_missing_stats_and_real_zero(self):
        self.save(self.early)
        self.schedule["SEA"].update(pre=False, final=True)
        settle(self.card, self.schedule, {}, self.kick)
        self.assertNotIn("actual", self.row())
        settle(self.card, self.schedule, {"1": {"gp": 1}}, self.kick)
        self.assertEqual(self.row()["actual"], 0)
        self.assertEqual(self.row()["best"], ["sleeper"])

    def test_no_sleeper_is_not_zero(self):
        self.roster["1"]["sleeper"] = None
        self.save(self.early)
        self.schedule["SEA"].update(pre=False, final=True)
        settle(self.card, self.schedule, {"1": {"gp": 1}}, self.kick)
        self.assertNotIn("best", self.row())

    def test_roster_changes_only_before_lock(self):
        self.save(self.early)
        self.roster.clear()
        self.save(self.early)
        self.assertFalse(self.card["rows"])

    def test_worker_matches_default_app(self):
        from app import Lab
        lab = Lab(1000)
        capture = lab.run({"live": False}, projections_only=True)
        display = lab.run({})["forecasts"]
        for i, v in capture.items():
            self.assertEqual(display[i]["benchmark"], v["benchmark"])
            self.assertEqual(display[i]["independent"]["ppr"], v["independent"]["ppr"])
