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

    def test_result_without_forecast_stays_unpaired(self):
        self.save(self.early)
        self.card["rows"]["1"].update(saved=self.kick.isoformat(), actual=13.7, final=True)
        row = self.row()
        self.assertEqual(row["playerId"], "1")
        self.assertEqual(row["actual"], 13.7)
        for field in ("saved", "current", "errors", "best"):
            self.assertNotIn(field, row)

    def test_game_events_lock_and_final_only(self):
        self.f["1"]["events"] = 7
        self.save(self.early)
        self.card["rows"]["1"]["actual"] = 4
        self.assertNotIn("actual", self.row())
        self.f["1"]["events"] = 42
        self.save(self.kick)
        self.assertEqual(self.row()["events"], 7)

    def test_last_pregame_and_race(self):
        self.save(self.early)
        self.f["1"]["benchmark"] = 15
        self.save(self.kick - timedelta(seconds=2))
        self.f["1"]["benchmark"] = 20
        self.save(self.kick)
        self.assertEqual(self.row()["current"], 15)
        self.assertTrue(self.row()["locked"])

    def test_enhanced_freezes_and_scores_separately(self):
        self.f["1"].update(enhanced=12.5, optimized=11.5, practice="Limited")
        self.save(self.early)
        self.f["1"]["enhanced"] = 99
        self.save(self.kick)
        self.schedule["SEA"].update(pre=False, final=True)
        settle(self.card, self.schedule, {"1": {"gp": 1, "rec": 3}}, self.kick)
        self.assertEqual(self.row()["optimizedError"], 8.5)
        self.assertEqual(self.row()["enhancedError"], 9.5)
        self.assertEqual(self.row()["practice"], "Limited")
        self.assertEqual(len(self.row()["errors"]), 3)

    def test_component_snapshot_and_stat_corrections(self):
        self.f["1"].update(typical=9, components={"rec": 4.1, "rec_td": 0.2})
        self.save(self.early)
        self.f["1"]["typical"] = 12
        self.save(self.kick)
        self.assertNotIn("actualComponents", self.row())
        self.schedule["SEA"].update(pre=False, final=True)
        for rec in (2, 3):
            settle(self.card, self.schedule, {"1":{"gp":1,"rec":rec}}, self.kick)
            row = self.row()
            self.assertEqual(row["typicalError"], 9 - rec)
            self.assertEqual(row["actualComponents"], {"rec":rec,"rec_td":0})
            self.assertAlmostEqual(row["componentErrors"]["rec"], 4.1 - rec)
        self.card["rows"]["1"]["saved"]=self.kick.isoformat()
        self.assertNotIn("components",self.row())
        self.assertNotIn("typical",self.row())

    def test_v2_pregame_interval_and_final_correction(self):
        self.f["1"].update(v2=8, v2Range=[4,8,14])
        self.save(self.early)
        self.f["1"].update(v2=25, v2Range=[16,25,29])
        self.save(self.kick)
        self.assertNotIn("v2Error", self.row())
        self.schedule["SEA"].update(pre=False, final=True)
        settle(self.card,self.schedule,{"1":{"gp":1,"rec":4}},self.kick)
        self.assertTrue(self.row()["v2Covered"])
        self.assertEqual(self.row()["v2Error"],4)
        settle(self.card,self.schedule,{"1":{"gp":1,"rec":3}},self.kick)
        self.assertFalse(self.row()["v2Covered"])
        self.assertEqual(self.row()["v2Error"],5)
        self.card["rows"]["1"]["saved"]=self.kick.isoformat()
        for key in ("v2","v2Range","v2Covered","v2Error"):
            self.assertNotIn(key,self.row())

    def test_v3_lock_range_alert_and_workload(self):
        self.f["1"].update(v3=10, v3Range=[4,10,15], v3Role={"carries":10}, v3Alert={"high":15,"low":9})
        self.save(self.early)
        self.f["1"]["v3"]=99
        self.save(self.kick)
        self.assertNotIn("v3Error", self.row())
        self.schedule["SEA"].update(pre=False, final=True)
        settle(self.card,self.schedule,{"1":{"gp":1,"rec":6,"rush_att":11}},self.kick)
        self.assertEqual(self.row()["v3Error"],4)
        self.assertTrue(self.row()["v3Covered"])
        self.assertEqual(self.row()["v3ActualRole"]["carries"],11)
        self.assertNotIn("snaps",self.row()["v3ActualRole"])
        self.card["rows"]["1"]["saved"]=self.kick.isoformat()
        self.assertFalse(any(k.startswith("v3") for k in self.row()))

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
        events = lab.run({"engine": "events", "live": False})["forecasts"]
        for i, v in capture.items():
            self.assertAlmostEqual(events[i]["mean"], v["events"])
            self.assertEqual(display[i]["optimized"], v["optimized"])
            self.assertEqual(display[i]["benchmark"], v["benchmark"])
            self.assertEqual(display[i]["independent"]["ppr"], v["independent"]["ppr"])

class PairTests(unittest.TestCase):
    def test_earliest_kickoff_wins(self):
        case=TrackerTests()
        case.setUp()
        case.roster["1"]["slot"]="FLEX"
        case.roster["2"]=dict(case.roster["1"],starter=False,pos="WR",teamCode="BUF")
        case.schedule["BUF"]=dict(case.schedule["SEA"],kick=(case.kick+timedelta(days=1)).isoformat())
        case.f["1"].update(v4=dict(rank=12,slope=.15),v2=9)
        case.f["2"]=dict(case.f["1"],v4=dict(rank=11,slope=.15),v2=10)
        case.save(case.early)
        p=case.card["v4Pairs"][0]["p"]
        case.f["2"]["v4"]=dict(rank=20,slope=.15)
        case.save(case.kick)
        self.assertEqual(case.card["v4Pairs"][0]["p"],p)
        for i,row in case.card["rows"].items():
            row.update(actual=12-int(i),final=True)
        result=report(case.card,case.kick+timedelta(days=2))["v4Review"][0]
        self.assertTrue(result["correct"])
        self.assertFalse(result["v2Correct"])
