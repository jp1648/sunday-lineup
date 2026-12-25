import unittest

from app import Lab
from usage import estimate


class Scenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = Lab(4000)

    def test_configured_draw_count(self):
        from data import C

        self.assertEqual(Lab.__init__.__defaults__[0], C["simulations"])
        for engine in ("benchmark", "events"):
            result = self.lab.run({"engine": engine})
            self.assertEqual(result["n"], self.lab.meta["n"])
            p = result["original"]["win"]
            self.assertAlmostEqual(
                result["original"]["se"], (p * (1 - p) / 4000) ** 0.5
            )

    def test_prior_only(self):
        prediction, _, games = estimate(2026, 13, "13670", "WR", "PHI")
        self.assertIsNotNone(prediction)
        self.assertEqual(games[-1][0], 12)

    def test_allocation(self):
        lineup = self.lab.star.copy()
        lineup[1], lineup[6] = lineup[6], lineup[1]
        full, limited, out = [
            self.lab.run({"lineup": lineup, "slot": 6, "status": {"9753": [1, v]}})[
                "options"
            ]
            for v in (1, 0.5, 0)
        ]
        self.assertLess(full["11435"]["mean"], limited["11435"]["mean"])
        self.assertLess(limited["11435"]["mean"], out["11435"]["mean"])
        self.assertEqual(full["13670"]["mean"], out["13670"]["mean"])
        self.assertGreater(full["13670"]["mean"], full["11435"]["mean"])
        self.assertGreater(out["11435"]["mean"], out["13670"]["mean"])

    def test_bounds(self):
        with self.assertRaises(ValueError):
            self.lab.run({"hazard": 2})
        with self.assertRaises(ValueError):
            self.lab.run({"lineup": self.lab.star[:1] * 10})
        self.assertEqual(
            self.lab.run({"slot": 0, "status": {"7523": [0, 1]}})["options"]["7523"][
                "mean"
            ],
            0,
        )

    def test_settings(self):
        r = self.lab.run({"usage_weight": 0, "defense_weight": 0, "market_weight": 0})[
            "options"
        ]
        self.assertAlmostEqual(r["13670"]["model"], 11.67)

    def test_all_player_ranges(self):
        result = self.lab.run({})
        self.assertEqual(len(result["forecasts"]), len(self.lab.m.ids))
        for i, x in result["forecasts"].items():
            self.assertEqual(sorted(x["bounds"]), x["bounds"])
            if i in self.lab.ids:
                self.assertAlmostEqual(x["mean"], result["ppr"][i])
            self.assertAlmostEqual(
                x["mean"],
                sum(
                    x[k]
                    for k in (
                        "blend",
                        "market",
                        "weather",
                        "defense",
                        "teammates",
                        "availability",
                        "simulation",
                    )
                ),
            )
            self.assertTrue(0 <= x["close"] <= 1)

    def test_what_if_running_back(self):
        from data import read

        meta = read("2026")[0]
        team = meta["teams"][str(meta["mine"])]
        self.assertEqual(self.lab.star, team["starters"])
        for i in self.lab.meta["extras"]:
            self.assertNotIn(i, team["players"])
            if self.lab.meta["players"][i]["pos"] == "RB":
                for mode in ["benchmark", "events"]:
                    for slot in (1, 7):
                        result = self.lab.run({"engine": mode, "slot": slot})
                        self.assertGreater(result["options"][i]["mean"], 0)
                    self.assertNotIn(
                        i, self.lab.run({"engine": mode, "slot": 0})["options"]
                    )


class LiveBackfields(unittest.TestCase):
    def test_replacement_has_no_second_transfer(self):
        from unittest.mock import patch
        from data import read

        saved = read("2026-16-projections")[0]
        lines = {
            "11435": dict(saved["11435"], rush_att=13, rush_yd=48),
            "4018": dict(rush_att=9, rush_yd=31, rec_tgt=2),
        }
        with patch("app.latest_lines", lines):
            lab = Lab(1000)
        m = lab.m
        self.assertNotIn("9753", m.pool)
        self.assertEqual(m.pool["4018"]["rush_att"], 9)
        self.assertNotIn("goal_att", lines["4018"])
        row = lab.meta["players"]["11435"]
        self.assertTrue(row["splitChanged"])
        self.assertEqual(row["base"], row["sleeper"])
        self.assertEqual(row["carries"], 13)
        self.assertEqual(m.projections["13670"], saved["13670"])
        for engine in ("benchmark", "events", "enhanced"):
            status = {i: [int(i != "9753"), 1] for i in lab.keys}
            f = lab.run({"engine": engine, "status": status})["forecasts"]["11435"]
            self.assertEqual(f["teammates"], 0)
            self.assertIsNone(f["optimized"])

    def test_no_live_carries_preserves_team_snapshot(self):
        from model import refresh_backfields

        old = {"11435": {"rush_att": 10}}
        self.assertEqual(refresh_backfields(old, {"4018": {}}), (old, set()))
