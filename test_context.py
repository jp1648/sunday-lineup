import unittest
from app import Lab
from feeds import penalty
from usage import play_chance, rb_errors, promotion, season
from model import P
from data import read


class ContextTests(unittest.TestCase):
    def test_roles(self):
        proj = read("2026-16-projections")[0]
        report = {"4866": ["IR"], "11577": ["Out"]}
        self.assertIn(
            "Saquon Barkley",
            promotion("9225", P, report, proj, season(2026)["9225"][-5:]),
        )
        self.assertFalse(promotion("9225", P, report, {}, []))

    def test_weather(self):
        self.assertEqual(penalty({}), 0)
        for wx in [dict(wind=20), dict(wind=10, gust=30), dict(temp=15), dict(rain=99)]:
            self.assertGreater(penalty(wx), 0)

    def test_injury(self):
        self.assertEqual(play_chance("Out", "Concussion"), 0)
        self.assertLess(
            play_chance("Questionable", "Concussion"), play_chance("Questionable")
        )
        self.assertLess(
            play_chance("Questionable", "Ankle", "DNP"),
            play_chance("Questionable", "Ankle", "Full"),
        )

    def test_rams(self):
        self.assertFalse(rb_errors(2026, 1))
        r = rb_errors(2026, 16)["LA"]
        self.assertEqual(r["count"], 14)
        self.assertLess(r["actual"], r["projected"])
        self.assertLess(r["rushing"], r["receiving"])

    def test_goal_line(self):
        lab = Lab(3000)
        for mode in ["benchmark", "events"]:

            def run(active, share):
                return lab.run(
                    dict(engine=mode, status={"9753": [active, 1]}, goal_transfer=share)
                )["ppr"]["11435"]

            self.assertGreater(run(0, 1), run(0, 0))
            self.assertEqual(run(1, 1), run(1, 0))
