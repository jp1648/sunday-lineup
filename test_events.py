import unittest

import numpy as np

from app import Lab
from data import C
from evaluate import SETTINGS
from events import allocate, simulate
from opportunities import profile


class EventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = Lab(3000)

    def test_budget(self):
        rng = np.random.default_rng(1)
        n = 500
        budget = rng.poisson(20, n)
        draws = allocate(
            rng,
            budget,
            {1: np.full(n, 13.0), 2: np.full(n, 10.0), 3: np.zeros(n)},
            22.0,
        )
        self.assertTrue((sum(draws.values()) <= budget).all())
        self.assertTrue((draws[3] == 0).all())

    def test_no_future(self):
        p = profile(2026, 13, "13670")
        self.assertEqual(p["games"], 4)
        self.assertEqual(p["targets"], 3.25)

    def test_scores(self):
        m = self.lab.m
        scores, lines = simulate(
            m, 2026, 16, np.ones((2500, len(m.ids))), {}, SETTINGS, 42
        )
        for j, line in enumerate(lines):
            self.assertTrue(np.isfinite(scores[:, j]).all())
            if "rec" in line:
                self.assertTrue((line["rec"] <= line["rec_tgt"]).all())
                self.assertTrue((line["rec_td"] <= line["rec"]).all())
                self.assertTrue((line["goal_att"] <= line["rush_att"]).all())
                self.assertTrue((line["rush_td"] <= line["rush_att"]).all())
                if "routes" in line:
                    self.assertTrue((line["rec_tgt"] <= line["routes"]).all())
            if "pass_att" in line:
                self.assertTrue(
                    (line["pass_cmp"] + line["pass_int"] <= line["pass_att"]).all()
                )
            for row in [0, 777]:
                actual = sum(C["ppr"].get(k, 0) * v[row] for k, v in line.items())
                self.assertEqual(round(actual * 100), scores[row, j])

    def test_comparisons(self):
        for e in ["events", "benchmark"]:
            lineup = self.lab.star.copy()
            lineup[1], lineup[6] = lineup[6], lineup[1]
            a = self.lab.run({"engine": e, "lineup": lineup, "slot": 6})
            p = a["duels"]["13670"]["11435"]
            self.assertAlmostEqual(
                p["win"] + p["tie"] + a["duels"]["11435"]["13670"]["win"], 1
            )
            for f in a["forecasts"].values():
                self.assertGreaterEqual(f["ten"], f["fifteen"])
                self.assertGreaterEqual(f["fifteen"], f["twenty"])
                if e == "events":
                    self.assertAlmostEqual(
                        sum(f["details"]["parts"].values()), f["mean"]
                    )

    def test_injuries(self):
        cfg = {"engine": "events", "status": {"11435": [0, 1], "7523": [0, 1]}}
        d = self.lab.run(cfg)
        self.assertEqual(d["ppr"]["11435"], 0)
        self.assertEqual(d["ppr"]["7523"], 0)
        self.assertEqual(d["ppr"], self.lab.run(cfg)["ppr"])
        for key in ["bust", "engine"]:
            with self.assertRaises(ValueError):
                self.lab.run({key: -2})

    def test_transfer(self):
        def scenario(load):
            return self.lab.run({"engine": "events", "status": {"9753": [1, load]}})[
                "ppr"
            ]

        a, b = scenario(1), scenario(0)
        self.assertGreater(b["11435"], a["11435"])
        self.assertEqual(b["13670"], a["13670"])
