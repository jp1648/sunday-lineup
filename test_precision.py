import unittest

import pandas as pd

from app import Lab
from interval_lab import fit, interval, reference
from point_lab import fit_calibrator
from precision import join, median_test, paired


class PrecisionTests(unittest.TestCase):
    def sample(self):
        return pd.DataFrame(
            {
                "season": [2025] * 300 + [2026] * 40,
                "week": [1] * 320 + [2] * 20,
                "pos": "RB",
                "actual": [8.0] * 300 + [13.0] * 40,
                "low": 5.0,
                "high": 15.0,
                "mean": 10.0,
                "base": 10.0,
                "id": [str(i) for i in range(340)],
            }
        )

    def test_future_isolation(self):
        x = self.sample()
        before = fit(x, "independent", 2026, 1)
        _, adjustment = median_test(x, 2026)
        x.loc[x.season == 2026, "actual"] = 5000.0
        self.assertEqual(before, fit(x, "independent", 2026, 1))
        self.assertEqual(adjustment, median_test(x, 2026)[1])
        with self.assertRaises(ValueError):
            fit_calibrator(x, 2026)

    def test_week_cutoff(self):
        x = self.sample()
        model = fit(x, "benchmark", 2026, 2)
        self.assertEqual(model["n"], 320)
        x.loc[x.week == 2, "actual"] = 100.0
        self.assertEqual(model, fit(x, "benchmark", 2026, 2))
        self.assertEqual(interval(fit(x, "events", 2026, 1), "RB", 10, 5, 15), (5, 15))

    def test_key_guards(self):
        x = self.sample()
        with self.assertRaises(ValueError):
            join(x, x.assign(actual=0.0))
        with self.assertRaises(pd.errors.MergeError):
            join(x, pd.concat([x, x]))

    def test_paired_errors(self):
        x = self.sample()
        stats = paired(x, x.actual + 2, x.actual + 1)
        self.assertEqual(stats["change"], 50)
        self.assertEqual(stats["ci"], [50, 50])

    def test_no_simulation_change(self):
        lab = Lab(1600)
        lab.precision = {}
        original = lab.run({})
        lab.precision = {"benchmark": dict.fromkeys(set(lab.m.pos), -1.0)}
        new = lab.run({})
        self.assertEqual(new["ppr"], original["ppr"])
        self.assertEqual(new["options"], original["options"])
        self.assertTrue(any(x["reference"] for x in new["forecasts"].values()))
        overridden = lab.run({"hazard": 0})
        self.assertFalse(any(x["reference"] for x in overridden["forecasts"].values()))
        self.assertIsNone(reference("benchmark", "RB", 5, [], 2, lab.precision))
        self.assertEqual(
            reference("events", "RB", 14, [], 10, {"events": {"RB": -1}}),
            {"typical": 12},
        )
