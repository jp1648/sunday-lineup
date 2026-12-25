import unittest

import numpy as np

from data import ppr_rules, read
from lineup import points
from model import Week, best
from sim import bracket, resolve, standings
from validation import audit


class Validation(unittest.TestCase):
    def test_full_ppr(self):
        rules = ppr_rules()
        self.assertEqual(points({"rec": 7, "rec_yd": 80, "rec_td": 1}, rules), 21)
        with self.assertRaises(ValueError):
            Week(2026, 16, [], dict(rules, rec=0.5))

    def test_every_score(self):
        for y, n in [(2025, 136), (2026, 150)]:
            df = audit(y)
            self.assertEqual(len(df), n)
            self.assertTrue((df.computed == df.actual).all())

    def test_flex(self):
        pos = np.array(
            ["QB", "QB", "RB", "RB", "WR", "WR", "TE", "TE", "RB", "WR", "K", "DEF"]
        )
        rank = np.arange(1.0, 13.0)[None, :]
        chosen = best(rank, pos)[0]
        self.assertEqual(chosen.sum(), 10)
        self.assertEqual(chosen[:2].sum(), 1)
        self.assertTrue(chosen[1])
        self.assertEqual(chosen[6:8].sum(), 2)
        self.assertFalse(best(np.full_like(rank, -np.inf), pos).any())

    def test_tie(self):
        self.assertEqual(
            resolve(np.zeros((2, 2)), 0, 1, np.array([2, 1]))[0].tolist(), [1, 1]
        )

    def test_bracket(self):
        m = read("2026")[0]
        seed = standings(m)
        games, title = bracket(m, np.zeros((2, 4, 10)), seed)
        self.assertTrue((title[:, seed == 1] == 1).all())
        self.assertEqual(np.isfinite(games[0]).sum(), 14)
        self.assertEqual(
            set(np.where(np.isfinite(games[0, :, 1]))[0] + 1),
            {g[side] for g in m["winners_bracket"] if g["r"] == 2 and not g.get("p")
             for side in ("t1", "t2")},
        )
        linked = {
            frozenset((x["t1"], x["t2"]))
            for k in ["winners_bracket", "losers_bracket"]
            for x in m[k]
            if x["r"] == 2
        }
        matches = read("2026-16-match")
        self.assertEqual(
            linked,
            {
                frozenset(r["roster_id"] for r in matches if r["matchup_id"] == j)
                for j in range(1, 6)
            },
        )

    def test_rng(self):
        m = read("2026")[0]
        w = Week(2026, 16, [m["teams"][str(m["mine"])]], m["scoring_settings"], True)

        def trial():
            return w.draw(
                np.random.default_rng(42), 100, [0.99], np.zeros((100, len(w.ids)))
            )[0]

        np.testing.assert_array_equal(trial(), trial())
