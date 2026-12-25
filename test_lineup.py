import unittest
from unittest.mock import patch

from lineup import Model, points, roster


class Tests(unittest.TestCase):
    def test_kicker(self):
        self.assertAlmostEqual(
            points(
                {"fgm": 1, "fgm_yds_over_30": 18, "xpmiss": 1},
                {"fgm": 3, "fgm_yds_over_30": 0.1, "xpmiss": -1},
            ),
            3.8,
        )

    def test_opponent_by_position(self):
        model = Model()
        model.learn([(1, "a", "WR", "A", "B", 20), (1, "b", "WR", "B", "A", 10)])
        self.assertGreater(model.adjustment("B", "WR"), 1)
        self.assertLess(model.adjustment("A", "WR"), 1)
        self.assertEqual(model.adjustment("B", "TE"), 1)
        self.assertIsNone(model.project("a", "B", "WR"))

    def test_no_leakage(self):
        model = Model()
        rows = [(w, "a", "RB", "A", "B", 10) for w in range(1, 5)]
        rows += [(5, "a", "RB", "A", "B", 35), (5, "b", "RB", "B", "A", 100)]
        self.assertEqual(model.learn(rows), [(25, 25)])
        self.assertEqual(model.project("a", "B", "RB")[1], 15)

    @patch.dict("os.environ", SLEEPER_LEAGUE_ID="x")
    @patch("lineup.get")
    def test_single_owner(self, get):
        get.side_effect = [
            {"user_id": "1"},
            [
                {"name": "Sample League 2", "league_id": "y"},
                {"name": "Sample League", "league_id": "x"},
            ],
            [{"owner_id": "2"}, {"owner_id": "1"}],
        ]
        self.assertEqual(roster("sample", 2026)[1]["owner_id"], "1")
        get.assert_called_with("league/x/rosters")

    @patch.dict("os.environ", SLEEPER_LEAGUE_ID="")
    @patch("lineup.get")
    def test_ambiguous_league(self, get):
        get.side_effect = [{"user_id": "1"}, [{"league_id": "x"}, {"league_id": "y"}]]
        with self.assertRaisesRegex(SystemExit, "SLEEPER_LEAGUE_ID"):
            roster("sample", 2026)


if __name__ == "__main__":
    unittest.main()
