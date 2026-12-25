import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from target_component import predict, simulate


def slate(week=4):
    return pd.DataFrame(
        dict(
            season=2026,
            week=week,
            team="LAR",
            id=["a", "b", "c", "d"],
            pos=["WR", "WR", "TE", "QB"],
            rec_tgt=[6, 6, 0, 0],
            pass_att=[0, 0, 0, 10],
        ),
        index=[40, 21, 3, 8],
    )


def games():
    return pd.DataFrame(
        dict(
            season=2026,
            week=[1, 1, 3, 3, 4, 4],
            team="LA",
            id=["a", "b"] * 3,
            targets=[2, 8, 0, 10, 10, 0],
            budget=10,
        )
    )


class CompetitionTests(unittest.TestCase):
    @patch("target_component._history", return_value=games())
    def test_strictly_prior_and_clamped(self, history):
        frame = slate()
        result = predict(frame)
        self.assertTrue(result.index.equals(frame.index))
        self.assertAlmostEqual(result.sum(), 10)
        self.assertLess(result.iloc[0], result.iloc[1])
        self.assertEqual(result.iloc[2], 0)
        history.return_value = games().query("week < 4")
        np.testing.assert_array_equal(predict(frame), result)

    @patch("target_component._history", return_value=games())
    def test_week_one_and_replay_parity(self, _):
        week1 = slate(1)
        week4 = slate()
        rows = pd.concat([week4, week1])
        np.testing.assert_allclose(predict(rows), np.r_[predict(week4), [5, 5, 0, 0]])
        week1["pass_att"] = 0
        np.testing.assert_array_equal(predict(week1), [6, 6, 0, 0])

    @patch("target_component._history", return_value=games())
    def test_one_target_one_recipient(self, _):
        rows = slate()
        draws = simulate(rows, 100000, 1337)
        np.testing.assert_array_equal(draws, simulate(rows, 100000, 1337))
        np.testing.assert_array_equal(draws.sum(1), 10)
        np.testing.assert_allclose(draws.mean(0), predict(rows), atol=0.03)
        self.assertLess(np.cov(draws[:, 0], draws[:, 1])[0, 1], 0)
        attempts = np.arange(20)
        np.testing.assert_array_equal(
            simulate(rows, 20, 1337, attempts).sum(1), attempts
        )
        with self.assertRaises(ValueError):
            simulate(pd.concat([rows, slate(1)]), 20, 1337)
        with self.assertRaises(ValueError):
            simulate(rows, 20, 1337, -attempts)

    @patch("target_component._history", return_value=games())
    def test_no_opportunities(self, _):
        rows = slate().assign(rec_tgt=0)
        np.testing.assert_array_equal(simulate(rows, 200, 1), 0)
        with self.assertRaises(ValueError):
            simulate(rows, 200, 1, np.ones(200, dtype=int))
