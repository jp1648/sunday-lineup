import json, unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from app import Lab
from data import C, D
from independent import apply_live, market_change
from pulse import live_score, markets, progress
from train_sunday import error_curves, replay_draws


class Independent(unittest.TestCase):
    def setUp(self):
        self.lab = Lab(1300)

    def test_forecast_independence(self):
        lab = self.lab
        a = lab.run({"engine": "independent"})
        json.dumps(a, allow_nan=False)
        for row in lab.m.info:
            row["base"] = 42
            row["pred"] = 30
        lab.m.pool = {}
        lab.m.sd[:] = 100
        lab.z *= 10
        b = lab.run({"engine": "independent"})
        self.assertEqual(a["ppr"], b["ppr"])
        self.assertNotEqual(
            a["forecasts"]["11435"]["benchmark"], b["forecasts"]["11435"]["benchmark"]
        )
        self.assertEqual(set(a["forecasts"]), set(lab.m.ids))
        self.assertEqual(set(lab.m.pos), set(C["shape"]))
        for v in a["forecasts"].values():
            self.assertAlmostEqual(v["independent"]["ppr"], v["mean"])

    def test_replacement_and_unavailable(self):
        def run(v):
            return self.lab.run(dict(engine="independent", status={"9753": [v, 1]}))[
                "forecasts"
            ]["11435"]["independent"]

        self.assertEqual(run(1)["lift"], 0)
        self.assertGreater(run(0)["volume"], run(1)["volume"])
        self.assertEqual(
            self.lab.run(dict(engine="independent", status={"11435": [0, 1]}))["ppr"][
                "11435"
            ],
            0,
        )

    def test_market_filter(self):
        line = dict(
            sport="nfl",
            game_id="202611630",
            subject_id="11435",
            status="active",
            game_status="pre_game",
            wager_type="rushing_yards",
            options=[
                dict(
                    outcome=k,
                    subject_team="SEA",
                    status="active",
                    line_type="normal",
                    outcome_value=65.5,
                )
                for k in ["over", "under"]
            ],
        )
        lines = markets(
            [
                line,
                dict(line, wager_type="fantasy_points"),
                dict(line, game_id="202611530", wager_type="receiving_yards"),
            ],
            self.lab.meta["players"],
        )
        self.assertEqual(lines, {"11435": {"rushing_yards": 65.5}})
        self.assertAlmostEqual(
            market_change(lines["11435"], {"rushing_yards": 55.5}, 0.25), 0.25
        )

    def test_live(self):
        game = progress(
            dict(
                status=dict(
                    type=dict(state="in", shortDetail="Half"), period=2, clock=0
                ),
                competitions=[dict(competitors=[])],
            )
        )
        self.assertEqual(game["remaining"], 0.5)
        box = live_score(dict(rec=2, rush_yd=35, rush_td=1), game)
        self.assertEqual(box["points"], 11.5)
        a = np.array([[1200.0, 300], [1200.0, 600]])
        apply_live(a, ["one", "two"], {"one": box})
        self.assertEqual(a[:, 0].tolist(), [1750, 1750])
        self.lab.pulse.state["live"] = {"9225": {**box, "remaining": 0}}
        for e in ["independent", "events", "benchmark"]:
            result = self.lab.run(dict(engine=e))
            self.assertEqual(result["forecasts"]["9225"]["bounds"], [11.5] * 7)
            self.assertNotIn("9225", result["options"])
            self.assertIn("9225", self.lab.run(dict(engine=e, live=False))["options"])

    def test_validation_sample(self):
        data = pd.read_csv(D / "independent-backtest.csv")
        self.assertFalse(data.duplicated(["season", "week", "id"]).any())
        self.assertEqual(set(data.season), {2025, 2026})
        self.assertTrue(
            (data.season * 100 + data.week < C["season"] * 100 + C["week"]).all()
        )
        self.assertTrue((data.low <= data.high).all())
        self.assertEqual(len(data), self.lab.meta["backtest"]["all"]["n"])
        for k in ("sleeper", "independent"):
            self.assertEqual(
                round((data.actual - data[k]).abs().mean(), 3),
                self.lab.meta["backtest"]["all"][k],
            )
