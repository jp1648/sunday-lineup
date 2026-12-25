import unittest
import zipfile
from io import BytesIO

import pandas as pd

from free_props import hq_sample, normalize, snapshots


class FreePropsTests(unittest.TestCase):
    def setUp(self):
        self.kick = pd.Timestamp("2026-11-08T18:00:00Z")
        self.player = {
            "season": 2026,
            "week": 9,
            "id": "7",
            "gsis_id": "sample",
            "name": "ajexample",
            "team": "LA",
            "opp": "BUF",
            "kick": self.kick,
        }
        self.line = {
            "kick": self.kick,
            "sportsbook": "FanDuel",
            "market": "Receiving Yards",
            "player": "A.J. Example Jr.",
            "game": "Los Angeles Rams @ Buffalo Bills",
            "line": 56.5,
            "over_odds": -110,
            "under_odds": -110,
            "captured_at": self.kick - pd.Timedelta(hours=2),
            "revision": "mock",
        }

    def test_pregame_last_commit_respects_asof(self):
        times = [self.kick - pd.Timedelta(hours=h) for h in [-1, 0, 1, 2, 144]]
        commits = pd.DataFrame({"captured_at": times, "sha": list("abcde")})
        games = pd.DataFrame([self.player])
        for hour, expected in [(-1, ["c"]), (2, ["d"]), (3, [])]:
            rows = snapshots(games, commits, self.kick - pd.Timedelta(hours=hour))
            self.assertEqual(rows.sha.tolist(), expected)

    def test_two_sided_pregame_matching_only(self):
        invalid = [
            {"under_odds": None},
            {"line": 85, "over_odds": 350, "under_odds": -450},
            {"game": "Los Angeles Chargers @ Buffalo Bills"},
            {"market": "Alt Receiving Yards"},
            {"captured_at": self.kick},
            {"captured_at": self.kick - pd.Timedelta(minutes=5)},
        ]
        lines = [dict(self.line, **d) for d in invalid]
        results = normalize(
            pd.DataFrame(lines + [self.line]),
            pd.DataFrame([self.player]),
            self.kick - pd.Timedelta(hours=1),
        )
        self.assertEqual(len(results), 1)
        row = results.iloc[0]
        self.assertEqual(
            (row.id, row.market, row.book, row.line),
            ("7", "receiving_yards", "fanduel", 56.5),
        )
        self.assertAlmostEqual(row.over_decimal, 1 + 100 / 110)
        self.assertEqual(
            (row.phase, row.timestamp_type, row.revision),
            ("snapshot", "git_commit", "mock"),
        )

    def test_ambiguous_names_excluded(self):
        players = pd.DataFrame(
            [self.player, dict(self.player, id="8", team="BUF", opp="LA")]
        )
        self.assertTrue(normalize(pd.DataFrame([self.line]), players, self.kick).empty)

    def test_endzone_requires_timestamp_and_id(self):
        row = dict(
            self.line,
            gsis_id="sample",
            home="BUF",
            away="LA",
            game_id="2026_09_LA_BUF",
            captured_at="2026-11-08T16:00Z",
            market="player_reception_yds",
            sportsbook="DraftKings",
        )
        del row["kick"]
        rows = [
            row,
            dict(row, captured_at="2026-11-08T15:00"),
            dict(row, gsis_id="bad"),
            dict(row, captured_at="2026-11-08T18:00Z"),
        ]
        result = normalize(
            pd.DataFrame(rows),
            pd.DataFrame([self.player]),
            self.kick,
            provider="EndzoneAPI",
        )
        self.assertEqual(result.timestamp_type.tolist(), ["captured"])
        self.assertEqual(result.book.tolist(), ["draftkings"])

    def test_hq_ignores_grades_and_preserves_precise_capture(self):
        archive = BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr(
                "player_props_2026.csv",
                "game_id,player_id,bookmaker,market,line,over_odds,under_odds,captured_at,actual,result\n2026_09_LA_BUF,sample,betmgm,player_receptions,4.5,-110,-110,2026-11-08 17:00:00+00,999,over",
            )
        raw = hq_sample(archive)
        self.assertFalse({"actual", "result"} & set(raw.columns))
        q = normalize(
            raw, pd.DataFrame([self.player]), self.kick, provider="SportsDataHQ"
        )
        self.assertEqual(q.captured_at.tolist(), [self.kick - pd.Timedelta(hours=1)])
        self.assertEqual(q.line.tolist(), [4.5])
