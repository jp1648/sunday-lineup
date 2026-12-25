import unittest
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import waivers as w


class WaiverTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.teams = {
            1: dict(players=["starter"], starters=["starter"], reserve=["ir"]),
            2: dict(players=["taken"], starters=["taken"], taxi=["taxi"]),
        }
        self.params = dict(player="free", starter="starter", slot=0)

    def pool(self, role="FLEX", minutes=5):
        ids = ["starter", "free", "taken", "taxi", "ir", "bye"]
        players = {i: ("RB", "A" if i != "bye" else "B", None, i) for i in ids}
        lab = SimpleNamespace(
            artifact={"players": players}, enhanced={}, m=SimpleNamespace(report={})
        )
        board = {
            "A": dict(
                pre=True, kick=(self.now + timedelta(minutes=minutes)).isoformat()
            )
        }
        with (
            patch.dict(w.C, teams=2, slots=[role]),
            patch.object(w, "P", players),
            patch.object(w, "read", side_effect=[[{"mine": 1}], [players]]),
            patch.object(w, "projection", return_value=10),
        ):
            return w.catalog(lab, self.teams, board, players, self.now)

    def test_flex_filters_owned_ir_taxi_and_bye(self):
        pool = self.pool()
        self.assertEqual([p["id"] for p in pool["players"]], ["free"])
        self.assertEqual(w.choose(pool, self.params)[2], "benchmark")

    def test_missing_roster_fails_closed(self):
        del self.teams[2]
        with self.assertRaises(ValueError):
            self.pool()

    def test_kickoff_and_slot(self):
        self.assertFalse(self.pool(minutes=0)["slots"])
        self.assertFalse(self.pool("QB")["players"])

    def test_reject_stale_or_unsupported(self):
        pool = self.pool()
        for changes in (
            dict(starter="old"),
            dict(player="taken"),
            dict(slot=False),
            dict(engine="enhanced"),
            dict(season=-1),
        ):
            with self.assertRaises(ValueError):
                w.choose(pool, self.params | changes)

    def result(self, i):
        return dict(
            run=str(i),
            saved=f"{i:02d}",
            player={"id": "free"},
            starter={"id": "starter"},
            engine="benchmark",
        )

    def test_reopen_and_deduplicate(self):
        body = None
        for i in range(32):
            body, _ = w.database(body, self.result(i))
        body, _ = w.database(body, self.result(31))
        _, rows = w.database(body)
        self.assertEqual(rows, [self.result(i) for i in range(31, 1, -1)])

    @patch("waivers.Archive")
    def test_conflicting_write_reloads_latest(self, archive):
        http = archive.return_value.http
        archive.return_value.url = "https://example.invalid"
        archive.return_value.path = "/objects"
        first = Mock()
        first.json.return_value = {}
        second = Mock()
        second.json.return_value = {"items": [{"name": "week/999999999.sqlite"}]}
        http.get.side_effect = [
            first,
            second,
            Mock(content=w.database(None, self.result(1))[0]),
        ]
        http.post.side_effect = [Mock(status_code=412), Mock(status_code=200)]
        self.assertEqual(w.history(self.result(2)), [self.result(2), self.result(1)])
        self.assertEqual(http.post.call_args.kwargs["params"]["ifGenerationMatch"], 0)
