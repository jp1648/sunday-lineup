import unittest
from unittest.mock import patch, Mock
from datetime import datetime, timezone, timedelta
import io
import json
import os
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile

from releases import BASE, YEAR, END, D, Bucket, install, files, latest, key
from trainer import check_time, audit


class ReleaseTests(unittest.TestCase):
    def test_reject_incomplete_or_started(self):
        now = datetime.now(timezone.utc)
        prior = {"t": {"final": True}}
        future = {"t": {"pre": True, "kick": (now+timedelta(hours=1)).isoformat()}}
        check_time(prior, future, now)
        for previous, upcoming in [({}, future), ({"t": {"final": False}}, future),
                                    (prior, {}), (prior, {"t": {"pre": False}})]:
            with self.assertRaises(ValueError):
                check_time(previous, upcoming, now)
        with self.assertRaises(ValueError):
            check_time(prior, future, now+timedelta(hours=1))

    @patch.dict(os.environ, MODEL_BUCKET="test")
    def test_reader_only_uses_weekly(self):
        store = Mock()
        store.get.return_value = b"validated"
        self.assertEqual(latest(BASE, store), (END, b"validated"))
        store.get.assert_called_once_with(key(END), optional=True)
        self.assertIsNone(latest(END, store))

    def test_no_overwrite(self):
        store = Bucket.__new__(Bucket)
        store.path = "/test"
        store.session = Mock()
        store.publish(key(END), b"data")
        self.assertEqual(store.session.post.call_args.kwargs["params"]["ifGenerationMatch"], 0)

    def test_only_expected_data_files(self):
        with TemporaryDirectory(dir=D) as tmp:
            for week, extra in [(END, None), (BASE, None), (END, "../app.py")]:
                data = io.BytesIO()
                with ZipFile(data, "w") as z:
                    for name in files(END):
                        z.writestr(name, json.dumps(dict(season=YEAR,week=week)))
                    if extra:
                        z.writestr(extra, "")
                if week == END and not extra:
                    install(data.getvalue(), END, Path(tmp))
                    self.assertEqual(set(os.listdir(tmp)), files(END))
                else:
                    with self.assertRaises(ValueError):
                        install(data.getvalue(), END, Path(tmp))

    def test_scoring_gate(self):
        stats = {"player": {"rec": 2, "rec_yd": 2}}
        rows = [{"starters": ["player"], "points": 2.2} for _ in range(10)]
        self.assertEqual(audit(rows, stats),10)
        rows[0]["points"] = 2.21
        with self.assertRaises(ValueError):
            audit(rows, stats)
