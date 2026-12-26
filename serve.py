"""Single-request Cloud Run server with a five-minute release check."""
from http.server import HTTPServer
import importlib
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import releases
from data import C, D


class Sunday:
    def __init__(self):
        self.handler = None
        self.next_check = 0
        self.week = C["week"]
        self.refresh()

    def refresh(self):
        self.next_check = time.monotonic() + 300
        item = releases.latest(self.week)
        if not item and self.handler:
            return
        if item:
            # Build a separate data directory and drop cached week-specific modules.
            # The HTTP server is serial, so no in-flight scenario is interrupted.
            week, payload = item
            folder = Path(tempfile.mkdtemp(dir=D))
            for source in D.iterdir():
                if source.is_file():
                    shutil.copyfile(source, folder/source.name)
            releases.install(payload, week, folder)
            os.environ["SIM_DATA"] = str(folder)
            for mod in ("app","data","model","events","usage","independent","opportunities",
                        "sleeper_median","components","v2_runtime","v2_positions","v5","free_props","v4","v3","v3_frame","v3_usage","v3_situations","target_component","td_component","waivers","enhanced","unit_lab","script_lab","stat_props","market_lab","matchup_lab","interval_lab",
                        "feeds","lineup","pulse","sim","reliability","validation","tracker"):
                sys.modules.pop(mod, None)
            importlib.import_module("data").C["week"] = week
        app = importlib.import_module("app")
        app.initialize()
        self.handler = app.Handler
        self.week = app.C["week"]
        print("Serving model", self.week)

    def __call__(self, *args):
        if time.monotonic() >= self.next_check:
            try:
                self.refresh()
            except Exception as exc:
                print("Retaining last working model", type(exc).__name__)
        self.handler(*args)


if __name__ == "__main__":
    HTTPServer(("0.0.0.0", int(os.environ["PORT"])), Sunday()).serve_forever()
