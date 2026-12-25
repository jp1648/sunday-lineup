"""Collect visible GameDay Analytics Prop Finder logs via a named agent-browser session."""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

BASE = "https://nfl.gamedayanalytics.net/prop-finder?mode=closing&sort=gp&order=DESC"
MARKETS = {"rushing_yards", "receiving_yards", "receptions", "passing_yards"}
CACHE = Path(os.environ["SIM_DATA"]) / "hardrock-logs"


def cli(*args):
    return subprocess.run(
        ["agent-browser", *args], capture_output=True, text=True, check=True, timeout=35
    ).stdout


def collect(page):
    cli("open", BASE + "&page=" + str(page))
    snap = cli("snapshot", "-i")
    buttons = re.findall(r'button "Log" \[ref=(e\d+)\]', snap)
    rows = json.loads(
        cli(
            "eval",
            '[...document.querySelectorAll(".pf-log-btn")].map(b=>[b.dataset.pid,b.dataset.prop,b.dataset.name])',
        )
    )
    if not buttons or len(buttons) != len(rows):
        raise ValueError("Unexpected market layout")
    for ref, (gsis, market, name) in zip(buttons, rows):
        if market not in MARKETS or not re.fullmatch(r"00-\d+", gsis):
            continue
        target = CACHE / f"{gsis}-{market}.json"
        if target.exists():
            continue
        cli(
            "eval",
            f"""document.querySelector('.pf-log-btn[data-pid="{gsis}"][data-prop="{market}"]').scrollIntoView({{block:"center",behavior:"instant"}})""",
        )
        cli("click", "@" + ref)
        cli("wait", "#pf-log-body tbody tr")
        state = cli("snapshot", "-i")
        close = re.search(r'button "Close" \[ref=(e\d+)\]', state)
        if not close or name not in json.loads(
            cli(
                "eval",
                'document.getElementById("pf-log-body").parentNode.innerText.slice(0,160)',
            )
        ):
            raise ValueError("Unexpected game log " + name)
        records = json.loads(
            cli(
                "eval",
                '[...document.querySelectorAll("#pf-log-body tbody tr")].map(t=>[0,1,3].map(i=>t.cells[i].innerText))',
            )
        )
        cli("click", "@" + close[1])
        if not records:
            raise ValueError("Empty log")
        target.with_suffix(".tmp").write_text(
            json.dumps(dict(gsis=gsis, market=market, lines=records))
        )
        target.with_suffix(".tmp").replace(target)
        print(page, gsis, market, len(records), flush=True)
        time.sleep(0.25)


if __name__ == "__main__":
    if not os.getenv("AGENT_BROWSER_SESSION"):
        raise ValueError("Select a dedicated browser session")
    CACHE.mkdir(exist_ok=True)
    for page in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
        collect(page)
