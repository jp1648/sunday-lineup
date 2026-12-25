"""Produce a minimal private Cloud Run source directory outside the checkout."""

import json
import shutil
import tempfile
from pathlib import Path
import pandas as pd
from data import C, D, read


def stage():
    src = Path(__file__).resolve().parent
    out = Path(tempfile.mkdtemp(prefix="cloud-", dir=D))
    target = out / "snapshot"
    target.mkdir()
    for name in "Dockerfile config.toml index.html independent.py pulse.py tracker.py trainer.py train_sunday.py releases.py serve.py app.py model.py feeds.py usage.py lineup.py data.py events.py sim.py validation.py reliability.py opportunities.py".split():
        shutil.copyfile(src / name, out / name)
    packages = ("numpy", "scipy", "requests", "duckdb", "pandas", "tzdata")
    (out / "requirements.txt").write_text(
        "".join(
            line
            for line in (src / "requirements.txt").read_text().splitlines(True)
            if line.split("==")[0] in packages
        )
    )
    (out / ".gcloudignore").write_text(".gcloudignore\n__pycache__/\n*.pyc\n")
    y, w = C["season"], C["week"]
    for name in [
        "players.csv",
        "independent.json",
        "current.parquet",
        "lines.csv",
        "player_replay.csv",
        "start_sit.csv",
        "thresholds.csv",
        "player_reliability.csv",
        f"context-{y}-{w}.json",
        f"pbp-{y}.parquet",
    ]:
        shutil.copyfile(D / name, target / name)
    for name, cols in [
        ("teams", ["roster", "efficiency"]),
        ("ids", ["gsis_id", "sleeper_id"]),
    ]:
        pd.read_csv(D / (name + ".csv"), dtype=str, usecols=cols).to_csv(
            target / (name + ".csv"), index=False
        )
    history = pd.read_csv(D / "history.csv", dtype=str)
    history[history.season.astype(int) >= 2023].to_csv(
        target / "history.csv", index=False
    )
    for year in range(2023, y + 1):
        for week in range(1, w + 1 if year == y else 18):
            for kind in ("stats", "projections"):
                if kind == "projections" and year < y - 1:
                    continue
                if kind == "stats" and year == y and week == w:
                    continue
                name = f"{year}-{week}-{kind}.csv"
                shutil.copyfile(D / name, target / name)
    meta = read(str(y))[0]
    keys = ["mine", "winners_bracket", "teams"]
    meta = {k: meta[k] for k in keys}
    me = meta["mine"]
    game = next(
        g for g in meta["winners_bracket"] if g["r"] == C["week"] - C["playoff_start"] + 1 and me in [g["t1"], g["t2"]]
    )
    meta["winners_bracket"] = [{k: game[k] for k in ("r", "t1", "t2")}]
    for k, t in meta["teams"].items():
        t["settings"] = {
            key: t["settings"][key]
            for key in (
                "wins",
                "ties",
                "fpts",
                "fpts_decimal",
                "fpts_against",
                "fpts_against_decimal",
            )
        }
        if int(k) not in (game["t1"], game["t2"]):
            t.update(
                players=list(
                    set(t["players"]).intersection(C["comparison"]["players"])
                ),
                starters=[],
                reserve=[],
            )
    pd.DataFrame({"payload": [json.dumps(meta)]}).to_csv(
        target / f"{y}.csv", index=False
    )
    print(out)


if __name__ == "__main__":
    stage()
