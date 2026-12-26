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
    for name in "Dockerfile config.toml index.html independent.py interval_lab.py enhanced.py unit_lab.py matchup_lab.py market_lab.py script_lab.py stat_props.py sleeper_median.py components.py v2_runtime.py v2_positions.py v5.py free_props.py v4.py v3.py v3_frame.py v3_usage.py v3_situations.py target_component.py td_component.py waivers.py pulse.py tracker.py trainer.py train_sunday.py releases.py serve.py app.py model.py feeds.py usage.py lineup.py data.py events.py sim.py validation.py reliability.py opportunities.py".split():
        shutil.copyfile(src / name, out / name)
    if (D / "precision.json").exists():
        shutil.copyfile(D / "precision.json", target / "precision.json")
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
    for optional in ("market-props.csv","market-props-expanded.csv","prop-audit.json","route_observations.csv"):
        if (D/optional).exists():
            shutil.copyfile(D/optional,target/optional)
    for name in [
        "sleeper-median.json", "component-fit.json", "v2-fit.json", "v2-history.csv", "v2-positions.json", "v5-fit.json", "v4-fit.json", "v3-fit.json", "player-games.parquet",
        "enhanced.json", "enhanced-fit.json", f"injuries-{y}.parquet",
        f"advstats_week_def_{y}.parquet", f"snap_counts_{y}.parquet",
        f"matchup-participation-{y-1}.csv",
        "players.csv",
        "independent.json",
        "current.parquet",
        "lines.csv",
        "player_replay.csv",
        "start_sit.csv",
        "thresholds.csv",
        "player_reliability.csv",
        f"context-{y}-{w}.json",
        f"pbp-{y}.parquet", f"pbp-{y-1}.parquet", f"pbp-{y-2}.parquet",
    ]:
        shutil.copyfile(D / name, target / name)
    for name, cols in [
        ("teams", ["roster", "efficiency"]),
        ("ids", ["gsis_id", "sleeper_id","pfr_id"]),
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
