"""Download once, retain only pseudonymous league rows and public player data."""

import json
import os
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pandas as pd

from lineup import get, roster

C = tomllib.loads(Path(__file__).with_name("config.toml").read_text())
D = Path(os.environ["SIM_DATA"])
D.mkdir(exist_ok=True, parents=True)


def ppr_rules():
    rules = C["ppr"]
    if rules.get("rec") != 1 or any(
        v
        for k, v in rules.items()
        if k.startswith(
            (
                "bonus_rec_",
                "rec_0_",
                "rec_5_",
                "rec_10_",
                "rec_20_",
                "rec_30_",
                "rec_40",
            )
        )
    ):
        raise ValueError("Expected one point per catch without reception bonuses")
    return rules.copy()


def fetch(path):
    for i in range(4):
        try:
            return get(path)
        except Exception:
            if i == 3:
                raise
            time.sleep(2**i)


def save(key, value):
    path = D / (key + ".csv")
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(
        {"payload": [json.dumps(x, separators=(",", ":")) for x in value]}
    ).to_csv(tmp, index=False)
    tmp.replace(path)


def read(key):
    return list(map(json.loads, pd.read_csv(D / (key + ".csv")).payload))


def weekly(job):
    y, w, kind, lid = job
    key = f"{y}-{w}-{kind}"
    if (D / (key + ".csv")).exists() and (y, w) < (C["season"], C["week"]):
        return
    if kind == "match":
        rows = fetch(f"league/{lid}/matchups/{w}")
        save(
            key,
            [
                {
                    k: r.get(k)
                    for k in (
                        "roster_id",
                        "matchup_id",
                        "points",
                        "custom_points",
                        "starters",
                        "players",
                        "players_points",
                        "starters_points",
                    )
                }
                for r in rows
            ],
        )
    else:
        stats = fetch(f"{kind}/nfl/regular/{y}/{w}")
        if not stats:
            raise ValueError(key)
        save(
            key,
            [
                {
                    k: v
                    for k, v in stats.items()
                    if v.get("gp") or v.get("pts_ppr") or v.get("pts_std")
                }
            ],
        )
    print(key, flush=True)


def sync():
    y = C["season"]
    league, mine = roster(os.environ["SLEEPER_USER"], y)
    players = fetch("players/nfl")
    save(
        "players",
        [
            {
                k: [
                    p.get("position"),
                    p.get("team"),
                    p.get("injury_status"),
                    p.get("full_name"),
                ]
                for k, p in players.items()
            }
        ],
    )
    jobs = []
    for year in (y, y - 1, y - 2):
        if year != y:
            lid = league.get("previous_league_id") or os.getenv("PRIOR_LEAGUE_ID")
            league = fetch("league/" + lid) if lid else {}
        lid = league.get("league_id")
        if lid:
            assert int(league["season"]) == year
            teams = fetch(f"league/{lid}/rosters")
            meta = {
                k: league[k]
                for k in (
                    "settings",
                    "roster_positions",
                    "scoring_settings",
                    "total_rosters",
                )
            }
            meta["teams"] = {
                str(r["roster_id"]): {
                    k: r.get(k) for k in ("settings", "reserve", "players", "starters")
                }
                for r in teams
            }
            if year == y:
                meta["mine"] = mine["roster_id"]
                for name in ("winners_bracket", "losers_bracket"):
                    meta[name] = fetch(f"league/{lid}/{name}")
            save(str(year), [meta])
        for w in range(1, 18):
            kinds = ["projections"]
            if year < y or w < C["week"]:
                kinds.append("stats")
            if lid and (year < y or w <= C["week"]):
                kinds.append("match")
            jobs.extend((year, w, k, lid) for k in kinds)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(weekly, jobs))


def schedule():
    with duckdb.connect(os.environ["NFL_DB"], read_only=True) as db:
        games = db.execute(
            "select season,week,home_team,away_team,total_line,spread_line from games where season between ? and ? and game_type='REG'",
            [C["season"] - 2, C["season"]],
        ).df()
    games.to_csv(D / "games.csv", index=False)


if __name__ == "__main__":
    schedule()
    sync()

    from urllib.request import urlopen

    with urlopen(
        "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv",
        timeout=90,
    ) as f:
        pd.read_csv(f, low_memory=False).to_csv(D / "lines.csv", index=False)
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                weekly,
                [
                    (2023, w, k, None)
                    for w in range(1, 18)
                    for k in ["projections", "stats"]
                ],
            )
        )
    from performance import build

    build()

    from train_sunday import refresh_model

    refresh_model()
