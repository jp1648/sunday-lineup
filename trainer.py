"""Scheduled, isolated refit. No writes to Sleeper or to the forecast log."""
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import os
from zipfile import ZipFile

import duckdb
import pandas as pd
import requests
from data import C, D, read, save, ppr_rules, weekly
from feeds import get
from lineup import points
from tracker import games
from releases import BASE, END, YEAR, Bucket, package, install, key

UTC = timezone.utc
NFL = "https://github.com/nflverse/nflverse-data/releases/download/"


def check_time(previous, upcoming, now):
    if not previous or not all(g["final"] for g in previous.values()):
        raise ValueError("Previous week is not final")
    if not upcoming or any(not g["pre"] or datetime.fromisoformat(g["kick"]) <= now
                           for g in upcoming.values()):
        raise ValueError("No release after kickoff")


def download(pair):
    name, url = pair
    with requests.get(url, timeout=90, stream=True) as response:
        response.raise_for_status()
        with (D / name).open("wb") as dest:
            for block in response.iter_content(1024*1024):
                dest.write(block)


def nfl_data(w):
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(download, [
            ("current.parquet", NFL+f"stats_player/stats_player_week_{YEAR}.parquet"),
            (f"pbp-{YEAR}.parquet", NFL+f"pbp/play_by_play_{YEAR}.parquet"),
            ("lines.csv", "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"),
        ]))
    lines = pd.read_csv(D/"lines.csv", low_memory=False)
    lines = lines[(lines.season == YEAR) & (lines.game_type == "REG")]
    for week in (w-1, w):
        slate = lines[lines.week == week]
        if len(slate) != 16 or slate.gametime.isna().any():
            raise ValueError("Incomplete playoff schedule")
    expected = set(lines[lines.week == w-1].home_team) | set(lines[lines.week == w-1].away_team)
    with duckdb.connect() as db:
        for path, field in [("current.parquet", "team"), (f"pbp-{YEAR}.parquet", "posteam")]:
            teams = db.execute(f"""select distinct {field} from read_parquet(?)
                                where season=? and season_type='REG' and week=?""",
                               [str(D/path), YEAR, w-1]).fetchall()
            if not expected.issubset({t for t, in teams}):
                raise ValueError("Waiting for complete NFL data " + path)


def audit(rows, stats):
    if len(rows) != C["teams"]:
        raise ValueError("Missing team scores")
    for row in rows:
        score = sum(round(points(stats.get(i, {}), ppr_rules())*100) for i in row["starters"])
        if score != round(row["points"]*100):
            raise ValueError("PPR score mismatch")
    return len(rows)


def league_data(w):
    lid = os.environ["SLEEPER_LEAGUE_ID"]
    api = f"https://api.sleeper.app/v1/league/{lid}"
    league = get(api)
    if int(league["season"]) != YEAR or {k:v for k,v in league["scoring_settings"].items() if v} != {k:v for k,v in ppr_rules().items() if v}:
        raise ValueError("League season or scoring changed")
    meta = read(str(YEAR))[0]
    me = meta["mine"]
    match = next(g for g in get(api+"/winners_bracket")
                 if g["r"] == w-C["playoff_start"]+1 and me in (g["t1"],g["t2"]))
    sides = {match["t1"], match["t2"]}
    if None in sides or len(sides) != 2:
        raise ValueError("Bracket not settled")
    meta["winners_bracket"] = [{k:match[k] for k in ("r","t1","t2")}]
    rosters = get(api+"/rosters")
    if len(rosters) != C["teams"]:
        raise ValueError("Incomplete rosters")
    for r in rosters:
        team = meta["teams"][str(r["roster_id"])]
        for k in ("players","reserve","starters"):
            team[k] = (r.get(k) or []) if r["roster_id"] in sides else []
        if r["roster_id"] not in sides:
            team["players"] = sorted(set(r["players"] or []) & set(C["comparison"]["players"]))
    save(str(YEAR), [meta])
    players = get("https://api.sleeper.app/v1/players/nfl")
    if len(players)<1000:
        raise ValueError("Incomplete player directory")
    save("players", [{k:[p.get(f) for f in ("position","team","injury_status","full_name")]
                      for k,p in players.items()}])
    for week in range(BASE, w):
        weekly((YEAR,week,"stats",None))
        weekly((YEAR,week,"match",lid))
    if w>BASE:
        weekly((YEAR,w,"projections",None))
    rows = get(api+f"/matchups/{w-1}")
    return audit(rows, read(f"{YEAR}-{w-1}-stats")[0])


def train(seed, w):
    os.environ["CLOUD_TRAINING"] = "1"
    C["week"] = w
    with ZipFile(BytesIO(seed)) as z:
        (D/"player-games.parquet").write_bytes(z.read("player-games.parquet"))
        for name, ids in json.loads(z.read("matches.json")).items():
            if name not in {f"{y}-{i}-match" for y in (YEAR-1,YEAR) for i in range(1,18)}:
                raise ValueError("Unexpected seed entry")
            save(name, [{"players": ids}])
    nfl_data(w)
    count = league_data(w)
    print("Full PPR audit passed", count, "teams")
    from feeds import refresh
    if not refresh().get("injuries"):
        raise ValueError("Missing injury feed")
    from train_sunday import refresh_model
    refresh_model()
    import matchup_lab, enhanced
    for filename,url in [
        (f"injuries-{YEAR}.parquet", NFL+f"injuries/injuries_{YEAR}.parquet"),
        (f"snap_counts_{YEAR}.parquet", NFL+f"snap_counts/snap_counts_{YEAR}.parquet"),
        (f"advstats_week_def_{YEAR}.parquet", NFL+f"pfr_advstats/advstats_week_def_{YEAR}.parquet"),
    ]:
        temp=filename+".tmp"
        try:
            download((temp,url))
            with duckdb.connect() as db:
                count=db.execute("SELECT count(*) FROM read_parquet(?) WHERE season=?",[str(D/temp),YEAR]).fetchone()[0]
            if count:
                (D/temp).replace(D/filename)
        except (requests.RequestException,duckdb.Error):
            print("Retaining earlier context",filename)
    matchup_lab.build_year(YEAR)
    enhanced.build()
    from app import Lab, refresh_projections
    from pulse import latest_rosters
    if not refresh_projections():
        raise ValueError("Missing current projections")
    lab = Lab(rosters=latest_rosters())
    if lab.meta["rosterSource"] != "Sleeper roster" or lab.n != 100000:
        raise ValueError("Roster or simulation mismatch")
    if not any("v2Range" in row for row in lab.typical.values()):
        raise ValueError("Missing V2 projections")
    from model import P
    from v2_positions import STATS
    if {P[i][0] for i in lab.v2_positions} != set(STATS):
        raise ValueError("Incomplete QB, kicker or defense V2 forecasts")
    from v3 import artifact
    if set(artifact()) != set(C["shape"]) or not lab.v3:
        raise ValueError("Missing V3 forecasts")
    if not lab.v5:
        raise ValueError("Missing V5 forecasts")
    if not lab.v4_inputs:
        raise ValueError("Missing V4 decisions")
    for engine in ("benchmark", "independent", "events","enhanced"):
        result = lab.run({"engine":engine,"live":False})
        json.dumps(result, allow_nan=False)
        if set(result["forecasts"]) != set(lab.m.ids):
            raise ValueError("Incomplete simulation")
        del result
    metrics = lab.artifact["metrics"]["all"]
    if metrics["n"] < 3000 or not 0 < metrics["coverage"] < 1:
        raise ValueError("Incomplete replay")
    metadata = dict(year=YEAR, week=w, trained=datetime.now(UTC).isoformat(),
                    scores=count, simulations=lab.n, players=len(lab.m.ids), metrics=metrics)
    print("Validation passed", metadata)
    (D/"training.json").write_text(json.dumps(metadata, allow_nan=False))
    return package(w)


def main():
    store = Bucket()
    verify = os.getenv("VERIFY_ONLY") == "1"
    w = BASE if verify else BASE+1
    if not verify:
        while w <= END:
            prior = store.get(key(w), optional=True)
            if not prior:
                break
            install(prior,w,D)
            w += 1
        if w > END:
            print("Championship release already complete")
            return
        previous = games(YEAR,w-1)
        now = datetime.now(UTC)
        if now > max(datetime.fromisoformat(g["kick"]) for g in previous.values()) + timedelta(days=7):
            print("Outside the playoff release window")
            return
        check_time(previous,games(YEAR,w),now)
    payload = train(store.get(f"seed/{YEAR}-{BASE}.zip"), w)
    if verify:
        name = "checks/" + datetime.now(UTC).isoformat() + ".zip"
    else:
        check_time(games(YEAR,w-1), games(YEAR,w), datetime.now(UTC))
        name = key(w)
    store.publish(name,payload)
    if store.get(name) != payload:
        raise ValueError("Storage verification failed")
    print("Verified private upload",name)


if __name__ == "__main__":
    main()
