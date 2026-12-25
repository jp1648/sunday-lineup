"""Read-only weekly Sleeper projections for one NFL roster."""

import argparse
import json
import os
import random
import tomllib
from collections import defaultdict, deque
from itertools import groupby
from pathlib import Path
from statistics import fmean
from urllib.parse import quote
from urllib.request import urlopen

import duckdb

FIELDS = {
    "pass_yd": "passing_yards",
    "pass_td": "passing_tds",
    "pass_int": "passing_interceptions",
    "pass_2pt": "passing_2pt_conversions",
    "rush_yd": "rushing_yards",
    "rush_td": "rushing_tds",
    "rush_2pt": "rushing_2pt_conversions",
    "rec": "receptions",
    "rec_yd": "receiving_yards",
    "rec_td": "receiving_tds",
    "rec_2pt": "receiving_2pt_conversions",
    "fum_lost": "fumbles_lost_total",
    "pass_cmp": "completions",
    "rush_att": "carries",
    "pass_att": "attempts",
    "rec_fd": "receiving_first_downs",
    "rush_fd": "rushing_first_downs",
    "pass_fd": "passing_first_downs",
}
PPR = tomllib.loads(Path(__file__).with_name("config.toml").read_text())["ppr"]
if PPR.get("rec") != 1:
    raise ValueError("Expected full PPR")
POSITIONS = ("QB", "RB", "WR", "TE")


def get(path):
    with urlopen("https://api.sleeper.app/v1/" + path, timeout=40) as response:
        return json.load(response)


def roster(user, season):
    account = get("user/" + quote(user, safe=""))
    if not account:
        raise SystemExit("Unknown Sleeper account")
    uid = account["user_id"]
    leagues = get(f"user/{uid}/leagues/nfl/{season}")
    league_id = os.getenv("SLEEPER_LEAGUE_ID")
    matches = [x for x in leagues if not league_id or x["league_id"] == league_id]
    if len(matches) != 1:
        raise SystemExit("Set SLEEPER_LEAGUE_ID to one of your leagues for this season.")
    (league,) = matches
    teams = get("league/" + league["league_id"] + "/rosters")
    mine = [
        t for t in teams if t["owner_id"] == uid or uid in (t.get("co_owners") or [])
    ]
    if len(mine) != 1:
        raise SystemExit("Roster ownership unclear")
    return league, mine[0]


def games(path, season, week, scoring):
    expr = " + ".join(
        f"coalesce({field},0)*{float(scoring.get(key, 0))}"
        for key, field in FIELDS.items()
    )
    return (
        duckdb.connect()
        .execute(
            f"""
        select week, player_id, position, team, opponent_team, ({expr})::double
        from read_parquet(?) where season=? and season_type='REG' and week < ?
        and position in ('QB','RB','WR','TE') and player_id is not null
        order by week, player_id""",
            [path, season, week],
        )
        .fetchall()
    )


class Model:
    def __init__(self):
        self.history = defaultdict(lambda: deque(maxlen=8))
        self.allowed = defaultdict(list)
        self.typical = defaultdict(list)

    def adjustment(self, defense, pos):
        # Shrink opponent points allowed to the position toward the NFL mean.
        past = self.allowed[defense, pos]
        if not past or not sum(self.typical[pos]):
            return 1.0
        avg = fmean(self.typical[pos])
        return (sum(past) / avg + 10) / (len(past) + 10)

    def learn(self, rows):
        errors = []
        for week, batch in groupby(rows, key=lambda row: row[0]):
            totals = defaultdict(float)
            batch = list(batch)
            for _, pid, pos, team, defense, score in batch:
                for slot in POSITIONS:
                    totals[defense, slot] += 0.0
                totals[defense, pos] += score
                history = self.history[pid]
                if len(history) >= 4 and fmean(history) >= 8:
                    base = fmean(history)
                    adjusted = base * self.adjustment(defense, pos)
                    errors.append((abs(score - base), abs(score - adjusted)))
            # All predictions for a week precede every update from that week.
            for _, pid, pos, team, defense, score in batch:
                self.history[pid].append(score)
            for (defense, pos), total in totals.items():
                self.allowed[defense, pos].append(total)
                self.typical[pos].append(total)
        return errors

    def project(self, pid, defense, pos):
        past = self.history[pid]
        if len(past) < 4:
            return None
        mult = self.adjustment(defense, pos)
        draws = sorted(random.Random(pid).choices(list(past), k=10000))
        return (
            len(past),
            fmean(past),
            fmean(past) * mult,
            *(draws[i] for i in (1000, 5000, 9000)),
        )


def schedule(db, season, week):
    with duckdb.connect(db, read_only=True) as con:
        pairs = con.execute(
            "select away_team,home_team from games where season=? and week=? and game_type='REG'",
            [season, week],
        ).fetchall()
    if not pairs:
        raise SystemExit("No schedule available for this week")
    return dict(pairs + [(home, away) for away, home in pairs])


def points(stats, scoring):
    return sum(stats.get(k, 0) * weight for k, weight in scoring.items() if weight)


def sleeper_history(model, league, mine, week):
    """Use native IDs to avoid cross-provider name and ID collisions."""
    end = week - 1
    season = league["season"]
    for sid in mine["players"]:
        model.history[sid].clear()
    for w in range(1, week):
        data = get(f"stats/nfl/regular/{season}/{w}")
        if not data:
            raise SystemExit(f"Missing weekly stats for week {w}")
        for sid in mine["players"]:
            stats = data.get(sid, {})
            if stats.get("gp"):
                model.history[sid].append(points(stats, PPR))
        for team, stats in data.items():
            for pos in ("K", "DEF"):
                key = "fan_pts_allow_" + pos.lower()
                if key in stats and team.isalpha():
                    code = {"LAR": "LA", "WSH": "WAS"}.get(team, team)
                    model.allowed[code, pos].append(stats[key])
                    model.typical[pos].append(stats[key])
    if end:
        previous = get(f"league/{league['league_id']}/matchups/{end}")
        actual = next((r for r in previous if r["roster_id"] == mine["roster_id"]), {})
        scores = actual.get("players_points") or {}
        differences = {
            sid: round(points(data.get(sid, {}), league["scoring_settings"]) - v, 2)
            for sid, v in scores.items()
            if v is not None
        }
        print(
            f"Week {end} scoring audit over {len(differences)} players, differences",
            {k: v for k, v in differences.items() if v},
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats", default=os.getenv("NFL_STATS"))
    parser.add_argument("--db", default=os.getenv("NFL_DB"))
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--week", type=int, required=True)
    parser.add_argument("--backtest", action="store_true")
    args = parser.parse_args()
    if not args.stats:
        parser.error("Supply --stats or NFL_STATS")
    scoring = PPR
    if not args.backtest:
        if not args.db or not os.getenv("SLEEPER_USER"):
            parser.error("Set SLEEPER_USER and supply --db or NFL_DB")
        league, mine = roster(os.environ["SLEEPER_USER"], args.season)
        print(league["name"], "Starting slots", league["roster_positions"])
        print("Backtest covers offense only. Live history uses fixed full PPR.")
    rows = games(args.stats, args.season, args.week, scoring)
    if not rows:
        raise SystemExit("No prior games found")
    print("Last week in sample", rows[-1][0])
    if rows[-1][0] < args.week - 1:
        print("WARNING — stale data")
    model = Model()
    errors = model.learn(rows)
    if errors:
        baseline, adjusted = map(fmean, zip(*errors))
        print(
            f"Walk-forward MAE over {len(errors)} lines — recent mean {baseline:.3f}, opponent adjusted {adjusted:.3f}"
        )
    if args.backtest:
        return
    opponents = schedule(args.db, args.season, args.week)
    players = get("players/nfl")
    sleeper_history(model, league, mine, args.week)
    print(
        "Opponent mean is experimental. Percentiles use unadjusted history, conditional on playing."
    )
    print(
        "Slot  Player                 Pos Team Opp   N   Base   OppMean P10   P50   P90  Status"
    )
    for sid in mine["starters"] + [
        x for x in mine["players"] if x not in mine["starters"]
    ]:
        p = players.get(sid, {})
        pos = p.get("position") or "?"
        team = p.get("team") or "-"
        opp = opponents.get({"LAR": "LA", "WSH": "WAS"}.get(team, team))
        slot = next(
            (s for s in ("reserve", "taxi", "starters") if sid in (mine.get(s) or [])),
            "bench",
        )
        name = p.get("full_name") or sid
        prefix = f"{slot:6} {name:22} {pos:3} {team:4} {opp or '-':3}"
        result = (
            model.project(sid, opp, pos)
            if opp and pos in POSITIONS + ("K", "DEF")
            else None
        )
        line = (
            " ".join(f"{n:5.2f}" for n in result)
            if result
            else (
                "unsupported position"
                if pos not in POSITIONS + ("K", "DEF")
                else "bye or no game"
                if not opp
                else "missing ID or <4 games"
            )
        )
        print(prefix, line, p.get("injury_status") or "")


if __name__ == "__main__":
    main()
