"""Live scoring and player markets. No fantasy projections are read here."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from time import monotonic
import math
import requests
from feeds import get
from data import C, ppr_rules
from lineup import points

MARKETS = {
    "rushing_yards",
    "receiving_yards",
    "passing_yards",
    "rushing_attempts",
    "receptions",
    "anytime_touchdowns",
}


def markets(rows, players):
    result = {}
    for row in rows:
        if row.get("sport") != "nfl" or row.get("wager_type") not in MARKETS:
            continue
        k = row["wager_type"]
        i = str(row.get("subject_id"))
        if (
            i not in players
            or row.get("game_status") != "pre_game"
            or row.get("status") != "active"
        ):
            continue
        if not str(row.get("game_id")).startswith(f"{C['season']}1{C['week']:02d}"):
            continue
        opts = {
            v["outcome"]: v
            for v in row["options"]
            if v.get("line_type") == "normal" and v.get("status") == "active"
        }
        if "over" not in opts or "under" not in opts:
            continue
        a, b = opts["over"], opts["under"]
        if a.get("subject_team") != players[i]["team"]:
            continue
        n = float(a["outcome_value"])
        if not math.isfinite(n) or n < 0 or n > 600:
            continue
        if k == "anytime_touchdowns":
            if n != 0.5:
                continue
            x, z = float(a["payout_multiplier"]), float(b["payout_multiplier"])
            if not (0 < x < 100 and 0 < z < 100):
                continue
            n = z / (x + z)
        result.setdefault(i, {})[k] = n
    return result


def progress(g):
    s = g["status"]
    state = s["type"]["state"]
    q = s["period"]
    if state not in ("in", "post"):
        return None
    c = g["competitions"][0]
    left = (
        0
        if state == "post"
        else max(0.01, min(1, ((4 - q) * 900 + s["clock"]) / 3600))
        if q <= 4
        else min(1, s["clock"] / 3600)
    )
    teams = {v["team"]["abbreviation"]: v["score"] for v in c["competitors"]}
    return dict(
        final=bool(s["type"].get("completed", state == "post")),
        remaining=left,
        clock=s["type"]["shortDetail"],
        score=" · ".join(f"{k} {v}" for k, v in teams.items()),
        play=(c.get("situation") or {}).get("lastPlay", {}).get("text", "")[:180],
        teams=list(teams),
    )


def live_score(stat, game):
    score = points(stat, ppr_rules())
    return {
        **game,
        "played": bool(stat.get("gp")),
        "points": round(score, 2),
        "carries": stat.get("rush_att", 0),
        "yards": stat.get("rush_yd", 0),
        "catches": stat.get("rec", 0),
        "td": stat.get("rush_td", 0) + stat.get("rec_td", 0),
    }


def current(players, schedule):
    now = datetime.now(timezone.utc)
    days = {
        g.gameday.replace("-", "")
        for g in schedule
        if datetime.fromisoformat(g.gameday + "T" + g.gametime).replace(
            tzinfo=ZoneInfo("America/New_York")
        )
        <= now
    }
    if not days:
        return {}
    with ThreadPoolExecutor(6) as pool:
        stats = pool.submit(
            get,
            f"https://api.sleeper.app/v1/stats/nfl/regular/{C['season']}/{C['week']}",
        )
        boards = list(
            pool.map(
                lambda d: get(
                    "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?dates="
                    + d
                ),
                sorted(days),
            )
        )
    lines = stats.result()
    if not lines:
        raise ValueError("No current stats")
    out = {}
    for board in boards:
        for event in board["events"]:
            game = progress(event)
            if not game:
                continue
            for i, d in players.items():
                if d.get("teamCode") and d["teamCode"] in [
                    {"LAR": "LA", "WSH": "WAS", "JAC": "JAX"}.get(k, k)
                    for k in game["teams"]
                ]:
                    if not any(
                        players[k]["teamCode"] == d["teamCode"]
                        and lines.get(k, {}).get("gp")
                        for k in players
                        if players[k].get("teamCode")
                    ) and not lines.get(d["team"], {}).get("gp"):
                        continue
                    out[i] = live_score(lines.get(i, {}), game)
    return out


class Pulse:
    def __init__(self):
        self.due = {}
        self.state = {"live": {}, "props": {}, "stale": []}

    def poll(self, players, schedule):
        now = monotonic()
        jobs = {
            "live": lambda: current(players, schedule),
            "props": lambda: markets(
                get(
                    "https://api.sleeper.com/lines/available?category=player&sport=nfl"
                ),
                players,
            ),
        }
        with ThreadPoolExecutor(2) as pool:
            pending = {
                k: pool.submit(fn)
                for k, fn in jobs.items()
                if now >= self.due.get(k, 0)
            }
            for k, f in pending.items():
                try:
                    v = f.result()
                    if k == "live" and self.state[k] and not v:
                        raise ValueError("Empty scoreboard")
                    self.state[k] = v
                    self.state[k + "At"] = datetime.now(timezone.utc).isoformat()
                    self.due[k] = now + (55 if k == "live" else 600)
                    if k in self.state["stale"]:
                        self.state["stale"].remove(k)
                except (
                    ValueError,
                    TypeError,
                    KeyError,
                    AttributeError,
                    requests.RequestException,
                ):
                    self.due[k] = now + 55
                    if k not in self.state["stale"]:
                        self.state["stale"].append(k)
        return self.state


def latest_rosters():
    import os

    league = os.getenv("SLEEPER_LEAGUE_ID", "")
    if not league.isdecimal():
        return None
    try:
        data = get(f"https://api.sleeper.app/v1/league/{league}/rosters")
        return {
            r["roster_id"]: {
                k: r.get(k) or [] for k in ("players", "starters", "reserve", "taxi")
            }
            for r in data
        }
    except (KeyError, TypeError, ValueError, requests.RequestException):
        return None
