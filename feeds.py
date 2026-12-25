"""Refresh public status and outdoor forecasts, retaining the last good snapshot."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
import json
import re
import requests
from data import C, D

# Week 16 outdoor home venues. Unknown roofs are neutral.
VENUES = dict(
    PHI=(39.9008, -75.1675),
    CHI=(41.8623, -87.6167),
    DEN=(39.7439, -105.0201),
    SEA=(47.5952, -122.3316),
    BAL=(39.278, -76.623),
    MIA=(25.958, -80.239),
    NYJ=(40.8135, -74.0745),
    PIT=(40.447, -80.016),
    KC=(39.049, -94.484),
)


def get(url):
    r = requests.get(
        url,
        headers={"User-Agent": "SundayLineup/1.0 (fantasy sports weather)"},
        timeout=6,
    )
    r.raise_for_status()
    return r.json()


def forecast(g):
    lat, lon = VENUES[g.home_team]
    kick = datetime.fromisoformat(g.gameday + "T" + g.gametime).replace(
        tzinfo=ZoneInfo("America/New_York")
    )
    pt = get(f"https://api.weather.gov/points/{lat},{lon}")["properties"]
    hourly = get(pt["forecastHourly"])["properties"]
    h = next(
        h
        for h in hourly["periods"]
        if datetime.fromisoformat(h["startTime"])
        <= kick
        < datetime.fromisoformat(h["endTime"])
    )
    gust = None
    try:
        grid = get(pt["forecastGridData"])["properties"]["windGust"]
        for v in grid["values"]:
            start, duration = v["validTime"].split("/")
            start = datetime.fromisoformat(start)
            if (
                start <= kick < start + timedelta(hours=int(duration[2:-1]))
                and v["value"] is not None
            ):
                gust = round(
                    v["value"] * (0.621371 if "km_h" in grid["uom"] else 2.237)
                )
                break
    except (requests.RequestException, KeyError, ValueError, TypeError):
        pass
    return dict(
        temp=h["temperature"],
        rain=h["probabilityOfPrecipitation"]["value"],
        wind=max(map(int, re.findall(r"\d+", h["windSpeed"]))),
        gust=gust,
        issued=hourly["updateTime"],
        summary=h["shortForecast"],
    )


def snapshot():
    path = D / f"context-{C['season']}-{C['week']}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def refresh():
    from model import G

    now = datetime.now(timezone.utc)
    state = snapshot()
    games = G[(G.season == C["season"]) & (G.week == C["week"])]

    def job(g):
        try:
            if g is None:
                p = get("https://api.sleeper.app/v1/players/nfl")
                if len(p) < 1000:
                    return
                state["injuries"] = {
                    i: [
                        x.get("injury_status"),
                        x.get("injury_body_part"),
                        x.get("depth_chart_order"),
                        x.get("practice_participation"),
                    ]
                    for i, x in p.items()
                    if x.get("team")
                    and x.get("position")
                    in ["QB", "RB", "WR", "TE", "K", "OL", "OT", "G", "C", "OG", "T"]
                }
                state["updated"] = now.isoformat()
            elif g.roof == "outdoors" and g.home_team in VENUES:
                state[g.home_team] = state[g.away_team] = forecast(g)
        except (
            requests.RequestException,
            ValueError,
            StopIteration,
            KeyError,
            TypeError,
        ) as e:
            print(getattr(g, "home_team", "Sleeper"), type(e).__name__, flush=True)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(job, [None, *games.itertuples()]))
    path = D / f"context-{C['season']}-{C['week']}.json"
    path.with_suffix(".tmp").write_text(json.dumps(state))
    path.with_suffix(".tmp").replace(path)
    return state


def penalty(wx):
    wind = wx.get("wind", 0)
    wind += 0.3 * max(0, (wx.get("gust") or 0) - wind)
    temp = wx.get("temp", 65)
    return min(
        0.23,
        max(0, wind - 12) * 0.007
        + (wx.get("rain") or 0) * 0.00025
        + max(0, 32 - temp, temp - 90) * 0.001,
    )


if __name__ == "__main__":
    print({k: v for k, v in refresh().items() if k != "injuries"})
