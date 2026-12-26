"""Read-only Sleeper waiver comparisons with private, versioned weekly SQLite history."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from urllib.parse import quote
from uuid import uuid4

from data import C, ppr_rules, read
from model import P, projection
from pulse import latest_rosters
from tracker import Archive, games

UTC = timezone.utc
ENGINES = ("benchmark", "independent", "events", "enhanced")


def fits(pos, slot):
    return pos == slot or (slot == "FLEX" and pos in ("RB", "WR", "TE"))


def catalog(lab, rosters, board, lines, now):
    if (
        not rosters
        or len(rosters) != C["teams"]
        or any(not t.get("players") for t in rosters.values())
    ):
        raise ValueError("Cannot verify all league rosters. Refresh and retry.")
    owned = {
        i
        for t in rosters.values()
        for key in ("players", "reserve", "taxi")
        for i in t.get(key, [])
    }
    me = read(str(C["season"]))[0]["mine"]
    if me not in rosters or len(rosters[me]["starters"]) != len(C["slots"]):
        raise ValueError("Check your Sleeper lineup and refresh.")
    base = read(f"{C['season']}-{C['week']}-projections")[0]

    def entry(i):
        pos, team, tag, name = P.get(i, (None,) * 4)
        team = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX"}.get(team, team)
        game = board.get(team)
        if not game or not game["pre"] or datetime.fromisoformat(game["kick"]) <= now:
            return None
        if pos not in C["shape"] or i not in lab.artifact["players"] or (i not in base and not (pos == "RB" and i in lines)):
            return None
        opponent = next(
            (
                t
                for t, g in board.items()
                if t != team and g.get("game") == game.get("game") and g.get("game")
            ),
            None,
        )
        status = lab.m.report.get(i, [tag])[0]
        return dict(
            id=i,
            name=name or f"{team} DST",
            team=team,
            pos=pos,
            tag=status,
            kick=game["kick"],
            opponent=opponent,
            sleeper=round(projection(i, lines[i], ppr_rules()), 2)
            if i in lines
            else None,
            enhanced=i in lab.enhanced.get("players", {}),
        )

    slots = []
    for j, i in enumerate(rosters[me]["starters"]):
        item = entry(i)
        if item:
            slots.append(dict(**item, slot=j, role=C["slots"][j]))
    players = []
    for i in lines.keys() - owned:
        item = entry(i)
        if item and any(fits(item["pos"], s["role"]) for s in slots):
            players.append(item)
    return dict(
        slots=slots,
        players=sorted(players, key=lambda x: (-x["sleeper"], x["name"], x["id"])),
        season=C["season"],
        week=C["week"],
        checked=now.isoformat(),
    )


def choose(pool, params):
    if (
        params.get("season", pool["season"]) != pool["season"]
        or type(params.get("slot")) is not int
    ):
        raise ValueError("Refresh the waiver list and select a slot.")
    player = next((i for i in pool["players"] if i["id"] == params.get("player")), None)
    starter = next(
        (
            i
            for i in pool["slots"]
            if i["slot"] == params.get("slot") and i["id"] == params.get("starter")
        ),
        None,
    )
    engine = params.get("engine", "benchmark")
    if not player or not starter or not fits(player["pos"], starter["role"]):
        raise ValueError("Player or slot unavailable. Refresh the waiver list.")
    if engine not in ENGINES or (
        engine == "enhanced" and not (starter["enhanced"] and player["enhanced"])
    ):
        raise ValueError("Model unavailable for this pair. Try Current.")
    return player, starter, engine


def compare(pool, params, rosters, n=None, online=True):
    from app import Lab

    player, starter, engine = choose(pool, params)
    pid, sid = player["id"], starter["id"]
    lab = Lab(n=n or C["simulations"], rosters=rosters, comparison=pid)
    if lab.meta["rosterSource"] != "Sleeper roster" or lab.star[starter["slot"]] != sid:
        raise ValueError("Sleeper lineup has changed. Refresh and retry.")
    result = lab.run(
        dict(slot=starter["slot"], engine=engine, live=True), online=online
    )
    if not {pid, sid}.issubset(result["options"]):
        raise ValueError("Player is no longer eligible for this slot.")
    now = datetime.now(UTC)
    if any(datetime.fromisoformat(x["kick"]) <= now for x in (player, starter)):
        raise ValueError("Kickoff passed during simulation. Refresh the list.")

    def summary(item):
        i = item["id"]
        score = result["forecasts"][i]
        return dict(
            **item,
            **result["options"][i],
            v5=score.get("v5"), v5Range=score.get("v5Range"),
            ten=score["ten"],
            bust=score["bust"],
            optimized=score["optimized"],
            current=score["benchmark"],
            independent=score["independent"]["ppr"],
        )

    return dict(
        run=uuid4().hex,
        season=pool["season"],
        week=pool["week"],
        saved=now.isoformat(),
        checked=pool["checked"],
        engine=engine,
        n=result["n"],
        seed=C["seed"],
        player=summary(player),
        starter=summary(starter),
        duel=result["duels"][pid][sid],
        stale=result["pulse"]["stale"],
    )


def database(payload=None, result=None):
    """A database version is immutable. Concurrent writers retry on generation conflict."""
    with closing(sqlite3.connect(":memory:")) as db:
        if payload:
            db.deserialize(payload)
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute(
            "CREATE TABLE IF NOT EXISTS simulations (run TEXT PRIMARY KEY, saved TEXT, player TEXT, starter TEXT, engine TEXT, result TEXT)"
        )
        if result:
            db.execute(
                "INSERT OR IGNORE INTO simulations VALUES (?,?,?,?,?,?)",
                (
                    result["run"],
                    result["saved"],
                    result["player"]["id"],
                    result["starter"]["id"],
                    result["engine"],
                    json.dumps(result, allow_nan=False),
                ),
            )
            db.commit()
        rows = db.execute(
            "SELECT result FROM simulations ORDER BY saved DESC LIMIT 30"
        ).fetchall()
        return db.serialize(), [json.loads(x[0]) for x in rows]


def history(result=None):
    store = Archive()
    prefix = f"waivers/{C['season']}-{C['week']:02d}/"
    for _ in range(3):
        # Descending sequence numbers put the most recent snapshot first in GCS.
        listing = store.http.get(
            store.url,
            params={"prefix": prefix, "maxResults": 1, "fields": "items(name)"},
            timeout=12,
        )
        listing.raise_for_status()
        items = listing.json().get("items", [])
        serial = 1000000000
        data = None
        if items:
            name = items[0]["name"]
            serial = int(name.split("/")[-1].split(".")[0])
            obj = store.http.get(
                store.url + "/" + quote(name, safe=""),
                params={"alt": "media"},
                timeout=12,
            )
            obj.raise_for_status()
            data = obj.content
        body, rows = database(data, result)
        if result is None:
            return rows
        key = prefix + f"{serial - 1:09d}.sqlite"
        resp = store.http.post(
            "https://storage.googleapis.com/upload" + store.path,
            params={"uploadType": "media", "name": key, "ifGenerationMatch": 0},
            headers={"Content-Type": "application/vnd.sqlite3"},
            data=body,
            timeout=20,
        )
        if resp.status_code == 412:
            continue
        resp.raise_for_status()
        return rows
    raise ValueError("Save conflict. Retry your comparison.")


def handle(lab, params=None):
    import app

    with ThreadPoolExecutor(3) as executor:
        teams = executor.submit(latest_rosters)
        slate = executor.submit(games, C["season"], C["week"])
        if not app.refresh_projections():
            raise ValueError("Sleeper projections unavailable. Retry shortly.")
    pool = catalog(
        lab, teams.result(), slate.result(), app.latest_lines, datetime.now(UTC)
    )
    if params is None:
        return dict(**pool, history=history())
    result = compare(pool, params, teams.result())
    return dict(result=result, history=history(result))
