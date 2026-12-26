"""Append-only weekly scorecards. Only the scheduled job writes to the archive."""
from datetime import datetime, timezone, timedelta
import json
import os
from urllib.parse import quote
import requests

from data import C, ppr_rules
from feeds import get
from lineup import points

UTC = timezone.utc
EXPERIMENT_FIELDS = ("v5", "v5Range", "v5Parts", "v4", "v3", "v3Range", "v3Role", "v3Alert")
MODELS = ("sleeper", "current", "independent")


class Archive:
    def __init__(self):
        bucket = os.environ["TRACKER_BUCKET"]
        token = requests.get(
            "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
            headers={"Metadata-Flavor": "Google"}, timeout=5,
        )
        token.raise_for_status()
        self.http = requests.Session()
        self.http.headers["Authorization"] = "Bearer " + token.json()["access_token"]
        self.path = "/storage/v1/b/" + bucket + "/o"
        self.url = "https://storage.googleapis.com" + self.path

    def cards(self):
        latest = {}
        params = {"prefix": "weeks/", "fields": "nextPageToken,items(name)"}
        while True:
            r = self.http.get(self.url, params=params, timeout=12)
            r.raise_for_status()
            page = r.json()
            for item in page.get("items", []):
                name = item["name"]
                week = name.split("/")[1]
                latest[week] = max(latest.get(week, ""), name)
            if not page.get("nextPageToken"):
                break
            params["pageToken"] = page["nextPageToken"]
        for week in sorted(latest, reverse=True):
            r = self.http.get(self.url + "/" + quote(latest[week], safe=""),
                              params={"alt": "media"}, timeout=12)
            r.raise_for_status()
            yield r.json()

    def append(self, card):
        key = f"weeks/{card['year']}-{card['week']:02d}/{card['checked']}.json"
        r = self.http.post("https://storage.googleapis.com/upload" + self.path,
                           params={"uploadType": "media", "name": key, "ifGenerationMatch": 0},
                           json=card, timeout=15)
        r.raise_for_status()


def games(y, w):
    board = get("https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
                f"?dates={y}&seasontype=2&week={w}&limit=100")
    result = {}
    for e in board["events"]:
        if e["season"]["year"] != y or e["week"]["number"] != w:
            continue
        status = e["status"]["type"]
        for t in e["competitions"][0]["competitors"]:
            abbr = t["team"]["abbreviation"]
            team = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS"}.get(abbr, abbr)
            result[team] = dict(game=e.get("id"), kick=datetime.fromisoformat(e["date"]).isoformat(),
                                pre=status["name"] == "STATUS_SCHEDULED",
                                final=status["completed"])
    if not result:
        raise ValueError("No verified NFL schedule")
    return result


def freeze(card, schedule, roster, forecasts, now):
    """Never insert a post-kickoff estimate, even if computation ran long."""
    rows = card["rows"]
    for i, row in list(rows.items()):
        g = schedule.get(row["team"])
        if g and g["pre"] and now < datetime.fromisoformat(g["kick"]) and i not in roster and not row.get("locked"):
            del rows[i]
    for i, d in roster.items():
        g = schedule.get(d["teamCode"])
        if not g:
            continue
        old = rows.get(i, {})
        if old.get("locked"):
            continue
        row = dict(name=d["name"], team=d["teamCode"], pos=d["pos"], side=d["side"],
                   starter=d["starter"], kick=g["kick"])
        if g["pre"] and now < datetime.fromisoformat(g["kick"]):
            f = forecasts[i]
            row.update(saved=now.isoformat(), sleeper=d["sleeper"],
                       current=f["benchmark"], independent=f["independent"]["ppr"])
            for key in ("enhanced","optimized","events","sleeperMedian","typical","v2","v2Range",*EXPERIMENT_FIELDS,"components","targetRange","marketLines","practice","status"):
                if f.get(key) is not None:
                    row[key]=f[key]
            rows[i] = row
        elif not old:
            rows[i] = row


    from v4 import chance
    pairs = [p for p in card.get("v4Pairs", []) if now >= datetime.fromisoformat(p["kick"])]
    fresh = {i:r for i,r in rows.items() if r.get("saved")==now.isoformat() and r.get("v4")}
    for i, a in fresh.items():
        if not a["starter"]:
            continue
        slot = roster[i].get("slot",a["pos"])
        for j,b in fresh.items():
            if b["starter"] or a["side"] != b["side"] or slot not in ("FLEX", b["pos"]):
                continue
            if any({i,j}=={p["a"],p["b"]} for p in pairs):
                continue
            kick=min(map(datetime.fromisoformat,[a["kick"],b["kick"]]))
            pairs.append(dict(a=i,b=j,side=a["side"],saved=now.isoformat(),kick=kick.isoformat(),
                              p=chance(a["v4"],b["v4"]),base=a["v2"]>=b["v2"]))
    card["v4Pairs"]=pairs


def settle(card, schedule, stats, now):
    for i, row in card["rows"].items():
        g = schedule.get(row["team"])
        if not g:
            continue
        kick = datetime.fromisoformat(g["kick"])
        if not g["pre"] or now >= kick:
            row["locked"] = True
            row["kick"] = g["kick"]
            if row.get("saved") and datetime.fromisoformat(row["saved"]) >= kick:
                for key in (*MODELS, "saved","enhanced","optimized","events","sleeperMedian","typical","v2","v2Range",*EXPERIMENT_FIELDS,"components","targetRange","marketLines","practice","status"):
                    row.pop(key, None)
        if not g["final"]:
            continue
        row["final"] = True
        line = stats.get(i, {})
        if line.get("gp"):
            row["actual"] = round(points(line, card["rules"]), 2)
            if row.get("v3Role"):
                actual_role = {"carries":line.get("rush_att",0), "targets":line.get("rec_tgt",0),
                    "td":int(line.get("rush_td",0)+line.get("rec_td",0)>0)}
                if line.get("tm_off_snp"):
                    actual_role["snaps"] = line.get("off_snp",0)
                row["v3ActualRole"] = actual_role
            if row.get("components"):
                row["actualComponents"] = {k:line.get(k, 0) for k in row["components"]}


def report(card, now):
    rows = []
    for player_id, row in card["rows"].items():
        v = dict(row, playerId=player_id)
        kick = datetime.fromisoformat(v["kick"])
        if not v.get("saved") or datetime.fromisoformat(v["saved"]) >= kick:
            for field in (*MODELS, "enhanced", "optimized", "events", "sleeperMedian", "typical", "v2", "v2Range", *EXPERIMENT_FIELDS, "v3ActualRole", "components", "targetRange", "actualComponents", "saved"):
                v.pop(field, None)
        if not v.get("final"):
            v.pop("actual", None)
            v.pop("actualComponents", None)
            v.pop("v3ActualRole",None)
        if v.get("actualComponents") and v.get("components"):
            v["componentErrors"] = {k:round(value - v["actualComponents"][k], 5)
                                    for k,value in v["components"].items()}
        if v.get("sleeperMedian") is not None and v.get("actual") is not None:
            v["sleeperMedianError"] = round(abs(v["sleeperMedian"] - v["actual"]), 6)
        if v.get("v5") is not None and v.get("actual") is not None:
            v["v5Error"] = round(abs(v["v5"] - v["actual"]), 6)
            if v.get("v5Range"):
                low, _, high = v["v5Range"]
                v["v5Covered"] = low <= v["actual"] <= high
        if v.get("v3") is not None and v.get("actual") is not None:
            v["v3Error"] = round(abs(v["v3"] - v["actual"]), 6)
            if v.get("v3Range"):
                low, _, high = v["v3Range"]
                v["v3Covered"] = low <= v["actual"] <= high
        if v.get("v2") is not None and v.get("actual") is not None:
            v["v2Error"] = round(abs(v["v2"] - v["actual"]), 6)
            if v.get("v2Range"):
                low, _, high = v["v2Range"]
                v["v2Covered"] = low <= v["actual"] <= high
        if v.get("typical") is not None and v.get("actual") is not None:
            v["typicalError"] = round(abs(v["typical"] - v["actual"]), 6)
        v["locked"] = bool(v.get("locked") or now >= datetime.fromisoformat(v["kick"]))
        if all(v.get(k) is not None for k in (*MODELS, "actual")) and v.get("saved"):
            errors = {k: round(abs(v[k] - v["actual"]), 6) for k in MODELS}
            if v.get("optimized") is not None:
                v["optimizedError"] = round(abs(v["optimized"] - v["actual"]), 6)
            if v.get("enhanced") is not None:
                v["enhancedError"] = round(abs(v["enhanced"] - v["actual"]),6)
            v["errors"] = errors
            v["best"] = [k for k in MODELS if errors[k] == min(errors.values())]
        rows.append(v)
    by_id = {r["playerId"]:r for r in rows}
    review=[]
    for pair in card.get("v4Pairs", []):
        a,b = (by_id.get(pair[k]) for k in ("a","b"))
        if not a or not b or not a.get("v4") or not b.get("v4"):
            continue
        if datetime.fromisoformat(pair["saved"]) >= min(datetime.fromisoformat(r["kick"]) for r in (a,b,pair)):
            continue
        entry=dict(side=pair["side"],p=pair["p"])
        if a.get("actual") is not None and b.get("actual") is not None and a["actual"]!=b["actual"]:
            winner=a["actual"]>b["actual"]
            entry.update(correct=(pair["p"]>=.5)==winner,v2Correct=pair["base"]==winner)
        review.append(entry)
    return dict(year=card["year"], week=card["week"], checked=card["checked"], rows=rows,v4Review=review)


def capture():
    from feeds import refresh
    from pulse import latest_rosters
    from app import Lab, refresh_projections

    if not refresh_projections():
        raise ValueError("No fresh forecast")
    refresh()
    lab = Lab(rosters=latest_rosters())
    if lab.meta["rosterSource"] != "Sleeper roster":
        raise ValueError("Could not verify current rosters")
    roster = {}
    for i in lab.m.ids:
        if i in lab.meta["extras"]:
            continue
        roster[i] = dict(lab.meta["players"][i], side="mine" if i in lab.ids else "opp",
                         starter=i in lab.star or i in lab.their_star)
        starters = lab.star if i in lab.ids else lab.their_star
        if i in starters:
            roster[i]["slot"] = C["slots"][starters.index(i)]
    return roster, lab.run({"live": False}, online=True, projections_only=True)


def tick():
    store = Archive()
    now = datetime.now(UTC)
    y, w = C["season"], C["week"]
    cards = list(store.cards())
    if not any((c["year"], c["week"]) == (y, w) for c in cards):
        cards.append(dict(year=y, week=w, rules=ppr_rules(), rows={}, n=C["simulations"]))
    for card in cards:
        year, week = card["year"], card["week"]
        active = (year, week) == (y, w)
        previous = card.get("checked")
        if previous and now - datetime.fromisoformat(previous) < timedelta(minutes=5):
            continue
        if card["rows"]:
            end = max(datetime.fromisoformat(r["kick"]) for r in card["rows"].values())
            if now > end + timedelta(days=7):
                continue
        board = games(year, week)
        future = [datetime.fromisoformat(g["kick"]) - now for g in board.values() if g["pre"]]
        soon = any(timedelta() < t <= timedelta(minutes=75) for t in future)
        elapsed = now - datetime.fromisoformat(previous) if previous else timedelta(days=10)
        # Populate the new model for upcoming games only. Never backfill a kickoff.
        missing_events = active and any(
            row.get("saved") and (row.get("events") is None or (row.get("v3") is not None and row.get("v2") is not None and row.get("v5") is None)) and not row.get("locked")
            and board.get(row["team"], {}).get("pre")
            and datetime.fromisoformat(board[row["team"]]["kick"]) > now
            for row in card["rows"].values()
        )
        if not soon and not missing_events and elapsed < timedelta(minutes=55):
            continue
        if active and future and (soon or missing_events or elapsed >= timedelta(minutes=55)):
            roster, forecasts = capture()
            board = games(year, week)
            freeze(card, board, roster, forecasts, datetime.now(UTC))
        stats = {}
        if any(g["final"] for g in board.values()):
            stats = get(f"https://api.sleeper.app/v1/stats/nfl/regular/{year}/{week}")
            if not stats:
                raise ValueError("Missing Sleeper results")
        settle(card, board, stats, datetime.now(UTC))
        card["checked"] = datetime.now(UTC).isoformat()
        store.append(card)
        print(year, week, "saved", sum("saved" in r for r in card["rows"].values()),
              "scored", sum("actual" in r for r in card["rows"].values()))


if __name__ == "__main__":
    from releases import activate
    activate()
    tick()
