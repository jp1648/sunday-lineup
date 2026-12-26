"""Private scenario runner. No writes to the fantasy platform."""

import os
import time
from datetime import datetime
from feeds import refresh
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

from data import C, D, ppr_rules, read
from events import simulate
from model import G, P, Week, best, projection

latest_lines = None
from opportunities import profile
from reliability import history, reliability
from sim import standings
from usage import changes
from independent import model_data, sample as sample_independent, apply_live
from pulse import Pulse, latest_rosters
from interval_lab import reference
import enhanced
import sleeper_median
import v3
import v4
import v5
import zlib


class Lab:
    def __init__(self, n=C["simulations"], rosters=None, comparison=None):
        self.n = n
        y, w = C["season"], C["week"]
        meta = read(str(y))[0]
        me = meta["mine"]
        match = next(
            g
            for g in meta["winners_bracket"]
            if g["r"] == C["week"] - C["playoff_start"] + 1 and me in (g["t1"], g["t2"])
        )
        other = match["t1"] + match["t2"] - me
        self.artifact = model_data()
        self.enhanced = enhanced.load()
        ref = D / "precision.json"
        self.precision = json.loads(ref.read_text()) if ref.exists() else {}
        if (self.precision.get("season"), self.precision.get("week")) != (y, w):
            self.precision = {}
        self.rosters = rosters
        source = "Saved roster"
        if rosters:
            available = self.artifact["players"]
            if all(
                k in rosters
                and len(rosters[k]["starters"]) == len(C["slots"])
                and all(i in available and i in P for i in rosters[k]["players"])
                and set(rosters[k]["starters"]) <= set(rosters[k]["players"])
                for k in (me, other)
            ):
                for k in (me, other):
                    meta["teams"][str(k)].update(rosters[k])
                source = "Sleeper roster"
        teams = [meta["teams"][str(j)] for j in [me, other]]
        owned = {i for t in meta["teams"].values() for i in t["players"]}
        if rosters:
            if comparison and len(rosters) == C["teams"]:
                owned.clear()
            owned.update(i for t in rosters.values() for field in ("players", "reserve", "taxi") for i in t.get(field, []))
        extras = [
            i
            for i in dict.fromkeys([comparison] if comparison else C.get("comparison", {}).get("players", []))
            if i in P and i not in owned and P[i][0] in C["shape"]
        ]
        teams[0] = {**teams[0], "players": teams[0]["players"] + extras}
        self.star = teams[0]["starters"]
        seed = standings(meta)
        self.tie = bool(seed[me - 1] < seed[other - 1])
        self.skill = pd.read_csv(D / "teams.csv").set_index("roster").efficiency[other]
        self.m = m = Week(y, w, teams, ppr_rules(), True, latest=latest_lines)
        self.ids = m.ids[m.blocks[0]]
        self.pulse = Pulse()
        self.schedule = list(G[(G.season == y) & (G.week == w)].itertuples())
        self.artifact_teams = {
            t for g in self.schedule for t in (g.home_team, g.away_team)
        }
        self.their_star = teams[1]["starters"]
        self.reserve = {i for t in teams for i in (t.get("reserve") or [])}
        peers = {
            k
            for i in m.ids
            for k in self.artifact["players"][i]["rbWork"]
            if k in P and P[k][1] == P[i][1]
        }
        self.keys = list(dict.fromkeys(m.ids + sorted(m.pool) + sorted(peers)))
        rng = np.random.default_rng(C["seed"])
        self.u, self.noise, self.z, self.events, self.fraction = m.draw(
            rng, n, [1, 1], rng.standard_normal((n, len(m.ids))), raw=True
        )
        self.uniforms = {i: self.u[:, j] for j, i in enumerate(m.ids)}
        for i in self.keys:
            if i not in self.uniforms:
                self.uniforms[i] = rng.random(n)
        self.chance = {i: m.chance(i) for i in self.keys}
        schedule = {}
        for g in G[(G.season == y) & (G.week == w)].itertuples():
            for a, b, loc in [
                (g.away_team, g.home_team, "at"),
                (g.home_team, g.away_team, "vs"),
            ]:
                schedule[a] = f"{loc} {b} · {g.weekday[:3]} {g.gametime} ET"
        players = {}
        for i in self.keys:
            pos, team, tag, name = P[i]
            tag, body, depth, practice = m.report.get(i, [tag, None, None, None])
            players[i] = {
                "injury": body,
                "depth": depth,
                "practice": practice,
                "pos": pos,
                "team": team,
                "tag": tag,
                "name": name or i,
                "chance": self.chance[i],
                "match": schedule.get(
                    {"LAR": "LA", "WSH": "WAS"}.get(team, team), "Bye"
                ),
            }
        for j, i in enumerate(m.ids):
            changed = P[i][0] == "RB" and P[i][1] in m.changed_rooms
            players[i].update(
                m.info[j],
                splitChanged=changed,
                backfield=[
                    {"name": P[k][3], "carries": v.get("rush_att", 0)}
                    for k, v in m.pool.items()
                    if P[k][:2] == P[i][:2] and v.get("rush_att", 0) > 0
                ] if changed else [],
                sleeper=(projection(i, latest_lines[i], ppr_rules())
                         if latest_lines is not None and i in latest_lines
                         else None if latest_lines is not None or not m.active[j]
                         else m.info[j]["base"]),
                eligible=bool(m.active[j]),
                localEligible=i not in self.reserve
                and m.teams[j] in self.artifact_teams,
                recent=profile(y, w, i),
                context=self.enhanced.get("players", {}).get(i),
                teamCode=m.teams[j],
                opp=m.opps[j],
            )
        import components, v2_positions
        self.adjustment = sleeper_median.load()
        self.typical, report = components.live(P, latest_lines or m.projections, m.ids)
        self.v2_positions = v2_positions.predict(P, latest_lines or m.projections)
        self.v4_inputs = {}
        inputs = {}
        self.v3 = v3.predict(P, latest_lines or m.projections, set(m.ids), decision_inputs=self.v4_inputs, forecast_inputs=inputs)
        self.v5 = {}
        for i, r in inputs.items():
            band = self.v2_positions.get(i, self.typical.get(i, {}).get("v2Range"))
            if band is not None and self.chance[i]:
                result = v5.predict(r, band[1], self.v3[i]["v3"], players[i]["splitChanged"])
                if result:
                    self.v5[i] = result
        self.meta = {
            "v5": bool(self.v5),
            "v3": bool(self.v3),
            "sleeperMedian": self.adjustment,
            "typical": bool(report),
            "v2": bool(self.v2_positions) or any("v2Range" in v for v in self.typical.values()),
            "typicalReport": report,
            "players": players,
            "updated": m.feed.get("updated"),
            "extras": extras,
            "shortcuts": C.get("shortcuts", {}),
            "rosterSource": source,
            "validation": history()[0],
            "backtest": self.artifact["metrics"],
            "contextTest": self.enhanced.get("metrics", []),
            "propAudit": json.loads((D/"prop-audit.json").read_text()) if (D/"prop-audit.json").exists() else None,
            "replacement": self.artifact["rb"],
            "ids": self.ids,
            "star": self.star,
            "slots": C["slots"],
            "n": n,
            "opponent": m.ids[m.blocks[1]],
            "seeds": [int(seed[i - 1]) for i in (me, other)],
            "defaults": {
                **C["adjustments"],
                "prop_weight": 0.0,
                "goal_transfer": C["role"]["goal_transfer"],
                "market_weight": C["market_weight"],
                "hazard": C["hazard"],
            },
            "training": (json.loads((D / "training.json").read_text())
                         if (D / "training.json").exists() else None),
            "season": y,
            "week": w,
        }

    def stat_forecast(self, i, pulse):
        if i in pulse["live"] or not self.chance[i]:
            return {}
        player = self.meta["players"][i]
        median = sleeper_median.predict(self.adjustment.get("offsets", {}),
                                        player["pos"], player["sleeper"])
        adjusted = {"sleeperMedian": median} if median is not None else {}
        if i in self.v2_positions:
            band = self.v2_positions[i]
            return {**adjusted, "v2": band[1], "v2Range": band}
        if i not in self.typical:
            return adjusted
        row = self.typical[i]
        if "v2Range" in row:
            adjusted.update(v2=row["v2Range"][1], v2Range=row["v2Range"])
        return {**adjusted, "typical": row["typical"], "targetRange": row.get("targetRange"),
                "components": {k:v for k,v in row.items() if k not in ("typical","targetRange","v2Range")}}

    def comparisons(self, i, pulse, independent, current, optimized):
        row = self.stat_forecast(i, pulse)
        if i in self.v3 and i not in pulse["live"] and self.chance[i]:
            row.update(self.v3[i])
            row.update(self.v5.get(i, {}))
            row.update(v3.alert(row, self.meta["players"][i]["sleeper"],
                                independent, current, optimized))
            decision = v4.decision(self.v4_inputs.get(i), row.get("v2"), independent, optimized)
            if decision:
                row["v4"] = decision
        return row

    def run(self, params, online=False, *, projections_only=False):
        m = self.m

        def num(v):
            v = float(v)
            if not 0 <= v <= 1:
                raise ValueError("Expected 0–1")
            return v

        settings = {k: num(params.get(k, v)) for k, v in self.meta["defaults"].items()}
        custom = params.get("status", {})
        loads = {}
        for i in self.keys:
            chance, capacity = custom.get(i, [self.chance[i], 1])
            if i in m.ids or num(chance) < 1 or num(capacity) < 1:
                loads[i] = (self.uniforms[i] < num(chance)) * num(capacity)
        volume = np.column_stack([loads[i] for i in m.ids]) * m.active
        delta = changes(
            m.ids,
            m.pool,
            loads,
            settings["carry_transfer"],
            settings["target_transfer"],
            settings["goal_transfer"],
        )
        means = m.forecast(
            settings["market_weight"],
            settings["usage_weight"],
            settings["defense_weight"],
        )
        wind = {k: 100 * num(float(v) / 100) for k, v in params.get("wind", {}).items()}
        weather = means * (m.weather_factor(wind) - 1)
        mu = (means + weather + delta) * volume
        hit = (self.events < settings["hazard"]) & (m.pos != "DEF")
        pts = np.rint(
            100
            * np.maximum(
                mu + self.z * np.sqrt(volume), np.where(m.pos == "DEF", -4, -2)
            )
            * np.where(hit, self.fraction, 1)
        )
        engine = params.get("engine", "benchmark")
        if engine not in ("benchmark", "events", "independent", "enhanced"):
            raise ValueError("Unknown projection engine")
        threshold = float(params.get("bust", 8))
        if not 0 <= threshold <= 100:
            raise ValueError("Invalid bust score")
        lines = None
        pulse = (
            self.pulse.poll(self.meta["players"], self.schedule)
            if online
            else self.pulse.state
        )
        live = pulse["live"] if params.get("live", True) else {}
        props = {k: 50 * num(float(v) / 50) for k, v in params.get("props", {}).items()}
        baseline = pts.mean(0) / 100
        independent, expected, info = sample_independent(
            self.artifact,
            m.ids,
            self.meta["players"],
            loads,
            m.weather_factor(wind),
            pulse["props"],
            settings["prop_weight"],
            props,
            m.report,
            P,
        )
        trial = (self.meta.get("propAudit") or {}).get("walk", {}).get(str(C["season"]))
        optimized = {}
        if trial:
            for j, i in enumerate(m.ids):
                f = self.enhanced.get("players", {}).get(i, {}).get("features", {})
                # The fitted correction only covers yards and receptions.
                # Archived prop deltas were calibrated against the old backfield.
                if self.meta["players"][i]["splitChanged"]:
                    continue
                if i in pulse["live"] or "market_delta" not in f:
                    continue
                if "market_rushing_attempts" in f and "market_rushing_yards" not in f:
                    continue
                shift = 4 * trial["weight"] * f["market_delta"]
                optimized[i] = float(baseline[j] + shift * volume[:, j].mean())
        context_info = {}
        if engine == "enhanced" or projections_only:
            if engine == "enhanced" and not self.enhanced:
                raise ValueError("No context data for this week")
            adjusted_draws, context_info = enhanced.simulate(
                self.enhanced, m, pts, volume, delta, pulse["props"], settings["prop_weight"]
            )
            if projections_only:
                del independent, expected, pts
                event_draws, event_lines = simulate(
                    m, C["season"], C["week"], volume, loads, settings, C["seed"], wind, props
                )
                event_means = event_draws.mean(0) / 100
                del event_draws, event_lines
                return {i: {**self.comparisons(i, pulse, info[i]["ppr"], baseline[j], optimized.get(i)), "events": float(event_means[j]), "benchmark": float(baseline[j]), "independent": info[i],
                            "enhanced": float(adjusted_draws[:,j].mean()/100) if i in context_info else None,
                            "optimized": optimized.get(i),
                            "marketLines": pulse["props"].get(i,{}),
                            "practice": self.meta["players"][i].get("practice"),
                            "status": self.meta["players"][i].get("tag")}
                        for j, i in enumerate(m.ids)}
            pts = adjusted_draws
            mu = mu + volume * np.array([context_info.get(i,{}).get("shift",0)
                                        + context_info.get(i,{}).get("liveMarket",0) for i in m.ids])
        if engine == "independent":
            pts = independent
            mu = expected
            volume = np.column_stack([loads[i] for i in m.ids]) * [
                i not in self.reserve for i in m.ids
            ]
        del independent, expected
        if engine == "events":
            pts, lines = simulate(
                m,
                C["season"],
                C["week"],
                volume,
                loads,
                settings,
                C["seed"],
                wind,
                props,
            )
        apply_live(pts, m.ids, live)
        b = m.blocks[1]
        rank = mu[:, b] + self.noise[:, b] * min(6, 30 * (1 - self.skill))
        rank = np.where(volume[:, b] > 0, rank, -np.inf)
        for j, i in enumerate(m.ids[b]):
            if i in live:
                rank[:, j] = 1e6 if i in self.their_star else -np.inf
        lineup = best(rank, m.pos[b])
        their = (pts[:, b] * lineup).sum(1)
        current = params.get("lineup", self.star)
        slot = int(params.get("slot", 7))
        if len(current) != 10 or len(set(current)) != 10 or not 0 <= slot < 10:
            raise ValueError("Invalid lineup")

        def legal(i, j):
            pos = C["slots"][j]
            return (
                i in self.ids
                and self.meta["players"][i][
                    "localEligible" if engine == "independent" else "eligible"
                ]
                and (
                    P[i][0] == pos or (pos == "FLEX" and P[i][0] in ["RB", "WR", "TE"])
                )
            )

        if not all(legal(i, j) for j, i in enumerate(current)):
            raise ValueError("Ineligible starter")
        if any(
            (new in live or orig in live) and new != orig
            for new, orig in zip(current, self.star)
        ):
            raise ValueError(
                "A game has started. Reset your lineup or turn off live scoring for a replay."
            )
        locked = [k for j, k in enumerate(current) if j != slot]
        fixed = pts[:, [self.ids.index(i) for i in locked]].sum(1)

        def summarize(v):
            win = (v >= their if self.tie else v > their).mean()
            return {
                "total": v.mean() / 100,
                "win": win,
                "se": np.sqrt(win * (1 - win) / self.n),
            }

        # Attribute the change in expected points at each stage of the same draws.
        blend = m.forecast(0, settings["usage_weight"], 0)
        market = m.forecast(settings["market_weight"], settings["usage_weight"], 0)
        standard = (
            not custom and not wind and not props and settings == self.meta["defaults"]
        )
        forecasts = {}
        for j, i in enumerate(m.ids):
            draws = pts[:, j] / 100
            avg = draws.mean()
            shift = delta[:, j].mean()
            adjusted = mu[:, j].mean()
            bounds = np.percentile(draws, [0, 5, 10, 50, 90, 95, 100]).tolist()
            details = {}
            if lines is not None:
                line = lines[j]
                sample = int(np.argmin(abs(draws - avg)))
                details = {
                    "averages": {k: float(v.mean()) for k, v in line.items()},
                    "example": {
                        k: int(v[sample]) for k, v in line.items() if v[sample]
                    },
                    "score": float(draws[sample]),
                    "parts": {
                        k: float(v.mean() * ppr_rules()[k])
                        for k, v in line.items()
                        if k in C["ppr"] and v.any()
                    },
                }
            forecasts[i] = {
                **self.comparisons(i, pulse, info[i]["ppr"], baseline[j], optimized.get(i)),
                "bounds": bounds,
                "reference": reference(engine, m.pos[j], avg, bounds, m.info[j]["base"], self.precision)
                if standard and i not in pulse["live"] and np.all(volume[:,j] == 1)
                else None,
                "independent": info[i],
                "benchmark": float(baseline[j]),
                "optimized": optimized.get(i),
                "details": details,
                "context": context_info.get(i),
                "replay": reliability(engine, m.pos[j], avg, bounds)
                if engine in ("benchmark","events") and i not in live and np.any(volume[:, j])
                else None,
                "fifteen": float(np.mean(draws >= 15)),
                "twenty": float(np.mean(draws >= 20)),
                "bust": float(np.mean(draws < threshold)),
                "mean": avg,
                "close": float(np.mean(np.abs(draws - avg) <= 5)),
                "ten": float(np.mean(draws >= 10)),
                "blend": blend[j],
                "market": market[j] - blend[j],
                "defense": means[j] - market[j],
                "teammates": shift,
                "weather": weather[j],
                "availability": adjusted - means[j] - shift - weather[j],
                "simulation": avg - adjusted,
                "sd": float(draws.std()) if engine == "independent" else m.sd[j],
            }
        options = {}
        for j, i in enumerate(self.ids):
            if (i in live or current[slot] in live) and i != current[slot]:
                continue
            if i in locked or not legal(i, slot):
                continue
            col = pts[:, j]
            options[i] = dict(
                **summarize(fixed + col),
                mean=col.mean() / 100,
                range=(np.percentile(col, [10, 50, 90]) / 100).tolist(),
                model=info[i]["mean"] if engine == "independent" else means[j],
                shift=info[i]["lift"]
                if engine == "independent"
                else delta[:, j].mean(),
                active=(volume[:, j] > 0).mean(),
            )
        advice = {}
        eligible = [i for i in options if forecasts[i].get("v4") and i not in pulse["live"]]
        if standard and len(eligible) >= 2:
            for i in eligible:
                j = self.ids.index(i)
                d = forecasts[i]["v4"]
                seed = [C["seed"], C["season"], C["week"], zlib.crc32(i.encode())]
                alt = v4.remap(pts[:, j], volume[:, j], d, seed)
                advice[i] = dict(teamWin=float(summarize(fixed + alt)["win"]),
                                 beats={k:v4.chance(d, forecasts[k]["v4"]) for k in eligible if k != i})
        duels = {}
        for i in options:
            a = pts[:, self.ids.index(i)]
            duels[i] = {}
            for other in options:
                v = pts[:, self.ids.index(other)]
                duels[i][other] = {
                    "win": float(np.mean(a > v)),
                    "tie": float(np.mean(a == v)),
                }
        return {
            "engine": engine,
            "n": self.n,
            "duels": duels, "v4Options": advice,
            "pulse": pulse,
            "bust": threshold,
            "forecasts": forecasts,
            "options": options,
            "opponent": their.mean() / 100,
            "original": summarize(
                pts[:, [self.ids.index(i) for i in self.star]].sum(1)
            ),
            "ppr": {i: pts[:, j].mean() / 100 for j, i in enumerate(self.ids)},
        }


def refresh_projections():
    global latest_lines
    from feeds import get
    try:
        y, w = C["season"], C["week"]
        rows = get(f"https://api.sleeper.app/v1/projections/nfl/regular/{y}/{w}")
        valid = {i: v for i, v in rows.items()
                 if v.get("gp") or v.get("pts_ppr") or v.get("pts_std")}
        if len(valid) < 100:
            raise ValueError("Incomplete projections")
        if os.getenv("K_SERVICE") or os.getenv("CLOUD_RUN_JOB"):
            try:
                from free_props import refresh_week
                refresh_week(P, y, w)
            except Exception as exc:
                print("Retaining dated market snapshot", type(exc).__name__)
        latest_lines = valid
        return True
    except Exception as exc:
        print("Keeping cached projections", type(exc).__name__)


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, code=200):
        html = isinstance(data, bytes)
        body = data if html else json.dumps(data, allow_nan=False).encode()
        self.send_response(code)
        self.send_header(
            "Content-Type",
            ("text/html" if html else "application/json") + "; charset=utf-8",
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def waiver_api(self, params=None):
        import waivers
        try:
            self.reply(waivers.handle(lab, params))
        except ValueError as exc:
            self.reply({"error": str(exc)}, 409)
        except Exception as exc:
            print("Waiver service unavailable", type(exc).__name__)
            self.reply({"error": "Could not verify the waiver list or saved results. Refresh and retry."}, 503)

    def do_GET(self):
        if self.path == "/":
            self.reply(Path(__file__).with_name("index.html").read_bytes())
        elif self.path == "/waivers":
            self.waiver_api()
        elif self.path == "/accuracy":
            from tracker import Archive, report, UTC
            if not os.getenv("TRACKER_BUCKET"):
                return self.reply({"error": "Open the Cloud Run app for saved forecasts."}, 503)
            try:
                self.reply([report(c, datetime.now(UTC)) for c in Archive().cards()])
            except Exception as exc:
                print("Archive read failed", type(exc).__name__)
                self.reply({"error": "Forecast history unavailable. Try again shortly."}, 503)
        elif self.path == "/meta":
            global lab, checked, roster_check
            reload_lab = False
            if time.monotonic() - checked > 300:
                checked = time.monotonic()
                refresh()
                refresh_projections()
                reload_lab = True
            rosters = lab.rosters
            if time.monotonic() - roster_check > 60:
                roster_check = time.monotonic()
                rosters = latest_rosters()
            if reload_lab or rosters != lab.rosters:
                lab = Lab(rosters=rosters)
            self.reply(lab.meta)
        else:
            self.send_error(404)

    def do_POST(self):
        if (
            self.path not in ("/run", "/waivers")
            or self.headers.get("Content-Type") != "application/json"
            or int(self.headers.get("Content-Length", 0)) > 32768
        ):
            return self.send_error(400)
        try:
            params = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if params.get("week", C["week"]) != C["week"]:
                return self.reply({"error": "New week available"}, 409)
            if self.path == "/waivers":
                return self.waiver_api(params)
            self.reply(lab.run(params, online=True))
        except (ValueError, TypeError, KeyError, AttributeError, IndexError) as e:
            self.reply({"error": str(e)}, 400)


def initialize():
    global lab, roster_check, checked
    refresh_projections()
    lab = Lab(rosters=latest_rosters())
    roster_check = time.monotonic()
    checked = (
        time.monotonic()
        if lab.meta["updated"]
        and time.time() - datetime.fromisoformat(lab.meta["updated"]).timestamp() < 300
        else -1000
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8764)
    args = parser.parse_args()
    initialize()
    HTTPServer(
        (
            "0.0.0.0" if os.getenv("K_SERVICE") else "127.0.0.1",
            int(os.getenv("PORT", args.port)),
        ),
        Handler,
    ).serve_forever()
