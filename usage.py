"""Prior-only workload forecasts and opponent strength."""

from collections import defaultdict
from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

from data import C, D, ppr_rules, read
from lineup import FIELDS, points

SKILL = ("RB", "WR", "TE", "QB")


@lru_cache(None)
def season(y):
    history = defaultdict(list)
    rules = ppr_rules()
    stop = C["week"] if y == C["season"] else 18
    for w in range(1, stop):
        for i, s in read(f"{y}-{w}-stats")[0].items():
            if not s.get("gp"):
                continue
            history[i].append(
                [
                    w,
                    round(points(s, rules), 2),
                    s.get("rec_tgt", 0),
                    s.get("rush_att", 0),
                    s.get("off_snp", 0) / max(1, s.get("tm_off_snp", 0)),
                    s.get("pass_att", 0),
                    s.get("rec", 0),
                ]
            )
    return dict(history)


def features(games):
    v = np.array(games[-5:])[:, 1:]
    return np.r_[v.mean(0), v[-2:].mean(0), v[-1], len(v)]


@lru_cache(None)
def train(y):
    # Inputs contain no provider forecasts. Targets come from the next played game.
    from model import P

    by_pos = defaultdict(list)
    for year in range(2023, y):
        for i, games in season(year).items():
            pos = P.get(i, [None])[0]
            if pos not in SKILL:
                continue
            for j in range(3, len(games)):
                if max(g[4] for g in games[max(0, j - 5) : j]) < 0.1:
                    continue
                by_pos[pos].append((features(games[:j]), games[j][1]))
    fits = {}
    for pos, rows in by_pos.items():
        x, z = map(np.array, zip(*rows))
        avg = x.mean(0)
        sd = x.std(0).clip(0.01)
        a = (x - avg) / sd
        beta = np.linalg.solve(a.T @ a + 60 * np.eye(a.shape[1]), a.T @ (z - z.mean()))
        fits[pos] = (avg, sd, beta, z.mean())
    return fits


@lru_cache(None)
def defenses(y, w):
    rules = ppr_rules()
    g = pd.read_csv(
        D / "history.csv",
        usecols=["season", "week", "opponent_team", "position", "league_points"],
    )
    g = g[(g.season == y) & (g.week < w)]
    if y == C["season"] and (D / "current.parquet").exists():
        expr = "+".join(f"coalesce({c},0)*{rules.get(k, 0)}" for k, c in FIELDS.items())
        expr += "+6*coalesce(special_teams_tds,0)+6*coalesce(fumble_recovery_tds,0)"
        fresh = duckdb.execute(
            f"select season,week,opponent_team,position,({expr}) league_points from read_parquet(?) where season=? and week<? and season_type='REG'",
            [str(D / "current.parquet"), y, w],
        ).df()
        g = pd.concat([g[~g.week.isin(fresh.week)], fresh])
    weekly = (
        g[g.position.isin(SKILL)]
        .groupby(["position", "opponent_team", "week"])
        .league_points.sum()
        .reset_index()
    )
    out = {}
    for pos, t in weekly.groupby("position"):
        recent = t.groupby("opponent_team").tail(5)
        avg = t.league_points.mean()
        ranks = t.groupby("opponent_team").league_points.mean().rank()
        for team, rows in t.groupby("opponent_team"):
            vals = rows.league_points
            m = vals.mean()
            last = vals.tail(5).mean()
            ratio = 0.65 * m / avg + 0.35 * last / recent.league_points.mean()
            out[pos, team] = {
                "average": float(m),
                "last": float(last),
                "rank": int(ranks[team]),
                "league": float(avg),
                "effect": float(
                    np.clip((ratio - 1) * len(vals) / (len(vals) + 6), -0.3, 0.3)
                ),
            }
    return out


def estimate(y, w, i, pos, opp):
    games = [g for g in season(y).get(i, []) if g[0] < w]
    defense = defenses(y, w).get((pos, opp), {})
    pred = None
    if len(games) >= 3 and pos in SKILL:
        avg, sd, beta, intercept = train(y)[pos]
        pred = float(np.clip((features(games) - avg) / sd @ beta + intercept, 0, 40))
    return pred, defense, games[-5:]


def pool(proj, teams):
    from model import P

    return {
        i: x
        for i, x in proj.items()
        if i in P
        and P[i][0] in SKILL
        and P[i][1] in teams
        and (x.get("rush_att", 0) + x.get("rec_tgt", 0) + x.get("pass_att", 0)) > 0
    }


def inside_five(stats, h):
    # Smooth sparse inside-five usage with 25 league-prior carries.
    rate = (h.get("goal", 0) + 1) / (25 + h.get("carries", 0) * h.get("games", 0))
    return stats.get("rush_att", 0) * rate


def changes(ids, players, loads, carry, target, goal=None):
    """Allocate part of missing work among active teammates, never to opponents."""
    from model import P

    delta = np.zeros((len(next(iter(loads.values()))), len(ids)))
    goal = C["role"]["goal_transfer"] if goal is None else goal
    columns = {k: j for j, k in enumerate(ids)}
    for i, load in loads.items():
        if i not in players or np.all(load == 1):
            continue
        pos, team = P[i][:2]
        mates = [k for k in players if k != i and P[k][1] == team]
        if pos == "QB":
            for k in mates:
                if k in columns and P[k][0] in ("WR", "TE"):
                    delta[:, columns[k]] -= (
                        0.15
                        * (1 - load)
                        * players[k].get("pts_ppr", 0)
                        * min(1, players[i].get("pass_att", 0) / 25)
                    )
            continue
        for field, share, rate, positions in [
            ("rush_att", carry, 0.43, ["RB"]),
            ("goal_att", goal, 6.0 * C["role"]["goal_conversion"], ["RB"]),
            ("rec_tgt", target, 1.5, ["RB", "WR", "TE"]),
        ]:
            volume = players[i].get(field, 0)
            if not volume:
                continue
            weights = {
                k: players[k].get(field, 0) * loads.get(k, 1.0)
                for k in mates
                if P[k][0] in positions and players[k].get(field, 0) > 0
            }
            denom = np.maximum(1e-8, sum(weights.values()))
            for k, weight in weights.items():
                if k in columns:
                    delta[:, columns[k]] += (
                        (1 - load) * volume * share * rate * weight / denom
                    )
    return np.clip(delta, -6, 10)


@lru_cache(None)
def rb_errors(y, w):
    """Paired pre-week projected vs recorded RB components, by opponent."""
    from model import hist

    rows = hist.reset_index()
    rows = rows[(rows.season == y) & (rows.week < w) & (rows.position == "RB")]
    matchup = {(r.week, r.id): r.opponent_team for r in rows.itertuples()}
    if y == C["season"] and (D / "current.parquet").exists():
        ids = (
            pd.read_csv(D / "ids.csv", dtype=str)
            .set_index("gsis_id")
            .sleeper_id.to_dict()
        )
        for week, g, opp in duckdb.execute(
            "select week,player_id,opponent_team from read_parquet(?) where season=? and week<? and position='RB' and season_type='REG'",
            [str(D / "current.parquet"), y, w],
        ).fetchall():
            if g in ids:
                matchup[week, ids[g]] = opp
    data = defaultdict(list)
    rules = ppr_rules()
    for week in range(1, w):
        actual = read(f"{y}-{week}-stats")[0]
        for i, s in read(f"{y}-{week}-projections")[0].items():
            opp = matchup.get((week, i))
            a = actual.get(i, {})
            if not opp or not a.get("gp"):
                continue

            def parts(x):
                return [
                    sum(
                        x.get(k, 0) * v
                        for k, v in rules.items()
                        if k.startswith(prefix)
                    )
                    for prefix in ("rush", "rec")
                ]

            data[opp].append(
                [week, points(s, rules), points(a, rules), *parts(s), *parts(a)]
            )
    result = {}
    for opp, values in data.items():
        x = np.array(values)
        n = len(set(x[:, 0]))
        p, a = x[:, 3:5].sum(0), x[:, 5:].sum(0)
        effect = np.clip(
            (a - p) / np.maximum(p, 1) * n / (n + C["role"]["opponent_prior_games"]),
            -0.30,
            0.30,
        )
        result[opp] = dict(
            rushing=effect[0],
            receiving=effect[1],
            projected=x[:, 1].sum() / n,
            actual=x[:, 2].sum() / n,
            count=n,
        )
    return result


def play_chance(tag, body=None, practice=None):
    if tag != "Questionable":
        return C["play"].get(tag, 1.0)
    chance = C["questionable"].get((body or "").lower(), C["play"][tag])
    return float(
        np.clip(
            chance + {"DNP": -0.15, "Full": 0.10, "FP": 0.10}.get(practice, 0), 0, 1
        )
    )


def promotion(i, players, report, proj, games):
    from model import P

    pos, team, _, _ = P[i]
    if pos != "RB" or not team:
        return []
    carries = proj.get(i, {}).get("rush_att", 0)
    prior = np.mean([g[3] for g in games]) if games else 0
    if carries < 8 or (
        carries - prior < C["role"]["min_carry_gain"]
        and report.get(i, [None, None, None])[2] != 1
    ):
        return []
    missing = []
    for k, (p, t, tag, name) in players.items():
        if p != "RB" or team != t or i == k:
            continue
        status = report.get(k, [tag])[0]
        if play_chance(status) > 0:
            continue
        hist = season(C["season"]).get(k, [])
        if hist and np.mean([x[3] + x[2] for x in hist[-5:]]) >= 4:
            missing.append(name or k)
    return sorted(missing)
