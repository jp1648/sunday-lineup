"""Week-ahead context forecasts. Outcomes are never passed into feature builders."""

import json

import numpy as np
import pandas as pd

from data import C, D, ppr_rules, read
from model import P, market, projection
from unit_lab import build as personnel

GROUPS = ("market", "route", "injury", "coverage", "script")
INPUTS = ["season", "week", "id", "pos", "team", "opp", "sleeper"]


def history():
    g = pd.read_csv(D / "context-replay.csv", dtype={"player": str}).rename(
        columns={"player": "id"}
    )
    g = g[g.engine == "benchmark"].copy()
    teams = pd.read_csv(D / "history.csv", dtype={"id": str}, low_memory=False)[
        ["season", "week", "id", "team"]
    ]
    g = g.merge(
        teams.dropna(subset="id"),
        on=["season", "week", "id"],
        how="left",
        validate="one_to_one",
    )
    g.loc[g.pos == "DEF", "team"] = g.loc[g.pos == "DEF", "id"].replace(
        {"LAR": "LA", "WSH": "WAS"}
    )
    games = {(y, w): market(y, w) for y, w in g.groupby(["season", "week"]).groups}
    g["opp"] = [
        games[y, w].get(t, (None,))[0] for y, w, t in zip(g.season, g.week, g.team)
    ]
    return g


def upcoming():
    y, w = C["season"], C["week"]
    slate = market(y, w)
    lines = read(f"{y}-{w}-projections")[0]
    rows = []
    for i, (pos, t, *_) in P.items():
        team = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX"}.get(t, t)
        if pos in C["shape"] and team in slate and i in lines:
            rows.append(
                (
                    y,
                    w,
                    i,
                    pos,
                    team,
                    slate[team][0],
                    projection(i, lines[i], ppr_rules()),
                )
            )
    return pd.DataFrame(rows, columns=INPUTS)


def design(rows):
    import market_lab
    import matchup_lab
    import script_lab

    inputs = rows[INPUTS].copy()
    unit, labels = personnel(inputs)
    outputs = [unit]
    for module in (market_lab, matchup_lab, script_lab):
        v = module.features(inputs.copy())
        if not v.index.equals(inputs.index):
            raise ValueError(module.__name__ + " changed row order")
        outputs.append(v)
    x = (
        pd.concat(outputs, axis=1, verify_integrity=True)
        .astype(float)
        .replace([np.inf, -np.inf], np.nan)
    )
    # When true charted routes are available use their share instead of
    # overall snap share as the receiving opportunity input.
    x["route_snap_share_5"] = x.route_observed_share_5.combine_first(
        x.route_snap_share_5
    )
    return x, labels


def fit(rows, x, year):
    """Regularized position-specific residual adjustment, training years only."""
    if rows.season.max() >= year or not rows.index.equals(x.index):
        raise ValueError("Invalid training cutoff or index")
    spec = {}
    for pos, g in rows.groupby("pos"):
        diff = g.actual - g["mean"]
        z = x.loc[g.index]
        names = [
            k
            for k in z
            if k.startswith(tuple(p + "_" for p in GROUPS))
            and k
            not in {
                "script_line",
                "script_total",
                "market_delta",
                "market_books",
                "market_move",
            }
            and not k.startswith("injury_final_")
            and z[k].count() >= 75
            and z[k].std() > 0.001
        ]
        avg = z[names].mean()
        sd = z[names].std()
        b = ((z[names] - avg) / sd).clip(-3, 3).fillna(0).values
        # One standard deviation is weak evidence relative to weekly PPR dispersion.
        beta = np.linalg.solve(
            b.T @ b + np.eye(len(names)) * 4000, b.T @ (diff - diff.mean())
        )
        spec[pos] = {
            k: [float(avg[k]), float(sd[k]), float(v)] for k, v in zip(names, beta)
        }
    return spec


def contributions(rows, x, spec):
    out = pd.DataFrame(0.0, index=rows.index, columns=GROUPS)
    for pos, g in rows.groupby("pos"):
        for k, (avg, sd, beta) in spec.get(pos, {}).items():
            if k in x:
                out.loc[g.index, k.split("_")[0]] += (
                    (x.loc[g.index, k] - avg) / sd
                ).clip(-3, 3).fillna(0) * beta
    out["market"] += x.market_delta.fillna(0)
    return out


def replays(rows, x, year):
    from precision import load_cases, matched, paired

    a, groups = load_cases()
    common = matched(year, a, groups)
    train = rows.season < year
    spec = fit(rows[train], x[train], year)
    c = contributions(rows, x, spec)
    scores = rows[["season", "week", "id", "pos"]].join(c)
    scores["prop_change"] = x.market_delta
    scores["books"] = x.market_delta.notna()
    scores["injury_data"] = x.injury_previous_limited.notna()
    scores["current_report"] = x.injury_current_known.eq(1)
    scores["unit"] = x.coverage_primary_ypt.notna()
    scores["route_data"] = x.filter(regex="^route_").notna().any(axis=1)
    scores["pace"] = x.script_pace.notna()
    t = common.merge(scores, on=["season", "week", "id", "pos"], validate="one_to_one")
    if len(t) != len(common):
        raise ValueError("Missing comparison")
    total = t[list(GROUPS)].sum(axis=1).clip(-3, 3)
    t["enhanced"] = t.current + total
    t["typical"] = t.current_typical + total
    result = {
        "year": year,
        "weeks": int(t.week.nunique()),
        "n": len(t),
        "models": {
            k: paired(t, t[k], t.enhanced)
            for k in ("sleeper", "current", "event", "independent")
        },
        "typical": paired(t, t.current, t.typical),
        "vs_offset": paired(t, t.current_typical, t.typical),
        "individual": {k: paired(t, t.current, t.current + t[k]) for k in GROUPS},
        "remove": {k: paired(t, t.enhanced - t[k], t.enhanced) for k in GROUPS},
        "inputs": {
            k: int(t[k].sum())
            for k in (
                "books",
                "injury_data",
                "current_report",
                "unit",
                "route_data",
                "pace",
            )
        },
    }
    if t.books.any():
        s = t[t.books]
        result["props"] = paired(s, s.current, s.current + s.prop_change)
    t.to_csv(D / f"enhanced-{year}.csv", index=False)
    return result, spec


def prepare():
    rows = history()
    x, _ = design(rows)
    x.to_csv(D / "advanced-features.csv", index=False)
    print(x.count())
    metrics = []
    for year in (2025, 2026):
        result, spec = replays(rows, x, year)
        metrics.append(result)
        print(year, result["n"], result["models"]["current"], result["inputs"])
    (D / "enhanced-fit.json").write_text(
        json.dumps(dict(metrics=metrics, spec=spec), allow_nan=False)
    )


def build():
    artifact = json.loads((D / "enhanced-fit.json").read_text())
    rows = upcoming()
    x, labels = design(rows)
    from stat_props import forecast, market_total

    local = forecast(rows)
    contrib = contributions(rows, x, artifact["spec"])
    players = {}
    for j, i in enumerate(rows.id):
        d = x.iloc[j].dropna().to_dict()
        players[i] = dict(features=d, terms=contrib.iloc[j].to_dict(), **labels[j])
        stats = local.iloc[j]
        if pd.notna(stats.local):
            quotes = {
                k.removeprefix("market_"): v
                for k, v in d.items()
                if k.startswith("market_")
            }
            players[i]["local"] = float(stats.local)
            players[i]["gamesUsed"] = int(stats.games_used)
            if any(
                k in quotes
                for k in (
                    "passing_yards",
                    "rushing_yards",
                    "receiving_yards",
                    "receptions",
                )
            ):
                players[i]["localMarket"] = market_total(stats, quotes)
    from script_lab import fit_script

    result = dict(
        script=fit_script(C["season"], C["week"]),
        season=C["season"],
        week=C["week"],
        players=players,
        metrics=artifact["metrics"],
    )
    dest = D / "enhanced.json"
    dest.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
    dest.with_suffix(".tmp").replace(dest)
    print("Enhanced", len(players), "forecasts")


def load():
    file = D / "enhanced.json"
    if not file.exists():
        return {}
    data = json.loads(file.read_text())
    if (data["season"], data["week"]) != (C["season"], C["week"]):
        return {}
    return data


def simulate(artifact, model, points, volume, transfer, props, weight):
    """Apply prior-only corrections to active draws, sharing script shocks by game.

    Existing transfers already reallocate the missing touches. Vary the sensitivity
    of that workload to game state without allocating those touches twice.
    """
    from independent import shock
    from market_lab import STATS
    from script_lab import fitted_scenario

    n = len(points)
    result = points.copy()
    details = {}
    baseline = getattr(model, "projections", {})
    shocks = {}
    for j, i in enumerate(model.ids):
        p = artifact.get("players", {}).get(i)
        if not p:
            continue
        t, o, pos = model.teams[j], model.opps[j], model.pos[j]
        pair = ":".join(sorted([t, o]))
        if pair not in shocks:
            shocks[pair] = shock("script-" + pair, n)
        z = shocks[pair] * (1 if t < o else -1)
        f = p["features"]
        changed = pos == "RB" and i in P and P[i][1] in getattr(model, "changed_rooms", set())
        terms = (v for k, v in p["terms"].items() if not (changed and k == "market"))
        adj = np.clip(sum(terms), -3, 3)
        extra = 0.0
        if weight and (changed or "market_delta" not in f):
            lines = props.get(i, {})
            stats = baseline.get(i, {})
            gap = sum(
                (lines[k] - stats[col]) * v
                for k, (col, v) in STATS.items()
                if k in lines
                and col in stats
                and (k != "rushing_attempts" or "rushing_yards" not in lines)
            )
            extra = float(weight * np.clip(gap, -6, 6))
        share = f.get("route_target_share_5", 0.0) if pos != "RB" else 0.5
        # Transfer is already the modeled point benefit, converted to carry equivalents.
        lost = np.maximum(0, transfer[:, j]) / 0.43
        sensitivity = 1 + np.minimum(0.35, 0.018 * lost * share)
        # Only the second half sees this distributional change.
        factor = 0.5 + 0.5 * fitted_scenario(
            pos, z * sensitivity, share, 0, 1.0, artifact["script"]
        )
        raw = points[:, j] / 100
        script_change = np.maximum(raw, 0) * (factor - 1)
        active = volume[:, j] > 0
        if active.any():
            script_change[active] -= script_change[active].mean()
        change = (adj + extra) * volume[:, j] + script_change
        result[:, j] = np.rint(
            100
            * np.where(
                volume[:, j] > 0,
                np.maximum(raw + change, -4 if pos == "DEF" else -2),
                0,
            )
        )
        details[i] = dict(
            shift=float(adj),
            liveMarket=extra,
            scriptSd=float(np.std(factor)),
            transfer=float(transfer[:, j].mean()),
        )
    return result, details


if __name__ == "__main__":
    prepare()
    build()
