"""Runtime sampler for the projection-free local model."""

import json, zlib
import numpy as np
from scipy.special import ndtr
from data import C, D


def model_data():
    artifact = json.loads((D / "independent.json").read_text())
    if (artifact["season"], artifact["week"]) != (C["season"], C["week"]):
        raise ValueError(
            "Independent model is for another week. Rebuild it before deployment."
        )
    return artifact


def shock(name, n):
    return np.random.default_rng(
        [C["seed"], zlib.crc32(name.encode())]
    ).standard_normal(n)


def market_change(lines, row, weight):
    # Anchor only components with observed lines. A binary TD price is not expected TDs.
    if not lines or not weight:
        return 0.0
    direct = 0.0
    if "rushing_attempts" in lines and "rushing_yards" not in lines:
        direct += (lines["rushing_attempts"] - row["carries"]) * 0.43
    for k, rate in [
        ("rushing_yards", 0.1),
        ("receiving_yards", 0.1),
        ("passing_yards", 0.04),
        ("receptions", 1.0),
    ]:
        if k in lines:
            direct += rate * (lines[k] - row[k])
    return float(np.clip(direct, -6, 6) * weight)


def sample(
    artifact,
    ids,
    players,
    loads,
    weather,
    props,
    prop_weight,
    manual,
    report,
    identities,
):
    n = len(next(iter(loads.values())))
    matrix = np.empty((n, len(ids)), dtype=np.float64)
    ranking = np.empty_like(matrix)
    info = {}
    for j, i in enumerate(ids):
        player = players[i]
        pos = player["pos"]
        team = player["teamCode"]
        opp = player["opp"]
        row = artifact["players"][i]
        rb = artifact["rb"]
        v = loads[i]
        work = row["rbWork"]
        benefit = np.zeros(n)
        if work and i in work:
            lead = max(work, key=work.get)
            if lead != i and work[lead] >= 9:
                # Give the historical lift to the highest-work available backup only.
                available = np.ones(n)
                for k in sorted(work, key=lambda k: (-work[k], k)):
                    if k == i:
                        break
                    if k != lead:
                        available *= 1 - loads.get(k, 1.0)
                loss = sum(
                    value * (1 - loads.get(k, 1.0))
                    for k, value in work.items()
                    if k != i
                )
                benefit = (
                    available
                    * (1 - loads.get(lead, 1.0))
                    * np.minimum(1.5, loss / rb["lost"])
                )
        lift = float(benefit.mean())
        missing = [
            identities[k][3] or k
            for k, share in artifact["snaps"].items()
            if share >= 0.60
            and k in identities
            and identities[k][0] in ("OL", "OT", "OG", "G", "C", "T")
            and identities[k][1] == player["team"]
            and report.get(k, [None])[0] in ("Out", "IR", "Doubtful")
        ]
        line = (
            -min(0.08, 0.02 * len(missing)) * row["mean"]
            if pos in ("RB", "QB", "WR", "TE")
            else 0.0
        )
        volume = row["carries"] + rb["carries"] * lift
        adj = market_change(
            props.get(i, {}),
            {
                **row,
                "carries": volume,
                "rushing_yards": row["rushing_yards"]
                + rb["carries"] * lift * row["ypc"],
            },
            prop_weight,
        )
        if i in manual and pos in ("RB", "TE", "WR"):
            adj = 0.35 * (
                (manual[i] - volume) * 0.43
                if pos == "RB"
                else (manual[i] - row["targets"]) * 1.5
            )
        target = (row["mean"] + rb["points"] * benefit + line + adj) * weather[j]
        ranking[:, j] = target * v
        band = int(np.searchsorted([5, 10, 15, 20], target.mean(), side="right"))
        curve = np.array(artifact["curves"][pos][band])
        game = shock("game" + ":".join(sorted([team, opp])), n)
        offense = shock("team" + (opp if pos == "DEF" else team), n)
        a = {"QB": 0.65, "DEF": -0.50, "K": 0.15}.get(pos, 0.33)
        b = -0.16 if pos == "DEF" else 0.18
        c = {"RB": -0.38, "WR": 0.32, "TE": 0.32}.get(pos, 0.0)
        z = (
            a * offense
            + b * game
            + c * shock("touch" + team, n)
            + np.sqrt(1 - a * a - b * b - c * c) * shock("player" + i, n)
        )
        error = np.interp(ndtr(z), np.linspace(0.001, 0.999, len(curve)), curve)
        pts = np.maximum(-4 if pos == "DEF" else -2, target * v + error * np.sqrt(v))
        matrix[:, j] = np.rint(100 * pts)
        info[i] = {
            **{k: value for k, value in row.items() if k != "rbWork"},
            "lift": lift * rb["points"],
            "volume": volume,
            "linemen": missing,
            "line": line,
            "prop": adj,
            "weather": float(weather[j]),
            "ppr": float(matrix[:, j].mean() / 100),
        }
    return matrix, ranking, info


def apply_live(pts, ids, live):
    for j, i in enumerate(ids):
        g = live.get(i)
        if not g:
            continue
        left = g["remaining"]
        col = pts[:, j]
        mu = float(col.mean())
        # Time-scaled remainder keeps roughly proportional variance.
        residual = mu * left + (col - mu) * np.sqrt(left)
        col[:] = np.rint(g["points"] * 100 + np.maximum(-200 * left, residual))
