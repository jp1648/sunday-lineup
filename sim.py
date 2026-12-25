"""Vectorized continuation of this league's posted playoff bracket."""

import numpy as np
import pandas as pd

from data import C, D, ppr_rules, read
from model import Week
from validation import efficiency, validate


def standings(meta):
    def key(i):
        t = meta["teams"][str(i)]["settings"]
        return (
            2 * t["wins"] + t["ties"],
            100 * t["fpts"] + t["fpts_decimal"],
            100 * t["fpts_against"] + t["fpts_against_decimal"],
        )

    ids = list(range(1, len(meta["teams"]) + 1))
    if len(set(map(key, ids))) != len(ids):
        raise ValueError("Unresolved exact standings tie, supply official seeding")
    order = sorted(ids, key=key, reverse=True)
    return np.array([order.index(i) + 1 for i in ids])


def resolve(scores, a, b, seeds):
    row = np.arange(len(scores))
    x, y = scores[row, a], scores[row, b]
    win = (x > y) | ((x == y) & (seeds[a] < seeds[b]))
    return np.where(win, a, b), np.where(win, b, a)


def bracket(meta, scores, seeds):
    n, k = scores[0].shape
    results = np.full((n, k, 2), np.nan)
    row = np.arange(n)
    title = np.zeros((n, k))
    for name in ["winners_bracket", "losers_bracket"]:
        outcomes = {}
        for game in sorted(meta[name], key=lambda g: g["m"]):
            if game["r"] == 1:
                outcomes[game["m"]] = {z: game[z] - 1 for z in ("w", "l")}
                continue

            def team(side, game=game, outcomes=outcomes):
                if game.get(side):
                    return game[side] - 1
                label, match = next(iter(game[side + "_from"].items()))
                return outcomes[match][label]

            a, b = team("t1"), team("t2")
            week = game["r"] - 2
            winner, loser = resolve(scores[week], a, b, seeds)
            results[row, winner, week] = 1
            results[row, loser, week] = 0
            outcomes[game["m"]] = {"w": winner, "l": loser}
            if name == "winners_bracket" and game.get("p") == 1:
                title[row, winner] = 1
    assert (title.sum(1) == 1).all()
    return results, title


def run(meta, eff, n, weight=None, perfect=False, engine="benchmark", **params):
    y = C["season"]
    seeds = standings(meta)
    teams = [meta["teams"][str(j + 1)] for j in range(len(seeds))]
    models = [Week(y, w, teams, ppr_rules(), True, weight) for w in (16, 17)]
    assert models[0].ids == models[1].ids
    rng = np.random.default_rng(C["seed"])
    if perfect:
        eff = np.ones_like(eff)
    totals = []
    for offset in range(0, n, 2000):
        batch = min(2000, n - offset)
        bias = rng.standard_normal((batch, len(models[0].ids)))
        if engine == "events":
            from events import team_draw

            s1, inj = team_draw(models[0], y, 16, rng, batch, eff, bias, weight=weight)
            s2, _ = team_draw(
                models[1], y, 17, rng, batch, eff, bias, injured=inj, weight=weight
            )
        else:
            s1, inj = models[0].draw(rng, batch, eff, bias, **params)
            s2, _ = models[1].draw(rng, batch, eff, bias, injured=inj, **params)
        totals.append(np.stack([s1, s2]))
    games, champ = bracket(meta, np.concatenate(totals, axis=1), seeds)
    frame = pd.DataFrame(
        {"roster": range(1, len(teams) + 1), "seed": seeds, "efficiency": eff}
    )

    def add(key, v):
        frame[key] = v.mean(0)
        frame[key + "_se"] = v.std(0, ddof=1) / np.sqrt(n)

    def fixed(key, v):
        frame[key] = v
        frame[key + "_se"] = 0.0

    fixed("playoff", (seeds <= C["playoff_teams"]).astype(float))
    for s in range(1, len(teams) + 1):
        fixed("seed_" + str(s), (seeds == s).astype(float))
    add("title", champ)
    wins = np.array([t["settings"]["wins"] for t in teams])
    fixed("regular_wins", wins)
    add("remaining_wins", np.nansum(games, axis=2))
    for ix, w in enumerate((16, 17)):
        v = games[:, :, ix]
        keep = np.isfinite(v[0])
        assert (np.isfinite(v) == keep).all()
        m, se = np.full(len(teams), np.nan), np.full(len(teams), np.nan)
        m[keep] = v[:, keep].mean(0)
        se[keep] = v[:, keep].std(0, ddof=1) / np.sqrt(n)
        frame[f"w{w}"] = m
        frame[f"w{w}_se"] = se
    return frame


def main():
    meta = read(str(C["season"]))[0]
    assert (
        meta["total_rosters"] == C["teams"]
        and meta["roster_positions"] == C["slots"] + ["BN"] * C["bench"]
    )
    assert meta["settings"]["last_scored_leg"] == 15 and C["week"] == 16
    assert (
        meta["settings"]["playoff_teams"] == 6
        and meta["settings"]["playoff_week_start"] == 15
    )
    validate()
    eff = efficiency(C["season"])
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--events", action="store_true")
    if parser.parse_args().events:
        event = run(meta, eff, C["simulations"], engine="events")
        event.to_csv(D / "teams_events.csv", index=False)
        return
    base = run(meta, eff, C["simulations"])
    base.to_csv(D / "teams.csv", index=False)
    print(
        base[["roster", "seed", "w16", "w17", "title", "title_se"]].to_string(
            index=False
        ),
        flush=True,
    )
    pairs = []
    ref = run(meta, eff, 6000)
    for name, args in [
        ("no market", {"weight": 0}),
        ("no copula", {"corr": 0}),
        ("no hazard", {"hazard": 0}),
        ("perfect managers", {"perfect": True}),
        ("no persistence", {"persistent": 0}),
        ("half tag risk", {"availability": 0.5}),
        ("20% wider errors", {"scale": 1.2}),
    ]:
        alternative = run(meta, eff, 6000, **args)
        for i, row in alternative.iterrows():
            pairs.append(
                [name, i + 1, row.playoff - ref.playoff[i], row.title - ref.title[i]]
            )
    df = pd.DataFrame(
        pairs, columns=["scenario", "roster", "playoff_delta", "title_delta"]
    )
    df.to_csv(D / "sensitivity.csv", index=False)
    print(
        df[df.roster == meta["mine"]].sort_values(
            "title_delta", key=abs, ascending=False
        )
    )


if __name__ == "__main__":
    main()
