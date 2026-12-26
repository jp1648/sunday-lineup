"""Backtest and export three numerical V2 models on chronological splits."""

import json
import numpy as np
import pandas as pd
from data import C, D, read
from model import P
from v2_positions import FILE, KEY, STATS, COMMON, slate, features
from typical_v2 import fit_model, pinball
from export_v2 import portable
from v2_runtime import evaluate


def archive(year, week):
    rows = []
    ids = {}
    for i, info in P.items():
        if info[0] in ("K", "QB"):
            ids.setdefault((info[0], info[3]), []).append(i)
    for y in range(year - 2, year + 1):
        roster = pd.read_csv(
            D / f"roster_weekly_{y}.csv",
            usecols=[
                "week",
                "team",
                "position",
                "sleeper_id",
                "game_type",
                "full_name",
            ],
            dtype={"sleeper_id": str},
        )
        for w in range(1, week if y == year else 18):
            directory = {i: a[:2] for i, a in P.items() if a[0] == "DEF"}
            ro = roster[
                (roster.week == w)
                & (roster.game_type == "REG")
                & roster.position.isin(["K", "QB"])
            ]
            for a in ro.itertuples():
                i = a.sleeper_id
                if pd.isna(i):
                    matches = ids.get((a.position, a.full_name), [])
                    if len(matches) != 1:
                        continue
                    i = matches[0]
                directory[i] = (a.position, a.team)
            rows.extend(
                slate(
                    y,
                    w,
                    directory,
                    read(f"{y}-{w}-projections")[0],
                    read(f"{y}-{w}-stats")[0],
                )
            )
    return rows


def train(x, year, pos, depth, iterations):
    data = x.loc[x.season < year, KEY + ["actual"] + COMMON + STATS[pos]]
    if data.empty or data.season.max() >= year:
        raise ValueError("Invalid training boundary")
    fit = fit_model(data, depth, iterations)
    model = portable(fit, year, C["week"])
    # Allow negative DST and quarterback scores.
    model["floor"] = -4 if pos == "DEF" else -20
    base = x.sleeper.to_numpy()[:, None]
    native = fit.predict(x[model["features"]], thread_count=4)
    expected = np.maximum(
        np.sort(base + np.sqrt(base + 4) * native, axis=1), model["floor"]
    )
    np.testing.assert_allclose(evaluate(x, model), expected, atol=1e-6, rtol=0)
    return model


def metrics(x):
    # Pair by player-game, resample entire NFL weeks to retain correlated errors.
    delta = abs(x.sleeper - x.actual) - abs(x.v2 - x.actual)
    weeks = delta.groupby(x.week).agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(C["seed"])
    draws = weeks[rng.integers(0, len(weeks), (10000, len(weeks)))].sum(axis=1)
    return dict(
        sleeper_mae_minus_v2_ci95=np.percentile(
            draws[:, 0] / draws[:, 1], [2.5, 97.5]
        ).tolist(),
        n=len(x),
        mae=float(abs(x.v2 - x.actual).mean()),
        sleeper=float(abs(x.sleeper - x.actual).mean()),
        coverage=float(x.actual.between(x.low, x.high).mean()),
        bias=float((x.v2 - x.actual).mean()),
    )


def export():
    y, w = C["season"], C["week"]
    rows = archive(y, w)
    x = features(rows)
    scores = pd.read_csv(D / "player_replay.csv", dtype={"player": str}).rename(
        columns={"player": "id"}
    )
    scores = scores.pivot(index=KEY, columns="engine", values="mean").reset_index()
    models, results = {}, {}
    for pos, z in x.groupby("pos"):
        dev = z[z.season == y - 1].copy()
        test = z[z.season == y].copy()
        losses = {}
        for params in [(2, 10), (3, 25), (3, 60)]:
            candidate = train(z[z.season < y], y - 1, pos, *params)
            losses[params] = pinball(dev.actual, evaluate(dev, candidate)).mean()
        choice = min(losses, key=losses.get)
        model = train(z, y, pos, *choice)
        models[pos] = model
        test[["low", "v2", "high"]] = evaluate(test, model)
        matched = test.merge(scores, on=KEY, validate="one_to_one").dropna(
            subset=["benchmark", "events"]
        )
        results[pos] = dict(
            config=choice,
            all=metrics(test),
            matched=dict(
                **metrics(matched),
                current=float(abs(matched.benchmark - matched.actual).mean()),
                events=float(abs(matched.events - matched.actual).mean()),
            ),
        )
        print(pos, results[pos], flush=True)
        test.to_csv(D / f"v2-{pos}-replay.csv", index=False)
    if set(models) != set(STATS):
        raise ValueError("Incomplete position coverage")
    directory = {i: a[:2] for i, a in P.items() if a[0] in STATS and a[1]}
    history = [
        {k: r[k] for k in KEY + ["actual", "sleeper", "opp"]}
        for r in rows
        if r["season"] == y
    ]
    (D / FILE).write_text(
        json.dumps(
            dict(year=y, week=w, models=models, directory=directory, history=history),
            allow_nan=False,
        )
    )
    (D / "v2-positions-report.json").write_text(
        json.dumps(results, allow_nan=False, indent=2)
    )


if __name__ == "__main__":
    export()
