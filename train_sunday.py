"""Walk-forward independent forecasts. Only compare() opens projection files."""

import json, os
from collections import defaultdict
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from data import C, D, read, ppr_rules
from lineup import points

Y, W = C["season"], C["week"]
POS = ("QB", "RB", "TE", "WR", "K", "DEF")
TEAM = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX"}
RULES = ppr_rules()


def code(t):
    return TEAM.get(t, t)


def local_games():
    ids = (
        pd.read_csv(D / "ids.csv", dtype=str, usecols=["gsis_id", "sleeper_id"])
        .dropna()
        .drop_duplicates()
    )
    ids = ids[~ids.gsis_id.duplicated(False) & ~ids.sleeper_id.duplicated(False)]
    seed = D / "player-games.parquet"
    cloud = os.getenv("CLOUD_TRAINING") == "1"
    with (duckdb.connect() if cloud else duckdb.connect(os.environ["NFL_DB"], read_only=True)) as db:
        if cloud:
            db.read_parquet(str(seed)).create_view("player_game")
        query = """select season,week,player_id,team,opponent_team,position,
        carries,targets,receptions,attempts,rushing_yards,receiving_yards,
        passing_yards,sacks_suffered,def_qb_hits from {} where season_type='REG' and season>=2023 and season*100+week<?"""
        df = db.execute(query.format("player_game"), [100 * Y + W]).df()
        if (D / "current.parquet").exists():
            add = db.execute(
                query.format("read_parquet(?)"),
                [str(D / "current.parquet"), 100 * Y + W],
            ).df()
            df = pd.concat([df, add]).drop_duplicates(
                ["season", "week", "player_id", "team"], keep="last"
            )
    df = df.merge(ids, left_on="player_id", right_on="gsis_id", how="left")
    return df.fillna(
        {
            "carries": 0,
            "targets": 0,
            "receptions": 0,
            "attempts": 0,
            "rushing_yards": 0,
            "receiving_yards": 0,
            "passing_yards": 0,
            "sacks_suffered": 0,
            "def_qb_hits": 0,
        }
    )


def design(history, market, off, front, allowed):
    h = np.array(history[-5:]) if history else np.zeros((1, 9))
    return np.r_[
        h.mean(0),
        h[-2:].mean(0),
        h[-1],
        min(len(history), 5),
        market,
        off,
        front,
        allowed,
    ]


def fit(rows, x):
    # Multi-output ridge. Fit before appending the target week's labels.
    X, y = map(np.asarray, zip(*rows))
    avg = X.mean(0)
    sd = X.std(0).clip(0.01)
    a = (X - avg) / sd
    b = np.linalg.solve(a.T @ a + 90 * np.eye(a.shape[1]), a.T @ (y - y.mean(0)))
    return (np.asarray(x) - avg) / sd @ b + y.mean(0)


def build():
    df = local_games()
    players = read("players")[0]
    games = pd.read_csv(D / "lines.csv", low_memory=False)
    games = games[games.game_type == "REG"]
    weekly = {(y, w): f for (y, w), f in df.groupby(["season", "week"])}
    train = defaultdict(list)
    errors = defaultdict(list)
    lifts = []
    results = []
    current = {}
    # Position-specific error distributions, fitted on forecasts made before each game.
    prior = {}
    for y in range(2023, Y + 1):
        hist = defaultdict(list)
        team_hist = defaultdict(list)
        against = defaultdict(list)
        defense = defaultdict(list)
        team_rb = defaultdict(list)
        snaps = defaultdict(list)
        for w in range(1, (W if y == Y else 17) + 1):
            future = (y, w) == (Y, W)
            slate = {}
            for g in games[(games.season == y) & (games.week == w)].itertuples():
                for t, o, sign in [
                    (g.home_team, g.away_team, 1),
                    (g.away_team, g.home_team, -1),
                ]:
                    slate[t] = (
                        o,
                        float(
                            np.nan_to_num(
                                (g.total_line + sign * g.spread_line) / 2, nan=22
                            )
                        ),
                        sign,
                    )
            rows = {}
            actual = {}
            by = defaultdict(list)
            if future:
                for i, (pos, t, _, _) in players.items():
                    if pos in POS and code(t) in slate:
                        rows[i] = (pos, code(t))
            else:
                native = read(f"{y}-{w}-stats")[0]
                f = weekly[y, w]
                dbrows = {
                    r.sleeper_id: r for r in f.itertuples() if pd.notna(r.sleeper_id)
                }
                for i, v in native.items():
                    if not v.get("gp"):
                        continue
                    r = dbrows.get(i)
                    if r is not None and r.position in POS:
                        rows[i] = (r.position, r.team)
                    elif i in players and players[i][0] == "DEF":
                        rows[i] = ("DEF", code(i))
                    else:
                        continue
                    if rows[i][1] not in slate:
                        del rows[i]
                        continue
                    actual[i] = round(points(v, RULES), 2)
            contexts = {}
            for i, (pos, t) in rows.items():
                o, total, home = slate[t]

                def avg(a):
                    return np.mean([[4.3, 0.065, 0.14, 32, 25]] * 4 + a[-6:], axis=0)

                off = avg(team_hist[t])
                front = avg(against[o])
                allowed = np.mean([0.0] * 5 + defense[pos, o][-6:])
                # For DST use opponent's blocking and own defensive pressure.
                if pos == "DEF":
                    off, front = avg(team_hist[o]), avg(against[t])
                    total = 44 - slate[o][1]
                old = prior.get(i, [])
                inputs = (
                    old[-max(0, 5 - len(hist[i])) :] + hist[i]
                    if len(hist[i]) < 5
                    else hist[i]
                )
                by[pos].append(
                    (
                        i,
                        design(
                            inputs,
                            [total, home, len(hist[i]) == 0, len(hist[i]) < 3],
                            off,
                            front,
                            allowed,
                        ),
                    )
                )
                contexts[i] = (off, front)
            pending = []
            new_lifts = []
            for pos, batch in by.items():
                ids, x = zip(*batch)
                if len(train[pos]) < 80:
                    preds = np.zeros((len(ids), 8))
                else:
                    preds = fit(train[pos], x)
                bias = float(
                    np.sum(errors[pos][-300:]) / (120 + len(errors[pos][-300:]))
                )
                for i, pred in zip(ids, preds):
                    t = rows[i][1]
                    if y < 2024:
                        continue
                    mu = float(np.clip(pred[0] + bias, -3 if pos == "DEF" else 0, 40))
                    rb = team_rb[t][-3:]
                    shares = defaultdict(float)
                    for game in rb:
                        for k, v in game.items():
                            shares[k] += v / len(rb)
                    leader = max(shares, key=shares.get, default=None)
                    lead = shares.get(leader, 0)
                    if future:
                        off, front = contexts[i]
                        current[i] = dict(
                            mean=mu,
                            carries=max(0, float(pred[1])),
                            targets=max(0, float(pred[2])),
                            passAtt=max(0, float(pred[3])),
                            games=len(hist[i]),
                            bias=bias,
                            receptions=max(0, float(pred[4])),
                            rushing_yards=max(0, float(pred[5])),
                            receiving_yards=max(0, float(pred[6])),
                            passing_yards=max(0, float(pred[7])),
                            ypc=off[0],
                            allowed=front[0],
                            sacks=off[1],
                            pressure=front[2],
                            rbWork=dict(shares) if pos == "RB" else {},
                        )
                    else:
                        pending.append((pos, actual[i] - mu))
                        results.append((y, w, i, pos, mu, actual[i], len(hist[i])))
                        if (
                            pos == "RB"
                            and len(rb) == 3
                            and lead >= 9
                            and leader not in rows
                            and i != leader
                        ):
                            backups = [k for k in shares if rows.get(k) == ("RB", t)]
                            if (
                                backups
                                and max(backups, key=shares.get) == i
                                and shares[i] >= 1
                            ):
                                new_lifts.append(
                                    (
                                        actual[i] - mu,
                                        dbrows[i].carries - max(0, pred[1]),
                                        lead,
                                    )
                                )
            if future:
                break
            for pos, err in pending:
                errors[pos].append(err)
            lifts.extend(new_lifts)
            scores = defaultdict(float)
            carries = defaultdict(dict)
            for pos, batch in by.items():
                for i, x in batch:
                    v = native[i]
                    r = dbrows.get(i)
                    t = rows[i][1]
                    a = [actual[i], 0, 0, 0, 0, 0, 0, 0, 0]
                    if pos != "DEF":
                        a = [
                            actual[i],
                            r.carries,
                            r.targets,
                            r.attempts,
                            r.receptions,
                            r.rushing_yards,
                            r.receiving_yards,
                            r.passing_yards,
                            v.get("off_snp", 0) / max(1, v.get("tm_off_snp", 0)),
                        ]
                    train[pos].append((x, a[:8]))
                    hist[i].append(a)
                    scores[pos, t] += a[0]
                    if pos == "RB":
                        carries[t][i] = float(a[1] + a[2])
            for i, v in native.items():
                if v.get("tm_off_snp"):
                    snaps[i].append((w, v.get("off_snp", 0) / v["tm_off_snp"]))
            totals = f.groupby("team")[
                [
                    "carries",
                    "rushing_yards",
                    "attempts",
                    "sacks_suffered",
                    "def_qb_hits",
                ]
            ].sum()
            for t in totals.index:
                if t not in slate:
                    continue
                o = slate[t][0]
                if o not in totals.index:
                    continue
                z = totals.loc[t]
                drop = max(1, z.attempts + z.sacks_suffered)
                line = [
                    z.rushing_yards / max(1, z.carries),
                    z.sacks_suffered / drop,
                    totals.loc[o].def_qb_hits / drop,
                    z.attempts,
                    z.carries,
                ]
                team_hist[t].append(line)
                against[o].append(line)
                team_rb[t].append(carries[t])
                for pos in POS:
                    if (pos, t) in scores:
                        defense[pos, o].append(scores[pos, t])
        prior = hist
    replay = pd.DataFrame(
        results, columns=["season", "week", "id", "pos", "forecast", "actual", "games"]
    )
    # Shrink promotion effects toward zero, robust to a single huge TD game.
    lift = np.array(lifts)
    if len(lift) < 10:
        raise RuntimeError("Insufficient replacement history")
    rb = dict(
        n=len(lift),
        points=float(np.clip(lift[:, 0], -12, 24).sum() / (len(lift) + 10)),
        carries=float(np.clip(lift[:, 1], -10, 22).sum() / (len(lift) + 10)),
        lost=float(lift[:, 2].mean()),
    )
    curves = error_curves(replay)
    return dict(
        season=Y,
        week=W,
        players=current,
        curves=curves,
        rb=rb,
        snaps={
            i: float(np.mean([s for _, s in v[-3:]]))
            for i, v in snaps.items()
            if v and v[-1][0] >= W - 3
        },
    ), replay


def error_curves(replay):
    curves = {}
    for pos, g in replay.groupby("pos"):
        curves[pos] = []
        for low, high in [(-10, 5), (5, 10), (10, 15), (15, 20), (20, 50)]:
            h = g[g.forecast.between(low, high, inclusive="left")]
            if len(h) < 75:
                h = g
            e = h.actual - h.forecast
            curves[pos].append(
                np.quantile(e - e.mean(), np.linspace(0.001, 0.999, 501))
                .round(4)
                .tolist()
            )
    return curves


def replay_draws(mu, pos, curves, rng):
    curve = curves[pos][int(np.searchsorted([5, 10, 15, 20], mu, side="right"))]
    # Uniform draws have the same marginal distribution as Phi of a normal.
    z = np.clip((rng.random(C["simulations"]) - 0.001) * 500 / 0.998, 0, 500)
    index = z.astype(int)
    offsets = np.asarray(curve)
    err = offsets[index] + (offsets[np.minimum(500, index + 1)] - offsets[index]) * (
        z - index
    )
    points = np.rint(np.maximum(-4 if pos == "DEF" else -2, mu + err) * 100) / 100
    lo, hi = np.quantile(points, [0.1, 0.9])
    return points.mean(), lo, hi, (points >= 10).mean()


def compare(replay):
    from model import projection, P

    records = []
    for (y, w), df in replay.groupby(["season", "week"]):
        path = D / f"{y}-{w}-match.csv"
        if not path.exists():
            continue
        roster = {i for t in read(path.stem) for i in (t["players"] or [])}
        curves = error_curves(
            replay[(replay.season < y) | ((replay.season == y) & (replay.week < w))]
        )
        rng = np.random.default_rng([C["seed"], int(y), int(w)])
        baseline = read(f"{y}-{w}-projections")[0]
        for r in df.itertuples():
            v = baseline.get(r.id, {})
            if r.id in roster and r.id in P and v.get("gp"):
                mean, lo, hi, ten = replay_draws(r.forecast, r.pos, curves, rng)
                records.append(
                    [
                        y,
                        w,
                        r.id,
                        r.pos,
                        r.actual,
                        mean,
                        projection(r.id, v, RULES),
                        r.forecast,
                        lo,
                        hi,
                        ten,
                    ]
                )
    out = pd.DataFrame(
        records,
        columns=[
            "season",
            "week",
            "id",
            "pos",
            "actual",
            "independent",
            "sleeper",
            "raw",
            "low",
            "high",
            "ten",
        ],
    )
    out.to_csv(D / "independent-backtest.csv", index=False)

    def metrics(g):
        return dict(
            n=len(g),
            coverage=float(g.actual.between(g.low, g.high).mean()),
            brier=float(((g.ten - (g.actual >= 10)) ** 2).mean()),
            **{
                k: round(float((g[k] - g.actual).abs().mean()), 3)
                for k in ["independent", "sleeper"]
            },
        )

    return {
        str(k): metrics(v)
        for k, v in [("all", out), *out.groupby("season"), *out.groupby("pos")]
    }


def refresh_model():
    artifact, replay = build()
    replay.to_csv(D / "independent-walk.csv", index=False)
    artifact["metrics"] = compare(replay)
    print(artifact["metrics"], artifact["rb"])

    path = D / "independent.json"
    path.with_suffix(".tmp").write_text(json.dumps(artifact, allow_nan=False))
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    refresh_model()
