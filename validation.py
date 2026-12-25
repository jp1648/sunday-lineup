import numpy as np
import pandas as pd

from data import C, D, ppr_rules, read
from lineup import points


def audit(y):
    meta = read(str(y))[0]
    rules = meta["scoring_settings"]
    rows = []
    for w in range(1, C["week"] if y == C["season"] else 18):
        stats = read(f"{y}-{w}-stats")[0]
        matches = read(f"{y}-{w}-match")
        assert len(matches) == meta["total_rosters"]
        for r in matches:

            def cents(n):
                return round(n * 100)

            scored = [cents(points(stats.get(i, {}), rules)) for i in r["starters"]]
            total = sum(scored)
            actual = cents(r["points"])
            if total != actual:
                print(
                    y,
                    w,
                    r["roster_id"],
                    total,
                    actual,
                    [
                        (i, v, a)
                        for i, v, a in zip(r["starters"], scored, r["starters_points"])
                        if v != cents(a)
                    ],
                )
            rows.append((y, w, r["roster_id"], total, actual))
    return pd.DataFrame(rows, columns=["year", "week", "team", "computed", "actual"])


def synthetic():
    """Fixed snake draft by position using only Week 1 forecasts, then round robin."""
    from model import P, best, projection

    y = 2024
    rules = ppr_rules()
    draft = read("2024-1-projections")[0]
    teams = [{"roster_id": j + 1, "players": []} for j in range(10)]
    rng = np.random.default_rng(C["seed"])
    for pos, count in zip(["QB", "RB", "WR", "TE", "K", "DEF"], [2, 4, 5, 2, 1, 1]):
        pool = sorted(
            (i for i in draft if i in P and P[i][0] == pos),
            key=lambda i: -projection(i, draft[i], rules),
        )
        order = rng.permutation(10)
        for r in range(count):
            for j in order:
                teams[j]["players"].append(pool.pop(0))
            order = order[::-1]
    order = list(range(10))
    for w in range(1, 15):
        x = read(f"{y}-{w}-projections")[0]
        a = read(f"{y}-{w}-stats")[0]
        for j in range(5):
            for t in (teams[order[j]], teams[order[-1 - j]]):
                t["matchup_id"] = j + 1
                m = np.array(
                    [
                        projection(i, x[i], rules) if i in x else -np.inf
                        for i in t["players"]
                    ]
                )
                ix = best(m[None, :], np.array([P[i][0] for i in t["players"]]))[0]
                t["starters"] = list(np.array(t["players"])[ix])
                t["points"] = round(
                    sum(points(a.get(i, {}), rules) for i in t["starters"]), 2
                )
        yield w, teams, rules
        order = [0, order[-1]] + order[1:-1]


def actual(y, stop):
    rules = ppr_rules()
    for w in range(1, stop):
        teams = sorted(read(f"{y}-{w}-match"), key=lambda r: r["roster_id"])
        stats = read(f"{y}-{w}-stats")[0]
        for row in teams:
            row["points"] = (
                sum(
                    round(100 * points(stats.get(i, {}), rules))
                    for i in row["starters"]
                )
                / 100
            )
        yield w, teams, rules


def efficiency(y):
    from model import Week

    ratios = [
        Week(y, w, t, r).experience(t) for w, t, r in actual(y, C["playoff_start"])
    ]
    return (np.sum(ratios, axis=0) + 3 * 0.95) / (len(ratios) + 3)


def backtest(y, proxy=False, engine="benchmark"):
    from scipy.special import ndtr

    from model import Week

    rng = np.random.default_rng(C["seed"] + y)
    out = []
    for w, t, r in synthetic() if proxy else actual(y, 18):
        if w == 1:
            pf = np.zeros(len(t))
            skill = np.full(len(t), 3 * 0.95)
        model = Week(y, w, t, r)
        n = 3000
        bias = rng.standard_normal((n, len(model.ids)))
        if engine == "events":
            from events import team_draw

            score, _ = team_draw(model, y, w, rng, n, skill / (w + 2), bias)
        else:
            score, _ = model.draw(rng, n, skill / (w + 2), bias)
        for pair in {x["matchup_id"] for x in t} - {None}:
            i, j = [i for i, x in enumerate(t) if x["matchup_id"] == pair]
            target = 0.5 + 0.5 * np.sign(t[i]["points"] - t[j]["points"])
            pred = np.mean(
                (score[:, i] > score[:, j]) + 0.5 * (score[:, i] == score[:, j])
            )
            out.append(
                [
                    y,
                    proxy,
                    w,
                    i + 1,
                    j + 1,
                    target,
                    pred,
                    0.5,
                    ndtr((pf[i] - pf[j]) / (w + 2) / 35),
                ]
            )
        if w <= 14:
            pf += np.array([x["points"] for x in t])
        skill += model.experience(t)
    return pd.DataFrame(
        out,
        columns=["year", "proxy", "week", "a", "b", "outcome", "model", "coin", "pf"],
    )


def validate():
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(D / "plot-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    years = [2025, 2026]
    proxy = not (D / "2024.csv").exists()
    if not proxy:
        years.append(2024)
    a = pd.concat([audit(y) for y in years])
    a.to_csv(D / "audit.csv", index=False)
    if not (a.computed == a.actual).all():
        raise ValueError("Scoring audit failed")
    b = pd.concat([backtest(2024, proxy), backtest(2025)])
    challenger = pd.concat(
        [backtest(2024, proxy, "events"), backtest(2025, False, "events")]
    )
    assert b[["year", "week", "a", "b", "outcome"]].equals(
        challenger[["year", "week", "a", "b", "outcome"]]
    )
    b["events"] = challenger.model.values
    b.to_csv(D / "backtest.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    rows = []
    for ax, (y, g) in zip(axes, b.groupby("year")):
        ax.plot([0, 1], [0, 1], "--", color="#b3bac1")
        for key, color in zip(
            ["model", "events", "coin", "pf"],
            ["#096b72", "#2674c2", "#b64524", "#6349a5"],
        ):
            p = g[key].clip(0.0001, 0.9999)
            z = g.outcome
            rows.append(
                [
                    y,
                    len(z),
                    key,
                    ((p - z) ** 2).mean(),
                    -(z * np.log(p) + (1 - z) * np.log1p(-p)).mean(),
                ]
            )
            bins = g.groupby(pd.cut(p, np.arange(0, 1.01, 0.2)), observed=True)
            ax.plot(bins[key].mean(), bins.outcome.mean(), "o-", color=color, label=key)
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="Predicted win probability",
            ylabel="Observed win rate",
            title=f"{y}   "
            + ("Synthetic rosters" if g.proxy.any() else "League matchups"),
        )
        ax.legend()
    fig.savefig(D / "calibration.png", dpi=165)
    m = pd.DataFrame(rows, columns=["season", "games", "method", "brier", "log_loss"])
    m.to_csv(D / "metrics.csv", index=False)
    print(m.to_string(index=False))


if __name__ == "__main__":
    validate()
