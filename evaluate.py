"""Player-level retrospective forecasts. Evaluate the same active sample for all engines."""

import numpy as np
import pandas as pd

from data import C, D, ppr_rules, read
from events import projections, simulate
from lineup import points
from model import H, P, Week, market, projection

SETTINGS = {
    **C["adjustments"],
    "market_weight": C["market_weight"],
    "hazard": C["hazard"],
}


def forecasts(y, w, n=1500):
    x = projections(y, w)
    rules = ppr_rules()
    actual = read(f"{y}-{w}-stats")[0]
    slate = market(y, w)
    ids = sorted(
        i
        for i in x
        if i in P
        and P[i][0] in C["shape"]
        and projection(i, x[i], rules) >= 4
        and actual.get(i, {}).get("gp")
        and (H.get((y, w, i)) in slate or P[i][0] == "DEF" and i in slate)
    )
    m = Week(y, w, [{"players": ids}], rules)
    seed = C["seed"] + y * 100 + w
    rng = np.random.default_rng(seed)
    _, _, res, event, fraction = m.draw(
        rng, n, [1], rng.standard_normal((n, len(ids))), raw=True
    )
    old = np.maximum(m.means + res, np.where(m.pos == "DEF", -4, -2)) * np.where(
        (event < C["hazard"]) & (m.pos != "DEF"), fraction, 1.0
    )
    new, _ = simulate(m, y, w, np.ones_like(old), {}, SETTINGS, seed)
    rows = []
    for j, i in enumerate(m.ids):
        real = round(points(actual[i], rules), 2)
        for kind, values in [("benchmark", old[:, j]), ("events", new[:, j] / 100)]:
            mu = values.mean()
            lo, hi = np.percentile(values, [10, 90])
            crps = np.abs(values - real).mean() - np.dot(
                np.sort(values), 2 * np.arange(n) - n + 1
            ) / (n * n)
            rows.append(
                {
                    "season": y,
                    "week": w,
                    "player": i,
                    "pos": P[i][0],
                    "engine": kind,
                    "actual": real,
                    "mean": mu,
                    "low": lo,
                    "high": hi,
                    "covered": int(lo <= real <= hi),
                    "width": hi - lo,
                    "within": int(abs(real - mu) <= 5),
                    "mae": abs(mu - real),
                    "crps": crps,
                    "sleeper": projection(i, x[i], rules),
                    "sleeper_mae": abs(projection(i, x[i], rules) - real),
                    "p10": (values >= 10).mean(),
                    "p15": (values >= 15).mean(),
                    "p20": (values >= 20).mean(),
                    "brier": ((values >= 10).mean() - (real >= 10)) ** 2,
                }
            )
    return rows


def report(df):
    from reliability import calibration

    calibration(df)
    df["band"] = pd.cut(
        df["mean"],
        [-np.inf, 8, 12, 16, 20, np.inf],
        labels=["<8", "8–12", "12–16", "16–20", "20+"],
        right=False,
    )
    df.to_csv(D / "player_replay.csv", index=False)
    rows = []
    for (y, engine, w), part in df.groupby(["season", "engine", "week"]):
        for pos in [("RB", "WR", "TE"), ("QB",), ("K",), ("DEF",)]:
            g = part[part.pos.isin(pos)]
            i, j = np.triu_indices(len(g), 1)

            def diff(key, g=g, i=i, j=j):
                return g[key].values[i] - g[key].values[j]

            valid = (np.abs(diff("sleeper")) <= 5) & (diff("actual") != 0)
            for key in ["mean", "sleeper"]:
                sign = np.sign(diff("actual") * diff(key))[valid]
                rows.append([y, engine, key, len(sign), ((sign + 1) / 2).sum()])
    pairs = (
        pd.DataFrame(rows, columns=["season", "engine", "source", "pairs", "correct"])
        .groupby(["season", "engine", "source"])
        .sum()
    )
    pairs["accuracy"] = pairs.correct / pairs.pairs
    pairs.to_csv(D / "start_sit.csv")
    for keys, label in [
        (["season", "engine"], "seasons"),
        (["engine", "pos"], "positions"),
        (["engine", "band"], "bands"),
        (["engine", "pos", "band"], "reliability"),
    ]:
        stats = df.groupby(keys, observed=True).agg(
            n=("actual", "size"),
            mae=("mae", "mean"),
            sleeper_mae=("sleeper_mae", "mean"),
            coverage=("covered", "mean"),
            width=("width", "mean"),
            within=("within", "mean"),
            crps=("crps", "mean"),
            brier=("brier", "mean"),
        )
        stats.to_csv(D / f"player_{label}.csv")
        if label == "seasons":
            print(stats.round(3).to_string())
    cal = []
    for k in [10, 15, 20]:
        for (engine, bin_), g in df.groupby(
            ["engine", pd.cut(df[f"p{k}"], np.linspace(0, 1, 11), include_lowest=True)],
            observed=True,
        ):
            cal.append(
                [
                    engine,
                    k,
                    str(bin_),
                    len(g),
                    g[f"p{k}"].mean(),
                    (g.actual >= k).mean(),
                ]
            )
    pd.DataFrame(
        cal, columns=["engine", "threshold", "bin", "n", "predicted", "observed"]
    ).to_csv(D / "thresholds.csv", index=False)


if __name__ == "__main__":
    data = []
    for y in [2024, 2025, 2026]:
        for w in range(1, 15 if y == 2026 else 18):
            data.extend(forecasts(y, w))
            print(y, w, len(data), flush=True)
    report(pd.DataFrame(data))
