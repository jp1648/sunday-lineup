"""2024-to-2025 exploratory workload features. 2026 is intentionally excluded."""

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from data import D, read

FIELDS = [
    "rush_att",
    "rec_tgt",
    "rec",
    "rec_rz_tgt",
    "rec_air_yd",
    "rush_yd",
    "rec_yd",
    "rush_td",
    "rec_td",
    "pts_ppr",
]


def features():
    baseline = pd.read_csv(D / "context-replay.csv", dtype={"player": str})
    baseline = baseline[
        (baseline.engine == "benchmark")
        & baseline.season.isin([2024, 2025])
        & baseline.pos.isin(["RB", "WR", "TE"])
    ]
    lookup = {(r.season, r.week, r.player): r for r in baseline.itertuples()}
    history = defaultdict(list)
    out = []
    for year in range(2023, 2026):
        for week in range(1, 18):
            stats = read(f"{year}-{week}-stats")[0]
            forecasts = read(f"{year}-{week}-projections")[0] if year >= 2024 else {}
            for pid, p in forecasts.items():
                row = lookup.get((year, week, pid))
                if row is None:
                    continue
                h = history[pid][-5:]
                values = []
                for count in [1, 3, 5]:
                    subset = h[-count:]
                    values.extend(
                        np.mean(subset, axis=0).tolist()
                        if subset
                        else [0.0] * (len(FIELDS) + 1)
                    )
                values += [len(h)] + [float(p.get(k, 0) or 0) for k in FIELDS[:-1]]
                out.append(
                    [
                        year,
                        week,
                        pid,
                        row.pos,
                        row.actual,
                        row.mean,
                        row.sleeper,
                        *values,
                    ]
                )
            for pid, s in stats.items():
                if s.get("gp"):
                    vals = [float(s.get(k, 0) or 0) for k in FIELDS]
                    vals += [
                        float(s.get("off_snp", 0) or 0)
                        / max(1, float(s.get("tm_off_snp", 0) or 0))
                    ]
                    history[pid].append(vals)
    cols = (
        ["season", "week", "id", "pos", "actual", "current", "sleeper"]
        + [f"h{n}_{k}" for n in [1, 3, 5] for k in FIELDS + ["snap"]]
        + ["games"]
        + [f"p_{k}" for k in FIELDS[:-1]]
    )
    return pd.DataFrame(out, columns=cols)


def solve(X, y, alpha, kind):
    # Pseudo-Huber objective approximates a robust conditional median.
    n = len(y)

    def loss(beta):
        v = X @ beta - y
        if kind == "median":
            r = np.sqrt(v * v + 0.25)
            return (r - 0.5).mean() + alpha * np.dot(beta[1:], beta[1:]), X.T @ (
                v / r
            ) / n + np.r_[0, 2 * alpha * beta[1:]]
        return 0.5 * np.mean(v * v) + alpha * np.dot(
            beta[1:], beta[1:]
        ), X.T @ v / n + np.r_[0, 2 * alpha * beta[1:]]

    return minimize(
        loss,
        np.zeros(X.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400},
    ).x


def develop():
    d = features()
    print("shape", d.groupby(["season", "pos"]).size().to_dict(), flush=True)
    for pos, g in d.groupby("pos"):
        tr = g.season == 2024
        te = g.season == 2025
        for base in ["current", "sleeper"]:
            Y = (g.actual - g[base]).to_numpy()
            sets = {
                "projection": [c for c in g if c.startswith("p_")],
                "history": [c for c in g if c.startswith("h") or c == "games"],
                "both": [c for c in g if c.startswith(("p_", "h")) or c == "games"],
            }
            print(
                pos,
                base,
                "base MAE",
                round(np.abs(Y[te]).mean(), 4),
                "RMSE",
                round(np.sqrt((Y[te] ** 2).mean()), 4),
                flush=True,
            )
            for label, columns in sets.items():
                X = g[columns].to_numpy(float)
                avg = X[tr].mean(0)
                sd = np.maximum(0.01, X[tr].std(0))
                X = np.column_stack([np.ones(len(g)), np.clip((X - avg) / sd, -8, 8)])
                for kind in ["mean", "median"]:
                    for alpha in [0.01, 0.1, 1]:
                        weights = solve(X[tr], Y[tr], alpha, kind)
                        residual = Y[te] - X[te] @ weights
                        print(
                            label,
                            kind,
                            alpha,
                            round(abs(residual).mean(), 4),
                            round(np.sqrt((residual**2).mean()), 4),
                            flush=True,
                        )


if __name__ == "__main__":
    develop()
