"""Paired replay and optional median forecasts. Never train on the evaluated season."""

import json

import numpy as np
import pandas as pd

from data import C, D, ppr_rules, read

KEY = ["season", "week", "id", "pos"]


def frames():
    a = pd.read_csv(D / "independent-backtest.csv", dtype={"id": str})
    b = pd.read_csv(D / "context-replay.csv", dtype={"player": str}).rename(
        columns={"player": "id"}
    )
    return a, {key: b[b.engine == key].copy() for key in ("benchmark", "events")}


def join(a, b):
    g = a.merge(b, on=KEY, suffixes=("", "_other"), validate="one_to_one")
    for name in ("actual", "sleeper"):
        if name + "_other" in g and not np.allclose(
            g[name], g[name + "_other"], atol=0.001
        ):
            raise ValueError("Unequal " + name + " on matched rows")
    return g


def paired(g, old, new):
    actual = g.actual.to_numpy()
    a = np.asarray(old) - actual
    b = np.asarray(new) - actual
    blocks = (
        pd.DataFrame({"week": g.week, "old": abs(a), "new": abs(b), "n": 1})
        .groupby("week")
        .sum()
        .values
    )
    draws = np.random.default_rng(42).integers(0, len(blocks), (10000, len(blocks)))
    o, p, _n = blocks[draws].sum(axis=1).T
    return {
        "n": len(g),
        "mae0": abs(a).mean(),
        "mae": abs(b).mean(),
        "change": 100 * (1 - abs(b).mean() / abs(a).mean()),
        "ci": np.percentile(100 * (1 - p / o), [2.5, 97.5]).round(2).tolist(),
        "rmse0": np.sqrt(np.mean(a * a)),
        "rmse": np.sqrt(np.mean(b * b)),
        "within5": np.mean(abs(b) <= 5),
        "before5": np.mean(abs(a) <= 5),
    }


def calibrate(train, base, shrink=100):
    # Smooth position medians toward the global forecast error.
    err = train.actual - base
    center = err.median()
    return {
        pos: float((len(x) * x.median() + shrink * center) / (len(x) + shrink))
        for pos, x in err.groupby(train.pos)
    }


def develop():
    _a, groups = frames()
    walk = pd.read_csv(D / "independent-walk.csv", dtype={"id": str})
    both = join(groups["benchmark"], walk)
    for key, g in [*groups.items(), ("combined", both)]:
        g = g[g.season < 2026]
        t = g.season == 2024
        result = []
        for w in [0, 0.25, 0.5, 0.75, 1]:
            for blend in [0, 0.1, 0.2, 0.3, 0.5] if key == "combined" else [0]:
                base = (1 - w) * g["mean"] + w * g.sleeper
                if blend:
                    base = (1 - blend) * base + blend * g.forecast
                offsets = calibrate(g[t], base[t])
                delta = g[~t].pos.map(offsets)
                for scale in (0, 0.5, 1):
                    v = base[~t] + scale * delta
                    result.append(
                        (round((v - g.actual[~t]).abs().mean(), 4), w, blend, scale)
                    )
        print(key, len(g[~t]), "base", result[0], "best", sorted(result)[:6])
        print(calibrate(g[t], g["mean"][t]))


def probability_fit(g, probability):
    """Partial pooling of 10+ probabilities via regularized logistic recalibration."""
    from scipy.optimize import minimize
    from scipy.special import expit, logit

    p = np.asarray(probability).clip(0.005, 0.995)
    x = logit(p)
    positions = sorted(g.pos.unique())
    design = np.column_stack(
        [np.ones_like(p), x]
        + [f for pos in positions for f in [(g.pos == pos) * 1.0, (g.pos == pos) * x]]
    )
    penalty = np.array([12.0, 12.0] + [40.0, 40.0] * len(positions))
    y = (g.actual.to_numpy() >= 10).astype(float)

    def objective(beta):
        z = x + design @ beta
        return (
            np.sum(np.logaddexp(0, z) - y * z) + 0.5 * (penalty * beta) @ beta,
            design.T @ (expit(z) - y) + penalty * beta,
        )

    res = minimize(objective, np.zeros(len(penalty)), jac=True, method="L-BFGS-B")
    if not res.success:
        raise RuntimeError(res.message)
    return {
        pos: [float(a), float(b + 1)]
        for pos, (a, b) in zip(positions, res.x[2:].reshape(-1, 2) + res.x[:2])
    }


def probability_apply(model, pos, p):
    from scipy.special import expit, logit

    a, b = model[pos]
    return expit(a + b * logit(np.clip(p, 0.005, 0.995)))


def probability_test(g, probability, year):
    model = probability_fit(g[g.season < year], probability[g.season < year])
    test = g[g.season == year]
    old = probability[g.season == year]
    new = np.array([probability_apply(model, pos, p) for pos, p in zip(test.pos, old)])
    actual = (test.actual.to_numpy() >= 10).astype(float)
    return np.mean((actual - old) ** 2), np.mean((actual - new) ** 2)


def load_cases():
    a, groups = frames()
    walk = pd.read_csv(D / "independent-walk.csv", dtype={"id": str})
    combined = join(groups["benchmark"], walk)
    combined["base"] = 0.8 * combined["mean"] + 0.2 * combined.forecast
    groups["benchmark"]["base"] = groups["benchmark"]["mean"]
    ev = groups["events"]
    ev["base"] = 0.75 * ev["mean"] + 0.25 * ev.sleeper
    return a, dict(**groups, combined=combined)


def median_test(g, year):
    t = g[g.season < year]
    v = g[g.season == year].copy()
    params = calibrate(t, t.base)
    v["estimate"] = v.base + v.pos.map(params)
    return v, params


def intervals(g, engine, year):
    from interval_lab import fit, interval

    rows = []
    for w, v in g[g.season == year].groupby("week"):
        state = fit(g, engine, year, w)
        for pos, m, actual, l, h in zip(v.pos, v["mean"], v.actual, v.low, v.high):
            a, b = interval(state, pos, m, l, h)
            rows.append((w, actual, l, h, a, b))
    x = pd.DataFrame(rows, columns=["week", "actual", "lo", "hi", "lower", "upper"])
    results = []
    for l, h in [(x.lo, x.hi), (x.lower, x.upper)]:
        loss = (
            h - l + 10 * ((l - x.actual).clip(lower=0) + (x.actual - h).clip(lower=0))
        )
        results.append(
            {
                "coverage": ((l <= x.actual) & (x.actual <= h)).mean(),
                "width": (h - l).mean(),
                "score": loss.mean(),
            }
        )
    return results


def matched(year, a, groups):
    rows = a[a.season == year]
    for key, name in [("benchmark", "current"), ("events", "event")]:
        v, _ = median_test(groups[key], year)
        rows = join(
            rows,
            v[KEY + ["mean", "estimate", "actual", "sleeper"]].rename(
                columns={"mean": name, "estimate": name + "_typical"}
            ),
        )
        rows = rows.drop(columns=["actual_other", "sleeper_other"])
    mix, _ = median_test(groups["combined"], year)
    return join(rows, mix[KEY + ["estimate"]].rename(columns={"estimate": "combined"}))


def diagnosis(rows):
    # Diagnostic only. The actual touchdown count cannot enter a forecast.
    keys = {k: v for k, v in ppr_rules().items() if k.endswith("_td")}
    residual = []
    for (year, w), part in rows.groupby(["season", "week"]):
        stats = read(f"{year}-{w}-stats")[0]
        projected = read(f"{year}-{w}-projections")[0]
        for i in part.itertuples():
            delta = sum(
                (stats[i.id].get(k, 0) - projected[i.id].get(k, 0)) * v
                for k, v in keys.items()
            )
            residual.append(abs(i.actual - i.sleeper - delta))
    cols = rows[["sleeper", "current", "event", "independent"]]
    distance = (cols.min(axis=1) - rows.actual).clip(lower=0) + (
        rows.actual - cols.max(axis=1)
    ).clip(lower=0)
    return {
        "blend_oracle": distance.mean(),
        "perfect_td_only": float(np.mean(residual)),
        "outside": float((distance > 0).mean()),
    }


def close_calls(rows):
    """Same roster, same position, starter vs bench, within 5 PPR per Sleeper."""
    results = []
    for (year, week), part in rows.groupby(["season", "week"]):
        lookup = part.set_index("id")
        for team in read(f"{year}-{week}-match"):
            starters = set(team["starters"] or [])
            bench = set(team["players"] or []) - starters
            for i in sorted(starters.intersection(lookup.index)):
                for j in sorted(bench.intersection(lookup.index)):
                    a, b = lookup.loc[i], lookup.loc[j]
                    if (
                        a.pos != b.pos
                        or a.actual == b.actual
                        or abs(a.sleeper - b.sleeper) > 5
                    ):
                        continue
                    results.append(
                        {
                            k: float(
                                (1 + np.sign((a[k] - b[k]) * (a.actual - b.actual))) / 2
                            )
                            for k in (
                                "sleeper",
                                "current",
                                "current_typical",
                                "event",
                                "event_typical",
                                "independent",
                                "combined",
                            )
                        }
                    )
    return {"pairs": len(results), "accuracy": pd.DataFrame(results).mean().to_dict()}


def run(year=2026):
    from interval_lab import fit
    from point_lab import calibrated_forecast, fit_calibrator

    a, groups = load_cases()
    rows = matched(year, a, groups)
    records = {
        "close_calls": close_calls(rows),
        "matched": len(rows),
        "weeks": int(rows.week.nunique()),
        "diagnostic": diagnosis(rows),
        "common": {},
        "all": {},
        "intervals": {},
        "positions": {},
    }
    params = {"season": year, "week": C["week"]}
    for k, name in [
        ("benchmark", "current"),
        ("events", "event"),
        ("combined", "current"),
    ]:
        v, state = median_test(groups[k], year)
        if k != "combined":
            params[k] = state
        records["all"][k] = paired(v, v["mean"], v.estimate)
        new = rows["combined" if k == "combined" else name + "_typical"]
        records["common"][k] = paired(rows, rows[name], new)
        records["common"][k + "_vs_sleeper"] = paired(rows, rows.sleeper, new)
    records["common"]["combined_vs_independent"] = paired(
        rows, rows.independent, rows.combined
    )
    for pos, x in rows.groupby("pos"):
        records["positions"][pos] = paired(x, x.current, x.current_typical)
    walk = pd.read_csv(D / "independent-walk.csv", dtype={"id": str})
    params_ind = fit_calibrator(walk[walk.season == 2024], 2025)
    v = a[a.season == year]
    new = [calibrated_forecast(r.raw, r.pos, params_ind) for r in v.itertuples()]
    records["all"]["independent"] = paired(v, v.independent, new)
    ind = a.rename(columns={"independent": "mean"})
    params["independent"] = fit(ind, "independent", year, C["week"])
    for k, g in [
        ("independent", ind),
        ("benchmark", groups["benchmark"]),
        ("events", groups["events"]),
    ]:
        records["intervals"][k] = intervals(g, k, year)
    if (a.season < year).any():
        records["independent_brier"] = probability_test(a, a.ten, year)
    rows.to_csv(D / f"paired-{year}.csv", index=False)
    (D / f"precision-{year}.json").write_text(
        json.dumps(records, allow_nan=False, indent=2)
    )
    if year == C["season"]:
        target = D / "precision.json"
        target.with_suffix(".tmp").write_text(json.dumps(params, allow_nan=False))
        target.with_suffix(".tmp").replace(target)
    return records


if __name__ == "__main__":
    develop()
    for year in (2025, 2026):
        report = run(year)
        print(year, report["matched"], "matched rows")
        print(
            json.dumps(
                {k: report[k] for k in ("common", "diagnostic", "intervals")}, indent=2
            )
        )
