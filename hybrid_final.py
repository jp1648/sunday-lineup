"""Offline full-slate hybrid study. Never writes live model artifacts."""

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import v3
from components import KEY
from data import C, D

YEAR = C["season"]


def base_forecasts():
    import export_positions as ep
    import typical_v2
    from validate_v3 import load

    x = load("v2-inputs")
    config = json.loads((D / "v2-report.json").read_text())["config"]
    other = ep.features(ep.archive(YEAR, C["week"]))
    configs = json.loads((D / "v2-positions-report.json").read_text())
    rows = []
    for y in [YEAR - 1, YEAR]:
        train, test = typical_v2.split(x, y)
        rows.append(
            test[KEY + ["actual", "sleeper"]].assign(
                v2=typical_v2.quantiles(
                    train, test, config["depth"], config["iterations"]
                )[:, 1]
            )
        )
        for pos, g in other.groupby("pos"):
            fit = ep.train(g, y, pos, *configs[pos]["config"])
            test = g[g.season == y]
            rows.append(
                test[KEY + ["actual", "sleeper"]].assign(
                    v2=ep.evaluate(test, fit)[:, 1]
                )
            )
    return pd.concat(rows)


def library():
    import train_v3
    from validate_v3 import load

    full = load("v3-train")
    forecasts = []
    for pos, g in full.groupby("pos"):
        cols = [
            c
            for c in g
            if c not in KEY + ["team", "opp", "actual"] and not c.startswith("y_")
        ]
        if pos in v3.SKILL + ("QB",):
            g = train_v3.forward_roles(g, cols)
            cols += list(g.filter(regex="^r_"))
        for y in [YEAR - 1, YEAR]:
            old, test = g[g.season < y], g[g.season == y]
            assert old.season.max() < test.season.min()
            specs = train_v3.fit_all(old, test, cols)
            z = test[KEY + ["actual", "sleeper"]].copy()
            for k, spec in specs.items():
                z[k] = test.sleeper + v3.infer(test, spec)
            forecasts.append(z)
            print(pos, y, len(z), flush=True)
    z = pd.concat(forecasts).merge(
        base_forecasts(), on=KEY, validate="one_to_one", suffixes=("", "_check")
    )
    for k in ["actual", "sleeper"]:
        np.testing.assert_allclose(z[k], z.pop(k + "_check"), atol=0.005)
    z.to_csv(D / "hybrid-library.csv", index=False)


def fit_weights(dev, cols, penalty, anchor):
    # Approximate absolute error smoothly, regularize toward a simpler forecast.
    a = dev[cols].to_numpy() - dev.actual.to_numpy()[:, None]

    def loss(w):
        d = a @ w
        norm = np.sqrt(d * d + 0.01)
        return norm.mean() + penalty * np.sum((w - anchor) ** 2), (d / norm) @ a / len(
            d
        ) + 2 * penalty * (w - anchor)

    res = minimize(
        loss,
        anchor,
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * len(cols),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-9},
    )
    if not res.success:
        raise ValueError(res.message)
    return res.x


def blends(dev, test, cols):
    if dev.empty or dev.season.max() * 100 + dev.loc[
        dev.season.eq(dev.season.max()), "week"
    ].max() >= min(test.season * 100 + test.week):
        raise ValueError("Overlapping training and prediction dates")
    out = {
        "v2": test.v2,
        "sleeper": test.sleeper,
        "consensus": test[cols].median(axis=1),
    }
    fits = {}
    for penalty in [0.005, 0.05, 0.25]:
        for target in ["v2", "equal"]:
            anchor = (
                np.array([float(k == "v2") for k in cols])
                if target == "v2"
                else np.ones(len(cols)) / len(cols)
            )
            pooled = fit_weights(dev, cols, penalty, anchor)
            local = {
                k: fit_weights(g, cols, penalty, pooled) for k, g in dev.groupby("pos")
            }
            for fraction in [0, 0.5, 1]:
                name = f"{target}_{penalty}_{fraction}"
                fits[name] = {
                    p: dict(zip(cols, (1 - fraction) * pooled + fraction * w))
                    for p, w in local.items()
                }
                out[name] = pd.concat(
                    [g[cols] @ pd.Series(fits[name][p]) for p, g in test.groupby("pos")]
                )
    return pd.DataFrame(out, index=test.index), fits


def evaluate():
    from validate_v3 import load

    z = load("hybrid-library")
    cols = [k for k in z if k not in KEY + ["actual"]]
    assert np.isfinite(z[cols]).all().all()
    dev = z[z.season == YEAR - 1]
    test = z[z.season == YEAR].copy()
    folds = []
    for w in (6, 10, 14):
        folds.append(
            blends(dev[dev.week < w], dev[dev.week.between(w, w + 3)], cols)[0]
        )
    cv = pd.concat(folds)
    losses = cv.sub(dev.loc[cv.index, "actual"], axis=0).abs().mean().sort_values()
    winner = losses.index[0]
    print("prior CV", losses.head(), losses.v2, flush=True)
    predictions, fits = blends(dev, test, cols)
    test["candidate"] = predictions[winner]
    test["consensus"] = predictions.consensus
    test["pooled_stack"] = predictions["v2_0.05_0"]
    test["position_stack"] = predictions["equal_0.05_1"]
    spec = {
        "year": YEAR,
        "selected": winner,
        "cv": losses.to_dict(),
        "weights": fits.get(winner),
    }
    (D / "hybrid-choice.json").write_text(json.dumps(spec, indent=2, allow_nan=False))
    held = load("v3-holdout")
    test = test.merge(held[KEY + ["v3"]], on=KEY, validate="one_to_one")
    test["average"] = (test.v2 + test.v3) / 2
    test["blend75"] = 0.75 * test.v2 + 0.25 * test.v3
    test["blend3"] = (test.v2 + test.v3 + test.sleeper) / 3
    # Conformal-style empirical absolute residuals using earlier forward folds.
    calibration = dev.loc[cv.index].copy()
    calibration["err"] = abs(cv[winner] - calibration.actual) / np.sqrt(
        4 + calibration.sleeper
    )
    for level in (0.6, 0.8):
        radii = calibration.groupby("pos").err.quantile(level, interpolation="higher")
        test[f"radius{int(level * 100)}"] = test.pos.map(radii) * np.sqrt(
            4 + test.sleeper
        )
    test.to_csv(D / "hybrid-final.csv", index=False)
    print("forecast rows", len(test), test.groupby("pos").size())
    print(
        test[
            cols
            + [
                "v3",
                "average",
                "blend75",
                "blend3",
                "candidate",
                "pooled_stack",
                "position_stack",
                "consensus",
            ]
        ]
        .sub(test.actual, axis=0)
        .abs()
        .mean()
        .sort_values()
    )


if __name__ == "__main__":
    library()
    evaluate()
