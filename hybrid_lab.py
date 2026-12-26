"""Offline only. Test V2 plus forward-predicted roles and model disagreement."""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from components import KEY
from data import C, D
from train_v3 import forward_roles
from typical_v2 import lineup_metrics
from validate_v3 import compare, load


def matched():
    full = load("v3-train")
    roles = []
    for _, x in full[full.pos.isin(["RB", "WR", "TE"])].groupby("pos"):
        cols = [
            k
            for k in x
            if k not in KEY + ["team", "opp", "actual"] and not k.startswith("y_")
        ]
        roles.append(forward_roles(x, cols))
    role = pd.concat(roles)
    z = load("v2-replay").merge(
        role, on=KEY, suffixes=("", "_other"), validate="one_to_one"
    )
    for k in ("sleeper", "actual"):
        np.testing.assert_allclose(z[k], z[k + "_other"], atol=0.005)
    check = z[z.season == C["season"]].merge(
        load("v3-holdout"), on=KEY, suffixes=("", "_run")
    )
    for k in ("r_snaps", "r_carries", "r_targets", "r_volume"):
        np.testing.assert_allclose(check[k], check[k + "_run"], atol=1e-5)
    return z


def inputs(z):
    estimates = z[
        [
            "sleeper",
            "current",
            "typical",
            "independent",
            "v2",
            "median_only",
            "optimized",
        ]
    ]
    spread = estimates.max(axis=1) - estimates.min(axis=1)
    w = pd.DataFrame(
        dict(
            carries=z.r_carries - z.rush_att,
            targets=z.r_targets - z.rec_tgt,
            snaps=(z.r_snaps - z.u_snaps_5) / 10,
            role=z.r_gap,
            td=z.r_td - z.implied_td,
            carry_line=z.market_rushing_attempts - z.rush_att,
            backfield=z.u_proj_carry_share - z.u_room_lead_share,
        )
    ).fillna(0)
    gap = z.independent - z.v2
    d = pd.DataFrame(
        dict(
            spread=spread,
            independent=gap,
            consensus=estimates.median(axis=1) - z.v2,
            optimized=z.optimized - z.v2,
            consensus_high=(spread >= 5) * (estimates.median(axis=1) - z.v2),
            workload_high=w.role * (spread >= 5),
            agreement=np.sign(gap)
            * np.minimum(abs(w.role), abs(gap))
            * (w.role * gap > 0),
        )
    )
    return w, d


def adjust(x, z, tr, te, alpha):
    sd = x.loc[tr].std().clip(lower=0.1)
    a = ((x - x.loc[tr].mean()) / sd).clip(-3, 3)
    y = (z.actual - z.v2).clip(-8, 8)
    model = Ridge(alpha=alpha, fit_intercept=False).fit(a.loc[tr], y[tr])
    return z.v2[te] + np.clip(model.predict(a.loc[te]), -2, 2)


def run():
    z = matched()
    w, d = inputs(z)
    prior = z.season < C["season"]
    test = z.loc[~prior].copy()
    report = {}
    for key, x in [("workload", w), ("hybrid", pd.concat([w, d], axis=1))]:
        losses = {}
        for alpha in [100, 500, 2000, 8000]:
            errors = []
            for cutoff in [6, 10, 14]:
                tr = prior & (z.week < cutoff)
                te = prior & z.week.between(cutoff, cutoff + 3)
                errors.extend(abs(adjust(x, z, tr, te, alpha) - z.actual[te]))
            losses[alpha] = float(np.mean(errors))
        best = min(losses, key=losses.get)
        report[key] = {"development": losses, "penalty": best}
        test[key] = adjust(x, z, prior, ~prior, best)
    test = test.merge(load("v3-holdout")[KEY + ["v3"]], on=KEY, validate="one_to_one")
    test["flag"] = d.loc[~prior, "spread"].to_numpy() >= 5
    test["average"] = (test.v2 + test.v3) / 2
    names = ["sleeper", "v2", "v3", "optimized", "average", "workload", "hybrid"]
    choices = lineup_metrics(test, names)
    report["decisions"] = (
        choices.groupby("model")[["wins", "decisions"]].sum().to_dict("index")
    )
    for k, g in [
        ("all", test),
        ("flagged", test[test.flag]),
        ("rb", test[test.pos == "RB"]),
        ("flagged_rb", test[test.flag & test.pos.eq("RB")]),
    ]:
        a = g.assign(original=g.v3, v3=g.hybrid)
        report[k] = compare(a, ["original" if n == "v3" else n for n in names])
        print(
            k,
            len(g),
            {n: round(abs(g[n] - g.actual).mean(), 4) for n in names},
            report[k]["v2"]["delta_ci"],
        )
    report["gain_per_lineup"] = choices.groupby("model").gain.mean().to_dict()
    print(report["gain_per_lineup"])
    print(report["decisions"])
    (D / "hybrid-report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
