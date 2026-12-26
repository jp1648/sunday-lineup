"""Reproduce V5 on a shared full-PPR cohort and legal team-week alternatives."""

import json

import numpy as np
import pandas as pd

import v5
from components import KEY
from data import C, D, read
from hybrid_review import adaptive, league, matched, summary
from typical_v2 import BASES
from validate_v3 import load


def slate():
    x = load("hybrid-final")
    x = x.join(adaptive(x)[0])
    x = x.merge(
        load("v3-holdout"), on=KEY, suffixes=("", "_check"), validate="one_to_one"
    ).copy()
    for k in ["actual", "v3", "sleeper"]:
        np.testing.assert_allclose(x[k], x[k + "_check"], atol=0.005)
    assert x.season.eq(C["season"]).all()
    x["v5"] = [v5.projection(r, r["v2"], r["v3"])[0] for r in x.to_dict("records")]
    x["no_market"] = [
        v5.projection(r, r["v2"], r["v3"], {})[0] for r in x.to_dict("records")
    ]
    return x


def show(x, keys):
    print(len(x), x[keys].sub(x.actual, axis=0).abs().mean().round(5).to_dict())
    print(
        x[keys].sub(x.actual, axis=0).abs().groupby(x.pos).mean().round(4).to_string()
    )


if __name__ == "__main__":
    x = slate()
    show(x[x.week <= 9], ["v5", "v2", "v3", "sleeper", "adaptive", "no_market"])
    keys = [
        "v5",
        "v2",
        "v3",
        "sleeper",
        "adaptive",
        "candidate",
        "average",
        "calibrated",
        "pooled_stack",
        "no_market",
    ]
    library = [k for k in load("hybrid-library") if k not in KEY + ["actual"] + keys]
    library += ["consensus", "blend75", "blend3"]
    me = read(str(C["season"]))[0]["mine"]
    pool = set()
    from data import ppr_rules
    from lineup import points

    for week in x.week.unique():
        year = C["season"]
        stats = read(f"{year}-{week}-stats")[0]
        for t in read(f"{year}-{week}-match"):
            assert round(
                sum(points(stats.get(i, {}), ppr_rules()) for i in t["starters"]), 2
            ) == round(t["points"], 2)
            if str(t["roster_id"]) == str(me):
                pool.update((week, i) for i in t["players"])
    x["mine"] = [(w, i) in pool for w, i in zip(x.week, x.id)]
    report = {}
    for label, g in [("late", x.query("week>9")), ("all", x), ("mine", x[x.mine])]:
        report[label] = summary(g, keys + library)
        print(label, report[label]["models"]["v5"], flush=True)
        show(g, keys)
    paired = matched(x)
    names = keys + BASES[1:] + ["workload", "hybrid"]
    for label, g in [("skill", paired), ("skill_late", paired.query("week>9"))]:
        report[label] = summary(g, names + library)
        report[label]["lineups"] = league(g, names + ["rank4"])
        print(
            label,
            sorted(
                [(round(v["mae"], 4), k) for k, v in report[label]["models"].items()]
            ),
        )
        print(pd.DataFrame(report[label]["lineups"]).T.round(4).to_string())
    (D / "v5-report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
