"""Fit historical spread pools before evaluating V5 in the following season."""

import json
import numpy as np
from validate_v3 import load
from validate_v5 import slate
from data import D, C
import v5


def fit():
    dev = load("hybrid-library")
    dev = dev[dev.season < C["season"]]
    spec = dict(year=C["season"], through=int(dev.season.max()), positions={})
    for pos, g in dev.groupby("pos"):
        cuts = g.v2.quantile([0.2, 0.4, 0.6, 0.8]).unique().tolist()
        out = dict(cuts=cuts)
        for k in range(len(cuts) + 1):
            sub = g[np.searchsorted(cuts, g.v2) == k]
            if len(sub) < 25:
                sub = g
            out[str(k)] = (sub.actual - sub.v2).tolist()
        spec["positions"][pos] = out
    return spec


if __name__ == "__main__":
    spec = fit()
    assert set(spec["positions"]) == set(C["shape"])
    (D / v5.FILE).write_text(json.dumps(spec, allow_nan=False))
    x = slate()
    bands = np.array([v5.simulate(r, r["v5"], spec) for r in x.to_dict("records")])
    np.testing.assert_allclose(bands[:, 1], x.v5)
    x["inside"] = x.actual.between(bands[:, 0], bands[:, 2])
    print(
        "100k range coverage", x.inside.mean(), x.groupby("pos").inside.mean().to_dict()
    )
