"""Temporal learner for direct, antisymmetric lineup comparisons."""

import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from data import C, D, read
from hybrid_lab import matched
from typical_v2 import eligible
from validate_v3 import load
from components import KEY
import v4


def scale(a):
    cols = pd.DataFrame(a)
    return dict(
        mu=cols.mean().fillna(0).tolist(),
        sd=cols.std(ddof=0).fillna(0.1).clip(lower=0.1).tolist(),
    )


def room_data(context):
    x = (
        load("v3-train")
        .query("pos=='RB'")
        .merge(context, on=KEY, how="left", validate="one_to_one")
    )
    # Denominator includes players missed by the projection feed or under 4 PPR.
    from v3_usage import _season

    totals = {}
    for y in sorted(x.season.unique()):
        end = 18 if y < C["season"] else C["week"]
        for week, played in _season(int(y), end).items():
            for i, (team, pos, _, stats) in played.items():
                if pos == "RB" and team:
                    key = (y, week, team)
                    totals[key] = totals.get(key, 0) + stats[3]
    x = x.copy()
    x["room"] = [totals.get((r.season, r.week, r.team), 0) for r in x.itertuples()]
    x = x[(x.room > 0) & (x.room >= x.y_carries)].copy()
    x["fraction"] = x.y_carries / x.room
    x["bucket"] = np.searchsorted(v4.CUTS, x.fraction, side="right")
    return x


def scenario(train):
    a = train[v4.SCENARIO_COLS].to_numpy(float)
    m = scale(a)
    fit = LogisticRegression(alpha=12.5, max_iter=600).fit(
        v4.standardized(a, m), train.bucket
    )
    assert fit.classes_.tolist() == list(range(5))
    return dict(m, weights=fit.coef_.tolist(), bias=fit.intercept_.tolist())


def dataset():
    z = matched()
    # Use the full projected room to build teammate information.
    from v3_frame import join

    context = v4.prepare(join(load("v3-context")).query("pos=='RB'"))[
        KEY + ["peer_gap", "peer_recent", "peer_starts"]
    ]
    z = z.merge(context, on=KEY, how="left", validate="one_to_one")
    rooms = room_data(context)
    z = z.merge(
        rooms[KEY + ["bucket", "fraction"]], on=KEY, how="left", validate="one_to_one"
    )
    z = z.sort_values(KEY).reset_index(drop=True)
    feats = []
    probs = []
    for year, g in z.groupby("season"):
        past = rooms[rooms.season < year]
        m = scenario(past)
        means = past.groupby("bucket").fraction.mean().tolist()
        p = v4.probabilities(g, m)
        for j, (_, r) in enumerate(g.iterrows()):
            pr = p[j] if r.pos == "RB" else None
            feats.append(
                v4.row_features(r, r.v2, r.independent, r.optimized, pr, means)
            )
            probs.append(None if pr is None else pr.tolist())
    z["shares"] = probs
    return z, np.vstack(feats), dict(scenario=m, means=means, year=int(year))


def records(z):
    for (year, week), g in z.groupby(["season", "week"]):
        lookup = g.reset_index().set_index("id")["index"].to_dict()
        teams = read(f"{year}-{week}-match")
        for t in teams:
            starters = t["starters"]
            own = [
                (lookup[i], C["slots"][j])
                for j, i in enumerate(starters)
                if i in lookup
            ]
            bench = [
                lookup[i]
                for i in sorted(set(t["players"]) - set(starters))
                if i in lookup
            ]
            if not own or not bench:
                continue
            s, slots = zip(*own)
            pairs = [
                (i, j)
                for i, slot in own
                for j in bench
                if eligible(slot, z.at[j, "pos"])
                and z.at[i, "actual"] != z.at[j, "actual"]
            ]
            if not any(
                eligible(slot, z.at[j, "pos"]) for _, slot in own for j in bench
            ):
                continue
            other = next(
                (
                    a
                    for a in teams
                    if a["matchup_id"] == t["matchup_id"]
                    and a["roster_id"] != t["roster_id"]
                ),
                None,
            )
            yield dict(
                season=year,
                week=week,
                team=t,
                other=other,
                ids=list(s) + bench,
                slots=list(slots),
                pairs=pairs,
            )


def fit(z, a, idx, penalty):
    i, j = idx.T
    m = scale(a[np.unique(idx)])
    x = v4.standardized(a, m)
    x = x[i] - x[j]
    base = z.v2.to_numpy()
    truth = z.actual.to_numpy()
    y = (truth[i] > truth[j]).astype(float)
    d = base[i] - base[j]

    def objective(params):
        slope = params[0]
        coef = params[1:]
        logits = d * slope + x @ coef
        return (
            (np.logaddexp(0, logits) - logits * y).sum()
            + penalty * np.sum(coef**2)
            + 100 * (slope - 0.15) ** 2
        )

    opt = minimize(
        objective,
        np.r_[0.15, np.zeros(x.shape[1])],
        method="L-BFGS-B",
        bounds=[(0.04, 0.35)] + [(None, None)] * x.shape[1],
    )
    if not opt.success:
        raise ValueError(opt.message)
    return dict(m, slope=float(opt.x[0]), weights=(opt.x[1:] / opt.x[0]).tolist())


def pair_scores(z, a, idx, m):
    i, j = idx.T
    rank = v4.utility(z.v2.to_numpy(), a, m)
    p = expit((rank[i] - rank[j]) * m["slope"])
    actual = z.actual.to_numpy()
    y = (actual[i] > actual[j]).astype(float)
    return (p - y) ** 2


def train():
    z, a, m = dataset()
    rec = list(records(z))
    y = C["season"]
    dev = np.asarray([pair for r in rec if r["season"] < y for pair in r["pairs"]])
    assert z.loc[dev.ravel(), "season"].max() < y
    losses = {}
    for penalty in (10, 50, 250, 1000, 5000):
        b = []
        for wk in (6, 10, 14):
            weeks = z.loc[dev[:, 0], "week"].to_numpy()
            model = fit(z, a, dev[weeks < wk], penalty)
            b.extend(pair_scores(z, a, dev[(weeks >= wk) & (weeks < wk + 4)], model))
        losses[penalty] = float(np.mean(b))
    selected = min(losses, key=losses.get)
    m["ranker"] = fit(z, a, dev, selected)
    m["residuals"] = {}
    for pos, g in z[z.season < y].groupby("pos"):
        cuts = g.v2.quantile([0.33, 0.67]).to_list()
        bands = {"cuts": cuts}
        for tier in range(3):
            group = g[np.searchsorted(cuts, g.v2) == tier]
            errors = []
            for b in range(5 if pos == "RB" else 1):
                bucket = group[group.bucket == b] if pos == "RB" else group
                if len(bucket) < 10:
                    bucket = g[g.bucket == b]
                if len(bucket) < 10:
                    bucket = group
                errors.append((bucket.actual - bucket.v2).tolist())
            bands[str(tier)] = errors
        m["residuals"][pos] = bands
    z["rank4"] = v4.utility(z.v2.to_numpy(), a, m["ranker"])
    print("scenario, pairs", len(z), len(dev), losses, selected, flush=True)
    (D / v4.FILE).write_text(json.dumps(m, allow_nan=False))
    v4.artifact.cache_clear()
    return z, [r for r in rec if r["season"] == y], m


if __name__ == "__main__":
    train()
