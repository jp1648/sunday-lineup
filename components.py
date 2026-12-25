"""Prior-season component stacking for a typical full-PPR performance."""

import json
import zlib

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from data import C, D, ppr_rules, read
from lineup import points
import stat_props
import target_component
import td_component

FIELDS = ("rec_tgt", "rec", "rec_yd", "rec_td", "rush_yd", "rush_td")
POSITIONS = ("RB", "WR", "TE")
KEY = ["season", "week", "id", "pos"]
ROOM = ["season", "week", "team"]
ALIASES = {"WSH": "WAS", "LAR": "LA", "JAC": "JAX"}


def slate(year, week, directory, lines):
    rules = ppr_rules()
    rows = []
    for pid, stats in lines.items():
        pos, team = directory.get(pid, (None, None))[:2]
        if pos not in (*POSITIONS, "QB") or not team:
            continue
        rows.append(
            dict(
                season=year,
                week=week,
                id=pid,
                pos=pos,
                team=ALIASES.get(team, team),
                sleeper=points(stats, rules),
                **{
                    field: float(stats.get(field, 0)) for field in (*FIELDS, "pass_att")
                },
            )
        )
    return pd.DataFrame(rows)


def inputs(frame):
    # Allocate the complete offense before filtering by eligibility or outcome.
    x = frame.copy()
    x["competition"] = target_component.predict(x)
    x["zone_td"] = td_component.predict(x)
    x = x[x.pos.isin(POSITIONS)].copy()
    local = stat_props.forecast(x)
    for field in FIELDS:
        x["local_" + field] = local[field].fillna(x[field])
    x["share_rec_tgt"] = x.competition
    x["share_rec_td"] = x.zone_td
    for k in ("rec", "rec_yd"):
        # Stabilize efficiency with projected rates, especially for new players.
        rate = x[k] / x.rec_tgt.clip(lower=0.1)
        x["share_" + k] = (
            x.competition * (x["local_" + k] + 8 * rate) / (x.local_rec_tgt + 8)
        )
    return x


def sources(k):
    if k == "rec_tgt":
        return [k, "share_" + k]
    return [k, "local_" + k] + (["share_" + k] if k.startswith("rec") else [])


def weights(x, y):
    """Regularized convex stacking. Keep sparse or collinear inputs stable."""
    k = x.shape[1]
    prior = np.array([0.7] + [0.3 / (k - 1)] * (k - 1))
    scale = max(np.mean((y - x[:, 0]) ** 2), 1e-6)

    def loss(w):
        return np.sum((x @ w - y) ** 2) / scale + 50 * np.sum((w - prior) ** 2)

    fit = minimize(
        loss,
        prior,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
    )
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x.tolist()


def estimates(x, model):
    out = x[KEY + ["sleeper"]].copy()
    for pos, group in x.groupby("pos"):
        for k in FIELDS:
            out.loc[group.index, k] = (
                group[sources(k)].to_numpy() @ model[pos]["weights"][k]
            )
    # A position-specific blend must still respect each team's target budget.
    groups = [x[k] for k in ROOM]
    budget = x.competition.groupby(groups).transform("sum")
    total = out.rec_tgt.groupby(groups).transform("sum")
    factor = budget / total.where(total > 0, 1)
    out["rec_tgt"] *= factor
    out["rec"] = out.rec.clip(lower=0, upper=out.rec_tgt)
    out["rec_td"] = out.rec_td.clip(lower=0, upper=out.rec)
    out["expected"] = x.sleeper + sum(
        (out[k] - x[k]) * ppr_rules().get(k, 0) for k in FIELDS
    )
    out["typical"] = (
        out.expected + x.pos.map({k: v["offset"] for k, v in model.items()})
    ).clip(lower=0)
    return out


def fit(x, year):
    train = x[x.season < year]
    valid = train.played & (train.sleeper >= 4)
    model = {}
    for pos in POSITIONS:
        group = train[valid & (train.pos == pos)]
        if group.empty:
            raise ValueError("No prior games for " + pos)
        model[pos] = dict(
            offset=0.0,
            weights={
                k: weights(
                    group[sources(k)].to_numpy(), group["actual_" + k].to_numpy()
                )
                for k in FIELDS
            },
        )
    # A median is a better target for absolute error than a simulated mean.
    residual = (train.actual - estimates(train, model).expected)[valid]
    for pos, r in residual.groupby(train.pos):
        model[pos]["offset"] = float(
            (r.median() * len(r) + 100 * residual.median()) / (len(r) + 100)
        )
    return model


def live(directory, lines, ids):
    path = D / "component-fit.json"
    if not path.exists():
        return {}, None
    fit_data = json.loads(path.read_text())
    if fit_data["year"] != C["season"] or not fit_data["passed"]:
        return {}, None
    x = inputs(slate(C["season"], C["week"], directory, lines))
    result = estimates(x, fit_data["model"])
    records = (
        result.loc[result.sleeper >= 4, ["id", "typical", *FIELDS]]
        .set_index("id")
        .to_dict("index")
    )
    for team, group in x.groupby("team"):
        if not set(group.id).intersection(ids):
            continue
        seed = [C["seed"], C["season"], C["week"], zlib.crc32(team.encode())]
        draws = target_component.simulate(
            group, C["simulations"], seed, expected=result.loc[group.index, "rec_tgt"]
        )
        for j, pid in enumerate(group.id):
            if pid in records:
                records[pid]["targetRange"] = np.percentile(
                    draws[:, j], [10, 90]
                ).tolist()
    import v2_runtime
    for pid, band in v2_runtime.predict(x, lines, directory).items():
        if pid in records:
            records[pid]["v2Range"] = band
    return records, fit_data["report"]
