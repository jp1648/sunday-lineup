"""Experimental conditional start/sit ranker and backfield scenario simulator."""

from functools import lru_cache
import json
import numpy as np
from scipy.special import softmax, expit
from data import C, D

FILE = "v4-fit.json"
SKILL = ("RB", "WR", "TE")
CUTS = [0.40, 0.575, 0.725, 0.85]
SCENARIO_COLS = "u_proj_carry_share u_competing_carries u_vacated_carries u_carries_3 u_snap_share_3 u_touch_rate_3 u_starts_5 u_room_rotation u_coach_lead_share u_redzone_3 u_goal_line_3 u_days_since_play u_return_gap u_team_change u_room_carries market_margin market_rushing_attempts rush_att rec_tgt peer_gap peer_recent peer_starts".split()


@lru_cache(maxsize=1)
def artifact():
    path = D / FILE
    if not path.exists():
        return None
    m = json.loads(path.read_text())
    return m if m["year"] == C["season"] else None


def peers(x):
    """Identify the largest projected rival before consulting any outcomes."""
    rb = x[x.pos == "RB"]
    keys = ["season", "week", "team"]
    for _, g in rb.groupby(keys):
        order = g.sort_values(["rush_att", "id"], ascending=[False, True])
        if len(order) < 2:
            continue
        for j, r in enumerate(order.itertuples()):
            other = order.iloc[int(j == 0)]
            yield (
                r.Index,
                [other.u_days_since_play, other.u_carries_3, other.u_starts_5],
            )


def prepare(x):
    x = x.copy()
    links = dict(peers(x))
    x[["peer_gap", "peer_recent", "peer_starts"]] = [
        links.get(i, [np.nan] * 3) for i in x.index
    ]
    return x


def standardized(a, spec):
    return np.clip(
        (np.where(np.isfinite(a), a, spec["mu"]) - spec["mu"]) / spec["sd"], -3, 3
    )


def probabilities(frame, m):
    scores = (
        standardized(frame[SCENARIO_COLS].to_numpy(float), m) @ np.array(m["weights"]).T
    )
    return softmax(scores + m["bias"], axis=1)


def row_features(r, v2, independent, optimized, probs, means):
    gap = independent - v2
    shift = r["r_volume"] - v2
    line = r.get("market_rushing_attempts", np.nan)
    values = [
        r["r_carries"] - r["rush_att"],
        r["r_targets"] - r["rec_tgt"],
        (r["r_snaps"] - r["u_snaps_5"]) / 10,
        shift,
        r["r_td"] - r["implied_td"],
        line - r["rush_att"],
        gap,
        (optimized if optimized is not None else r["sleeper"]) - v2,
        r["sleeper"] - v2,
        abs(gap),
        shift * (abs(gap) >= 5),
        np.sign(gap) * min(abs(shift), abs(gap)) * (gap * shift > 0),
        int(r["pos"] == "RB"),
        int(r["pos"] == "TE"),
    ]
    if probs is not None:
        values.extend(
            [probs @ means - r["u_proj_carry_share"], probs[0], sum(probs[3:])]
        )
    else:
        values.extend([0, 0, 0])
    return np.array(values, float)


def utility(base, a, m):
    delta = standardized(a, m) @ np.asarray(m["weights"])
    return base + np.clip(delta, -2.5, 2.5)


def chance(a, b):
    return float(expit((a["rank"] - b["rank"]) * a["slope"]))


def live_features(frame, ids):
    model = artifact()
    if not model:
        return {}
    result = {}
    for pos, g in prepare(frame).groupby("pos"):
        if pos not in SKILL:
            continue
        p = probabilities(g, model["scenario"]) if pos == "RB" else None
        for j, (i, r) in enumerate(g.iterrows()):
            if r.id in ids:
                result[r.id] = (r, p[j] if p is not None else None)
    return result


def decision(features, base, independent, optimized):
    m = artifact()
    if not m or features is None or base is None or independent is None:
        return None
    r, p = features
    a = row_features(r, base, independent, optimized, p, m["means"])
    rank = float(utility(base, a, m["ranker"]))
    return dict(
        rank=rank,
        slope=m["ranker"]["slope"],
        shares=None if p is None else p.tolist(),
        team=r.team,
        pos=r.pos,
        base=float(base),
    )


def sample(d, n, rng):
    """Resample paired game errors by realized share and forecast tier."""
    m = artifact()
    pos = d["pos"]
    buckets = m["residuals"][pos]
    level = str(int(np.searchsorted(buckets["cuts"], d["base"])))
    if d["shares"] is None:
        pooled = np.array(buckets[level][0])
        noise = pooled[rng.integers(len(pooled), size=n)]
    else:
        # Allocate draws with one categorical lottery per player.
        scenario = np.searchsorted(np.cumsum(d["shares"]), rng.random(n)).clip(0, 4)
        noise = np.empty(n)
        for j, values in enumerate(buckets[level]):
            mask = scenario == j
            noise[mask] = np.asarray(values)[rng.integers(len(values), size=mask.sum())]
    return np.maximum(-2, d["base"] + noise - np.median(noise))


def remap(points, volume, d, seed):
    """Retain the existing simulation's joint ranks and inactive zeroes."""
    active = volume > 0
    out = np.zeros(len(points))
    if active.any():
        order = np.argsort(points[active], kind="stable")
        values = np.empty(len(order))
        values[order] = np.sort(sample(d, len(order), np.random.default_rng(seed)))
        out[active] = np.rint(100 * values * volume[active])
    return out
