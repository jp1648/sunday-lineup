"""V3 pregame inference. Portable tree ensembles and empirical residual draws."""

import json
import zlib
from functools import lru_cache
import numpy as np
import pandas as pd
from data import C, D
from feeds import snapshot, penalty
from v3_frame import rows, common, join

FILE = "v3-fit.json"
SKILL = ("RB", "WR", "TE")


def matrix(x, spec):
    a = x.reindex(columns=spec["cols"]).to_numpy(dtype=float)
    return np.where(np.isfinite(a), a, spec["fill"]).astype(np.float32)


def infer(x, m):
    a = matrix(x, m)
    if "coef" in m:
        return ((a - m["fill"]) / m["scale"]).clip(-4, 4) @ np.asarray(m["coef"]) + m[
            "bias"
        ]
    if "bins" in m:
        b = np.searchsorted(m["bins"], x.sleeper)
        return np.asarray(m["offset"])[b]
    out = np.full(len(a), float(m["bias"]))
    for tree in m["trees"]:
        # feature, threshold, non-greater child, greater child. Leaves use -1.
        nodes = np.asarray(tree)
        ix = np.zeros(len(a), dtype=int)
        for _ in range(m["depth"]):
            node = nodes[ix]
            col = node[:, 0].astype(int)
            greater = a[np.arange(len(a)), col] > node[:, 1]
            ix = np.where(
                col < 0, ix, np.where(greater, node[:, 3], node[:, 2])
            ).astype(int)
        if (nodes[ix, 0] >= 0).any():
            raise ValueError("Truncated V3 tree")
        out += nodes[ix, 1]
    return out


def roles(x, m):
    x = x.copy()
    if not m:
        return x
    pred = infer(x, m)
    for j, (name, low, high) in enumerate(
        [
            ("snaps", 0, 85),
            ("carries", 0, 36),
            ("targets", 0, 20),
            ("td", 0, 1),
            ("yardsPerCarry", 1, 9),
            ("yardsPerTarget", 1, 18),
        ]
    ):
        x["r_" + name] = pred[:, j].clip(low, high)
    x["r_work"] = x.r_carries + x.r_targets - x.rush_att - x.rec_tgt
    x["r_volume"] = (
        x.r_carries * x.r_yardsPerCarry / 10
        + x.r_targets * (x.r_yardsPerTarget / 10 + x.u_catch_rate.fillna(0.65))
        + 6 * x.r_td
    )
    x["r_gap"] = x.r_volume - x.sleeper
    return x


def center(x, m):
    return x.sleeper.to_numpy() + sum(
        weight * infer(x, m["models"][key]) for key, weight in m["weights"].items()
    )


def simulate(pid, season, week, mean, pos, m, n):
    rng = np.random.default_rng([C["seed"], season, week, zlib.crc32(pid.encode())])
    # Resample full-game residuals from the same position and forecast tier.
    b = str(int(np.searchsorted(m["cuts"], mean)))
    pool = np.asarray(m["pools"][b])
    draws = pool[rng.integers(0, len(pool), size=n)]
    lo, mid, hi = np.percentile(draws, [20, 50, 80])
    floor = {"DEF": -4, "K": -10, "QB": -20}.get(pos, -2)
    return np.maximum(floor, mean + np.array([lo - mid, 0, hi - mid])).tolist()


@lru_cache(maxsize=1)
def artifact():
    path = D / FILE
    if not path.exists():
        return {}
    model = json.loads(path.read_text())
    return model["positions"] if model["year"] == C["season"] else {}


def predict(directory, lines, ids, n=100000, *, decision_inputs=None, forecast_inputs=None):
    spec = artifact()
    if not spec:
        return {}
    y, w = C["season"], C["week"]
    wx = snapshot()
    report = wx.get("injuries", {})
    # Remove confirmed absences before allocating projected teammate workloads.
    active = {
        i: a
        for i, a in lines.items()
        if (report.get(i) or [None])[0] not in {"Out", "IR", "PUP", "Sus"}
    }
    slate = pd.DataFrame(rows(y, w, directory, active))
    if slate.empty:
        return {}
    x = join(common(slate))
    result = {}
    for pos, group in x.groupby("pos"):
        if pos not in spec:
            continue
        m = spec[pos]
        f = roles(group, m["role"])
        if decision_inputs is not None and pos in SKILL:
            import v4
            decision_inputs.update(v4.live_features(f, ids))
        pred = center(f, m)
        for j, (_, r) in enumerate(f.iterrows()):
            if r.id not in ids:
                continue
            if forecast_inputs is not None:
                forecast_inputs[r.id] = r
            weather = penalty(wx.get(r.team, {}))
            mu = pred[j] * (
                1 - weather * {"RB": -0.15, "K": 1.3, "DEF": -0.25}.get(pos, 1)
            )
            band = simulate(r.id, y, w, mu, pos, m, n)
            out = dict(v3=band[1], v3Range=band)
            if m["role"]:
                names = [
                    "snaps",
                    "carries",
                    "targets",
                    "td",
                    "yardsPerCarry",
                    "yardsPerTarget",
                ]
                if pos == "QB":
                    names = ["snaps", "carries", "td", "yardsPerCarry"]
                elif pos in ("WR", "TE") and r.r_carries < 1:
                    names.remove("yardsPerCarry")
                role = {k: float(r["r_" + k]) for k in names}
                if pos == "RB":
                    other = f[(f.team == r.team) & (f.id != r.id)].r_carries.sum()
                    other += max(
                        0,
                        r.rush_att / max(r.u_proj_carry_share, 0.001)
                        - f[f.team == r.team].rush_att.sum(),
                    )
                    role["share"] = float(
                        role["carries"] / max(1, other + role["carries"])
                    )
                    depth = report.get(r.id, [])
                    if len(depth) > 2 and isinstance(depth[2], (int, float)):
                        role["depth"] = depth[2]
                    if np.isfinite(r.u_starts_5):
                        role["priorStartRate"] = float(r.u_starts_5)
                    teammates = f[
                        (f.team == r.team) & (f.id != r.id) & (f.rush_att >= 2)
                    ]
                    if (
                        (teammates.u_days_since_play >= 21)
                        & (teammates.u_days_since_play < 180)
                    ).any():
                        role["returningPeer"] = True
                out["v3Role"] = role
            result[r.id] = out
    return result


def alert(row, sleeper, independent, baseline, optimized):
    if "v3" not in row:
        return {}
    estimates = {
        "Sleeper": sleeper,
        "Independent": independent,
        "Current": baseline,
        "Optimized": optimized,
        "Typical": row.get("typical"),
        "Adjusted Sleeper": row.get("sleeperMedian"),
        "V2": row.get("v2"),
        "V3": row["v3"],
    }
    valid = {
        k: float(v) for k, v in estimates.items() if v is not None and np.isfinite(v)
    }
    low = min(valid, key=valid.get)
    high = max(valid, key=valid.get)
    if valid[high] - valid[low] < 5:
        return {}
    reason = (
        "Projections differ by at least 5 PPR. Check role, injury news and assumptions."
    )
    if "share" in row.get("v3Role", {}):
        reason = "Review the backfield split. The first snap alone does not determine carry share."
    return {
        "v3Alert": dict(
            low=valid[low],
            high=valid[high],
            lowModel=low,
            highModel=high,
            reason=reason,
        )
    }
