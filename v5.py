"""V5 conditional full-PPR estimates. No training dependencies at runtime."""

import json
from functools import lru_cache
import zlib
import numpy as np
from data import D, C
import v3

FILE = "v5-fit.json"
# Market medians are generally below Sleeper means. Translate only the
# departure from a conventional median discount, in league PPR units.
LINES = {
    "QB": [("passing_yards", "pass_yd", 0.04, 0, 1)],
    "RB": [
        ("rushing_yards", "rush_yd", 0.1, 0.5, 0.5),
        ("receiving_yards", "rec_yd", 0.1, 0.2, 0.8),
        ("receptions", "rec", 1.0, 0, 1),
    ],
    "WR": [
        ("receiving_yards", "rec_yd", 0.1, 0.6, 0.7),
        ("receptions", "rec", 1.0, 0, 0.9),
    ],
    "TE": [
        ("receiving_yards", "rec_yd", 0.1, 0.4, 0.6),
        ("receptions", "rec", 1.0, 0, 0.4),
    ],
}


def market(r, quotes=None, changed=False):
    if changed:
        return 0.0, []
    delta = 0.0
    used = []
    for key, field, value, offset, weight in LINES.get(r["pos"], []):
        line = (
            r.get("market_" + key, np.nan)
            if quotes is None
            else quotes.get(key, np.nan)
        )
        base = r.get(field, np.nan)
        if not np.isfinite(line) or not np.isfinite(base) or base <= 0:
            continue
        delta += weight * ((line - base) * value + offset)
        used.append(key)
    return float(np.clip(delta, -4, 4)), used


def mix(pos, base, role, source):
    if pos == "K":
        return 0.6 * source + 0.25 * role + 0.15 * base
    if pos == "QB":
        return 0.5 * source + 0.5 * base
    if pos == "DEF":
        return 0.75 * base + 0.25 * role
    if pos == "TE":
        return base
    return 0.9 * base + 0.1 * role


def shift(row):
    # Low-weight workload disagreement and pass/run response to game script.
    if row["pos"] not in v3.SKILL:
        return 0.0

    def val(key, default=0):
        x = row.get(key, np.nan)
        return x if np.isfinite(x) else default

    usage = 0.42 * (val("r_carries", row["rush_att"]) - row["rush_att"]) + 1.45 * (
        val("r_targets", row["rec_tgt"]) - row["rec_tgt"]
    )
    late = val("s_team_trailing_pass", 0.60) - val("s_team_leading_pass", 0.50)
    script = val("s_trailing_share") - val("s_leading_share")
    role = val("s_third_share") + val("s_two_minute_share") + val("s_inside_five_share")
    return float(
        np.clip(
            0.09 * usage
            - 0.1 * val("market_margin") * script * late
            + 0.1 * (role - 0.3),
            -0.6,
            0.6,
        )
    )


def projection(r, base, role, quotes=None, changed=False):
    raw = mix(r["pos"], base, role, r["sleeper"])
    gap, used = market(r, quotes, changed)
    move = r.get("market_move", np.nan)
    movement = (
        float(np.clip(move, -2, 2)) * 0.08
        if used and np.isfinite(move) and quotes is None
        else 0.0
    )
    work = shift(r)
    return raw + gap + movement + work, dict(
        anchor=float(raw), market=gap, move=movement, work=work, lines=used
    )


@lru_cache(maxsize=1)
def artifact():
    path = D / FILE
    if not path.exists():
        return None
    model = json.loads(path.read_text())
    if model["year"] != C["season"] or model["through"] >= C["season"]:
        return None
    return model


def finite(r, key, default=0.0):
    value = r.get(key, np.nan)
    return float(value) if np.isfinite(value) else default


def simulate(r, mid, model, n=100000):
    """Conditional score distribution. Draw prior errors and evolving score margins."""
    pos = r["pos"]
    g = model["positions"][pos]
    tier = str(int(np.searchsorted(g["cuts"], mid)))
    rng = np.random.default_rng(
        [
            C["seed"],
            int(r["season"]),
            int(r["week"]),
            zlib.crc32(str(r["id"]).encode()),
            5,
        ]
    )
    noise = rng.choice(np.asarray(g[tier], dtype=float), size=n)
    # Widen the empirical range for volatile or sparsely observed roles.
    volatility = 1.0
    if pos in v3.SKILL:
        volatility += min(
            0.14,
            abs(finite(r, "u_snap_trend")) * 0.35 + finite(r, "u_return_gap") * 0.05,
        )
        volatility += 0.04 * max(0, 1 - finite(r, "u_history_size") / 5)
    noise *= volatility
    if pos in v3.SKILL + ("QB",):
        # A shared seeded game path, opposite margin for the two offenses.
        teams = sorted([r["team"], r["opp"]])
        path = np.random.default_rng(
            [
                C["seed"],
                int(r["season"]),
                int(r["week"]),
                zlib.crc32("/".join(teams).encode()),
            ]
        )
        sign = 1 if teams[0] == r["team"] else -1
        margin = np.zeros(n)
        spread = finite(r, "market_margin")
        lead = finite(r, "s_team_leading_pass", 0.51)
        trail = finite(r, "s_team_trailing_pass", 0.64)
        baseline = np.clip((lead + trail) / 2, 0.35, 0.8)
        # Opportunities shift with the simulated score entering each later quarter.
        pass_change = np.zeros(n)
        for quarter in (1, 2, 3):
            margin += spread / 4 + sign * path.standard_normal(n) * 6.8
            pass_change -= (
                np.tanh(margin / 10) * np.clip(trail - lead, -0.1, 0.4) * quarter / 16
            )
        targets = finite(r, "r_targets", r["rec_tgt"])
        carries = finite(r, "r_carries", r["rush_att"])
        pass_value = mid if pos == "QB" else 1.5 * targets
        rush_value = 0.43 * carries
        noise += pass_change * (pass_value / baseline - rush_value / (1 - baseline))
    lo, center, hi = np.percentile(noise, [20, 50, 80])
    floor = {"DEF": -4, "K": -10, "QB": -20}.get(pos, -2)
    return np.maximum(floor, [mid + lo - center, mid, mid + hi - center]).tolist()


def predict(r, base, role, changed=False):
    spec = artifact()
    if spec is None or r is None or base is None:
        return {}
    mid, parts = projection(r, base, role, changed=changed)
    band = simulate(r, mid, spec)
    return dict(v5=band[1], v5Range=band, v5Parts=parts)
