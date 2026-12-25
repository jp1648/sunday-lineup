"""Challenger. Sample shared NFL opportunities before scoring fantasy points."""

import zlib
from collections import defaultdict
from functools import lru_cache

import numpy as np

from data import C, ppr_rules, read
from model import P, market
from feeds import penalty
from usage import inside_five
from opportunities import context, profile


@lru_cache(3)
def projections(y, w):
    return read(f"{y}-{w}-projections")[0]


def rng_for(seed, key):
    return np.random.default_rng([seed, zlib.crc32(key.encode())])


def allocate(rng, budget, weights, expected):
    """Random shares, including a residual for untracked teammates."""
    remaining = budget.copy()
    if not weights:
        return {}
    total = sum(weights.values())
    residual = np.maximum(expected * 0.025, expected - total)
    shares = {
        k: rng.gamma(np.maximum(v * 2.8, 1e-6)) / 2.8 * (v > 0)
        for k, v in weights.items()
    }
    mass = sum(shares.values()) + rng.gamma(residual * 2.8) / 2.8
    out = {}
    for k, v in shares.items():
        out[k] = rng.binomial(remaining, np.clip(v / np.maximum(mass, 1e-10), 0, 1))
        remaining -= out[k]
        mass -= v
    return out


def simulate(m, y, w, volume, loads, settings, seed, weather=None, props=None):
    n, k = volume.shape
    weather = weather or {}
    props = props or {}
    proj = getattr(m, "projections", None) or projections(y, w)
    ctx = context(y, w)
    sched = market(y, w)
    rules = ppr_rules()
    groups = defaultdict(list)
    for j, t in enumerate(m.teams):
        if t in sched:
            groups[t].append(j)
    result = np.zeros((n, k))
    lines = [{} for _ in m.ids]
    zero = np.zeros(n, dtype=int)
    for t in list(groups):
        if any(m.pos[j] == "DEF" for j in groups[t]):
            groups.setdefault(sched[t][0], [])
    summary = {}
    by_team = defaultdict(list)
    for i in m.pool:
        by_team[P[i][1]].append(i)
    risk = settings["hazard"]
    for t, cols in groups.items():
        o, implied = sched[t]
        drives, passes, runs, pdef, rdef = ctx[t]
        rng = rng_for(seed, t)
        pace = rng_for(seed, ":".join(sorted([o, t])))
        wx = m.feed.get(t, {})
        if t in weather:
            wx = {**wx, "wind": weather[t], "gust": None}
        wind_penalty = penalty(wx)
        pdef *= settings["defense_weight"] / 0.35
        rdef *= settings["defense_weight"] / 0.35
        lead = (implied - sched[o][1]) / 2 + pace.normal(0, 7, n) * (1 if t < o else -1)
        possessions = (
            np.rint(drives + pace.normal(0, 1.25, n) + rng.normal(0, 0.9, n))
            .clip(6, 17)
            .astype(int)
        )
        plays = (
            possessions * 2 + rng.poisson(possessions * ((passes + runs) / drives - 2))
        ).clip(30, 95)
        qb = max(
            (j for j in cols if m.pos[j] == "QB"),
            key=lambda j: proj.get(m.ids[j], {}).get("pass_att", 0),
            default=None,
        )
        q = proj.get(m.ids[qb], {}) if qb is not None else {}
        qpass = q.get("pass_att", 0)
        expected_p = passes if qpass < 15 else 0.35 * passes + 0.65 * qpass
        rate = expected_p / (passes + runs) - 0.006 * lead - 0.18 * wind_penalty
        att = rng.binomial(plays, np.clip(rate, 0.25, 0.82))
        carries = plays - att
        market_factor = 1 + settings["market_weight"] * (implied - 22) / 22
        efficiency = rng.lognormal(-0.5 * 0.14**2, 0.14, n)
        skill = [j for j in cols if m.pos[j] in ("WR", "TE", "RB", "QB")]
        x = {j: proj.get(m.ids[j], {}) for j in cols}
        prof = {j: profile(y, w, m.ids[j]) for j in skill}
        transfer = {"rec_tgt": {}, "rush_att": {}, "goal_att": {}}
        peers = by_team.get(P[m.ids[cols[0]]][1], []) if cols else []
        qb_loss = 0.0
        for i in peers:
            if i not in loads or np.all(loads[i] == 1):
                continue
            if P[i][0] == "QB":
                qb_loss = qb_loss + 0.15 * (1 - loads[i]) * min(
                    1, proj[i].get("pass_att", 0) / 25
                )
                continue
            for field, share, positions in [
                ("rush_att", settings["carry_transfer"], ("RB",)),
                (
                    "goal_att",
                    settings.get("goal_transfer", C["role"]["goal_transfer"]),
                    ("RB",),
                ),
                ("rec_tgt", settings["target_transfer"], ("RB", "WR", "TE")),
            ]:
                amount = m.pool[i].get(field, 0) * share
                if not amount:
                    continue
                weight = {
                    z: m.pool[z].get(field, 0) * loads.get(z, 1.0)
                    for z in peers
                    if z != i and P[z][0] in positions
                }
                den = np.maximum(1e-8, sum(weight.values()))
                for j in skill:
                    if m.ids[j] in weight:
                        d = transfer[field]
                        d[j] = (
                            d.get(j, 0)
                            + amount * (1 - loads[i]) * weight[m.ids[j]] / den
                        )
        tw, rw = {}, {}
        health = {}
        for j in skill:
            s = x[j]
            h = prof[j]
            v = volume[:, j]
            health[j] = v * np.where(rng.random(n) < risk, rng.random(n), 1.0)
            for field, feat, weights in [
                ("rec_tgt", "targets", tw),
                ("rush_att", "carries", rw),
            ]:
                base = s.get(field, 0)
                if not base and j not in transfer[field]:
                    continue
                weight = (
                    settings["usage_weight"]
                    * m.info[j]["history_factor"]
                    * min(1, h.get("games", 0) / 5)
                )
                demand = (1 - weight) * base + weight * h.get(feat, base)
                if (
                    field == "rec_tgt"
                    and m.pos[j] in ("WR", "TE")
                    and m.ids[j] in props
                    or field == "rush_att"
                    and m.pos[j] == "RB"
                    and m.ids[j] in props
                ):
                    demand = 0.65 * demand + 0.35 * props[m.ids[j]]
                factor = 1 + settings["defense_weight"] * m.info[j]["defense"].get(
                    "effect", 0
                )
                info = m.info[j]
                if "rushing" in info["defense"]:
                    kind = "rushing" if field == "rush_att" else "receiving"
                    factor = 1 + settings["defense_weight"] * (
                        0.5 * info["defense"]["effect"] + 0.5 * info["defense"][kind]
                    )
                scoring = market_factor
                if info["missing"]:
                    scoring = 1 + (market_factor - 1) * C["role"]["promoted_market"]
                    if field == "rush_att":
                        # A projected starter's carries already reflect expected game script.
                        scoring *= runs / max(
                            1,
                            passes
                            + runs
                            - expected_p
                            + 0.003 * (implied - sched[o][1]) * (passes + runs),
                        )
                weights[j] = np.maximum(
                    0,
                    (demand * health[j] + transfer[field].get(j, 0)) * factor * scoring,
                )
                if field == "rec_tgt":
                    snap = h.get("snap", 0.7)
                    routes = rng.binomial(
                        att,
                        np.clip(
                            (0.55 * snap + 0.45 * min(0.98, base / 7 + 0.2))
                            * health[j],
                            0,
                            1,
                        ),
                    )
                    lines[j]["routes"] = routes
                    weights[j] *= (routes + 1) / (
                        att
                        * (0.55 * snap + 0.45 * min(0.98, base / 7 + 0.2))
                        * health[j]
                        + 1
                    )
        picks = rng.binomial(
            att, min(0.1, q.get("pass_int", 0.72) / max(qpass, 15) if qpass else 0.022)
        )
        targets = allocate(rng, att - picks, tw, expected_p * 0.96)
        rush = allocate(rng, carries, rw, runs)
        caught = zero.copy()
        yards = zero.copy()
        touchdowns = zero.copy()
        ground = zero.copy()
        lost = zero.copy()
        used = zero.copy()
        for j in skill:
            h = prof[j]
            s = x[j]
            line = lines[j]
            tg = np.minimum(targets.get(j, zero), line.get("routes", zero))
            used += tg
            catch_rate = (s.get("rec", 0) + 0.65) / (s.get("rec_tgt", 0) + 1)
            rec = rng.binomial(
                tg,
                np.clip(
                    catch_rate * (1 - wind_penalty * 0.4) * (1 - qb_loss * 0.5),
                    0.1,
                    0.98,
                ),
            )
            ypc = (s.get("rec_yd", 0) + 10) / (s.get("rec", 0) + 1)
            depth = h.get("air", 8)
            ypc = 0.88 * ypc + 0.12 * np.clip(5 + depth * 0.68, 5, 20)
            ry = np.rint(
                rng.gamma(rec * 1.35, ypc / 1.35)
                * efficiency
                * (1 + pdef * 0.45)
                * (1 - wind_penalty)
                * (1 - qb_loss * 0.5)
            ).astype(int)
            rz = (h.get("red", 0) + 1) / (h.get("targets", 0) * h.get("games", 0) + 10)
            rate = (
                (s.get("rec_td", 0) + 0.06)
                / (s.get("rec", 0) + 1)
                * np.clip(1 + 0.7 * (rz - 0.10), 0.8, 1.3)
            )
            rt = rng.binomial(np.minimum(ry, rec), np.clip(rate * efficiency, 0, 0.55))
            ca = rush.get(j, zero)
            ypa = (s.get("rush_yd", 0) + 4.2) / (s.get("rush_att", 0) + 1)
            cy = np.rint(
                rng.gamma(ca * 0.72, ypa / 0.72) * efficiency * (1 + rdef * 0.45)
            ).astype(int)
            # Goal-line attempts are a subset of carries, never extra touches.
            base_gl = inside_five(s, h)
            extra_gl = transfer["goal_att"].get(j, 0)
            attempts = s.get("rush_att", 0) + transfer["rush_att"].get(j, 0)
            chances = np.minimum(cy, ca)
            gl = rng.binomial(
                chances, np.clip((base_gl + extra_gl) / np.maximum(attempts, 1), 0, 1)
            )
            line["goal_att"] = gl
            conversion = C["role"]["goal_conversion"]
            # Back out the goal-line component already in the provider TD forecast.
            outside = max(0, s.get("rush_td", 0) + 0.032 - base_gl * conversion) / max(
                1, s.get("rush_att", 0) + 1 - base_gl
            )
            ct = rng.binomial(gl, np.clip(conversion * efficiency, 0, 0.85))
            ct += rng.binomial(chances - gl, np.clip(outside * efficiency, 0, 0.5))
            fum = rng.binomial(
                ca + rec,
                np.clip(
                    (s.get("fum_lost", 0) + 0.03)
                    / (s.get("rush_att", 0) + s.get("rec", 0) + 6),
                    0,
                    0.1,
                ),
            )
            line.update(
                rec_tgt=tg,
                rec=rec,
                rec_yd=ry,
                rec_td=rt,
                rush_att=ca,
                rush_yd=cy,
                rush_td=ct,
                fum_lost=fum,
            )
            caught += rec
            yards += ry
            touchdowns += rt
            ground += ct
            lost += fum
        # Remaining passes go to receivers outside the modeled roster.
        remaining = att - picks - used
        rate = q.get("pass_cmp", 0) / qpass if qpass else 0.63
        other = rng.binomial(
            remaining,
            np.clip(rate * (1 - wind_penalty * 0.4) * (1 - qb_loss * 0.5), 0.2, 0.9),
        )
        ypc = q.get("pass_yd", 0) / max(1, q.get("pass_cmp", 0)) if qpass else 10.8
        extra = np.rint(
            rng.gamma(other * 1.5, ypc / 1.5)
            * efficiency
            * (1 - wind_penalty)
            * (1 + pdef * 0.45)
        ).astype(int)
        touchdowns += rng.binomial(
            np.minimum(extra, other),
            np.clip(
                q.get("pass_td", 1.45)
                / max(1, q.get("pass_cmp", 21))
                * efficiency
                * market_factor,
                0,
                0.3,
            ),
        )
        if qb is not None:
            share = np.minimum(1.0, health[qb] * min(1, qpass / 15))
            for key, v in [
                ("pass_att", att),
                ("pass_cmp", caught + other),
                ("pass_yd", yards + extra),
                ("pass_td", touchdowns),
                ("pass_int", picks),
            ]:
                lines[qb][key] = np.rint(v * share).astype(int)
            lines[qb]["fum_lost"] += rng.binomial(lines[qb]["pass_att"], 0.004)
        rest = carries - sum(rush.values(), start=zero.copy())
        ground += rng.binomial(
            rest, np.clip(0.033 * market_factor * efficiency, 0, 0.2)
        )
        td = touchdowns + ground
        kicks = next((j for j in cols if m.pos[j] == "K"), None)
        ka = x[kicks] if kicks is not None else {}
        tries = rng.binomial(
            np.maximum(0, possessions - td),
            np.clip(ka.get("fga", 2.1) / max(4, drives - 2.4), 0, 0.7),
        )
        made = rng.binomial(
            tries,
            np.clip(
                ka.get("fgm", 1.8) / max(0.01, ka.get("fga", 2.1)) - wind_penalty,
                0.3,
                0.995,
            ),
        )
        xp = rng.binomial(td, 0.91)
        good = rng.binomial(xp, 0.95)
        if kicks is not None:
            mult = (volume[:, kicks] > rng.random(n)) * (rng.random(n) >= risk * 0.5)
            bonus = np.rint(rng.gamma(made * 1.4, 7.1)).astype(int)
            lines[kicks] = {
                "fgm": made * mult,
                "fgmiss": (tries - made) * mult,
                "fgm_yds_over_30": bonus * mult,
                "xpm": good * mult,
                "xpmiss": (xp - good) * mult,
            }
        summary[t] = (6 * td + good + 3 * made, picks, lost, att)
    for j, i in enumerate(m.ids):
        if m.pos[j] == "DEF" and m.opps[j] in summary:
            allowed, ints, fumbles, attempts = summary[m.opps[j]]
            rng = rng_for(seed, i + "def")
            s = proj.get(i, {})
            sacks = rng.binomial(attempts, min(0.2, s.get("sack", 2.5) / 33))
            recovered = fumbles + rng.poisson(0.27, n)
            line = {
                "sack": sacks,
                "int": ints,
                "fum_rec": recovered,
                "ff": recovered + rng.poisson(0.35, n),
                "def_td": rng.binomial(recovered + ints, 0.10),
                "safe": rng.binomial(1, 0.035, size=n),
                "blk_kick": rng.binomial(1, 0.055, size=n),
            }
            for key, lo, hi in [
                ("0", 0, 0),
                ("1_6", 1, 6),
                ("7_13", 7, 13),
                ("14_20", 14, 20),
                ("28_34", 28, 34),
                ("35p", 35, 999),
            ]:
                line["pts_allow_" + key] = ((allowed >= lo) & (allowed <= hi)).astype(
                    int
                )
            lines[j] = {k: v * (volume[:, j] > 0) for k, v in line.items()}
        result[:, j] = sum(v * rules[k] for k, v in lines[j].items() if k in rules)
    return np.rint(result * 100), lines


def team_draw(m, y, w, rng, n, eff, bias, injured=None, weight=None):
    """Lineups are chosen before the stat lines. Unknown historical teams use v1."""
    from model import best

    params = {
        **C["adjustments"],
        "market_weight": C["market_weight"] if weight is None else weight,
        "hazard": 0.0,
    }
    shape = (n, len(m.ids))
    chances = np.array([m.chance(i) for i in m.ids])
    available = (rng.random(shape) < chances) & m.active
    if injured is not None:
        available &= ~injured
    loads = {i: available[:, j].astype(float) for j, i in enumerate(m.ids)}
    for i in sorted(m.pool):
        if i not in loads and m.chance(i) < 1:
            loads[i] = (rng.random(n) < m.chance(i)).astype(float)
    from usage import changes

    mu = m.means + changes(
        m.ids, m.pool, loads, params["carry_transfer"], params["target_transfer"]
    )
    rank = np.where(available, mu, -np.inf)
    start = np.zeros(shape, dtype=bool)
    noise = rng.standard_normal(shape)
    for j, b in enumerate(m.blocks):
        start[:, b] = best(
            rank[:, b] + noise[:, b] * min(6, 30 * (1 - eff[j])), m.pos[b]
        )
    hit = available & (m.pos != "DEF") & (rng.random(shape) < C["hazard"])
    volume = available * np.where(hit, rng.random(shape), 1.0)
    # A season-level workload multiplier is shared across rounds.
    sd = C["persistent"] * 0.25
    volume *= np.exp(sd * bias - 0.5 * sd**2)
    pts, _ = simulate(m, y, w, volume, loads, params, int(rng.integers(2**31)))
    if not m.live:
        missing = [j for j, t in enumerate(m.teams) if t not in market(y, w)]
        if missing:
            _, _, z, _, _ = m.draw(rng, n, eff, bias, raw=True)
            pts[:, missing] = np.rint(
                np.maximum(-2, m.means[missing] + z[:, missing])
                * 100
                * volume[:, missing]
            )
    return np.column_stack([(pts[:, b] * start[:, b]).sum(1) for b in m.blocks]), hit
