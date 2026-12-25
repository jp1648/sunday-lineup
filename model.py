from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import gamma

from data import C, D, ppr_rules, read
from lineup import points
from usage import (
    changes,
    estimate,
    pool,
    inside_five,
    rb_errors,
    promotion,
    play_chance,
)
from feeds import snapshot, penalty

P = read("players")[0]
for info in P.values():
    if info[3] == "Travis Hunter":
        info[0] = "WR"
POS = list(C["shape"])
G = pd.read_csv(D / "lines.csv", low_memory=False)
hist = pd.read_csv(D / "history.csv", dtype={"id": str}, low_memory=False)
hist = hist[(hist.season >= 2023) & hist.id.notna()].set_index(["season", "week", "id"])
H = hist.team.to_dict()
LOCAL = hist.league_points.to_dict()
GRID = np.linspace(-7, 7, 28001)
QUANT = {p: (gamma.ppf(ndtr(GRID), a) - a) / np.sqrt(a) for p, a in C["shape"].items()}


def projection(i, x, rules):
    if P[i][0] == "K":
        x = dict(x)
        x.setdefault("fgmiss", max(0, x.get("fga", 0) - x.get("fgm", 0)))
        x.setdefault("fgm_50_59", x.get("fgm_50p", 0))
        x.setdefault(
            "fgm_yds_over_30",
            max(
                0,
                x.get("fgm_yds", 0) - 30 * x.get("fgm", 0) + 5 * x.get("fgm_20_29", 0),
            ),
        )
    return points(x, rules)


@lru_cache(None)
def fit(y):
    rules = ppr_rules()
    err = {p: [] for p in POS}
    for w in range(1, 18):
        a = read(f"{y - 1}-{w}-stats")[0]
        for i, x in read(f"{y - 1}-{w}-projections")[0].items():
            if i not in P or P[i][0] not in POS or not a.get(i, {}).get("gp"):
                continue
            m = projection(i, x, rules)
            if m >= 4:
                actual = points(a[i], rules)
                local = LOCAL.get((y - 1, w, i))
                if (
                    local is not None
                    and P[i][0] in ("QB", "WR", "RB", "TE")
                    and abs(local - actual) < 0.005
                ):
                    actual = local
                err[P[i][0]].append(actual - m)
    return {p: np.std(v, ddof=1) for p, v in err.items()}


@lru_cache(None)
def individual(y):
    # Prior-season local errors, shrunk toward the position variance.
    # Use native Sleeper values if scoring or stat corrections differ.
    rules = ppr_rules()
    squared = {}
    for w in range(1, 18):
        for i, x in read(f"{y - 1}-{w}-projections")[0].items():
            if i not in P or P[i][0] not in ("QB", "RB", "WR", "TE"):
                continue
            key = (y - 1, w, i)
            if key not in LOCAL:
                continue
            actual = LOCAL[key]
            native = hist.at[key, "sleeper_league"]
            if np.isfinite(native) and abs(native - actual) > 0.005:
                actual = native
            m = projection(i, x, rules)
            if m >= 4:
                squared.setdefault(i, []).append((actual - m) ** 2)
    return {
        i: np.sqrt((sum(v) + 24 * fit(y)[P[i][0]] ** 2) / (24 + len(v)))
        for i, v in squared.items()
    }


def market(y, w):
    out = {}
    for g in G[(G.season == y) & (G.week == w) & (G.game_type == "REG")].itertuples():
        for t, o, s in [(g.home_team, g.away_team, 1), (g.away_team, g.home_team, -1)]:
            imp = (g.total_line + s * g.spread_line) / 2
            out[t] = (o, imp if np.isfinite(imp) else 22.0)
    return out


def best(rank, pos):
    # The same roster may be evaluated for many independent simulation rows.
    work = rank.copy()
    selected = np.zeros_like(rank, dtype=bool)
    for slot in C["slots"]:
        eligible = np.isin(pos, ["WR", "TE", "RB"] if slot == "FLEX" else [slot])
        if not eligible.any():
            continue
        choices = np.where(eligible, work, -np.inf)
        row = np.arange(len(work))
        col = choices.argmax(1)
        ok = np.isfinite(choices[row, col])
        selected[row[ok], col[ok]] = True
        work[row[ok], col[ok]] = -np.inf
    return selected


def refresh_backfields(saved, latest):
    """Use one projection vintage per RB room. Never transfer an omitted back twice."""
    def rooms(lines):
        result = {}
        for i, row in lines.items():
            if i in P and P[i][0] == "RB" and P[i][1] and row.get("rush_att", 0) > 0:
                result.setdefault(P[i][1], set()).add(i)
        return result

    old, new = rooms(saved), rooms(latest)
    changed = {team for team in new if new[team] != old.get(team, set())}
    updated = dict(saved)
    for i, (pos, team, *_) in P.items():
        if pos == "RB" and team in new:
            updated.pop(i, None)
            if i in latest:
                updated[i] = dict(latest[i])
    return updated, changed


class Week:
    def __init__(self, y, w, teams, rules, live=False, weight=None, *, latest=None):
        if {k: v for k, v in rules.items() if v} != ppr_rules():
            raise ValueError("Model requires configured full-PPR scoring")
        self.info = []
        self.live = live
        self.feed = snapshot() if live and (y, w) == (C["season"], C["week"]) else {}
        self.report = self.feed.get("injuries", {})
        self.ids = []
        self.blocks = []
        self.eff = []
        self.tags = []
        self.means = []
        self.teams = []
        self.opps = []
        self.pos = []
        self.active = []
        schedule = market(y, w)
        proj = read(f"{y}-{w}-projections")[0]
        saved = proj
        self.changed_rooms = set()
        if live and latest and (y, w) == (C["season"], C["week"]):
            proj, self.changed_rooms = refresh_backfields(saved, latest)
        self.projections = proj
        weight = C["market_weight"] if weight is None else weight
        for t in teams:
            start = len(self.ids)
            for i in sorted(t["players"]):
                if i not in P or P[i][0] not in POS:
                    continue
                pos, team, tag, _ = P[i]
                team = {"LAR": "LA", "WSH": "WAS"}.get(team, team)
                if not live:
                    team = H.get((y, w, i), team if pos == "DEF" else "unknown" + i)
                opp, imp = schedule.get(team, ("opp" + i, 22.0))
                m = projection(i, proj.get(i, {}), rules)
                delta = (
                    22 - schedule[opp][1]
                    if pos == "DEF" and opp in schedule
                    else imp - 22
                )
                pred, defense, games = estimate(y, w, i, pos, opp)
                missing = promotion(i, P, self.report, proj, games) if self.feed else []
                if pos == "RB" and defense:
                    split = rb_errors(y, w).get(opp)
                    if split:
                        stats = proj.get(i, {})
                        fraction = np.clip(
                            sum(
                                stats.get(k, 0) * v
                                for k, v in rules.items()
                                if k.startswith("rush")
                            )
                            / max(m, 0.01),
                            0,
                            1,
                        )
                        residual = (
                            fraction * split["rushing"]
                            + (1 - fraction) * split["receiving"]
                        )
                        defense = {
                            **defense,
                            **split,
                            "effect": 0.45 * defense["effect"] + 0.55 * residual,
                        }
                wx = self.feed.get(team, {})
                self.info.append(
                    {
                        "base": m,
                        "missing": missing,
                        "weather": wx,
                        "history_factor": C["role"]["promoted_history"]
                        if missing
                        else 1,
                        "carries": proj.get(i, {}).get("rush_att", 0),
                        "pred": pred,
                        "defense": defense,
                        "games": games,
                        "market": delta / 22,
                    }
                )
                self.means.append(m)
                self.active.append(
                    (i in proj or i in saved)
                    and (not live or team in schedule)
                    and i not in (t.get("reserve") or [])
                )
                self.tags.append(
                    self.report.get(i, [tag])[0] if live and pos != "DEF" else None
                )
                self.ids.append(i)
                self.teams.append(team)
                self.opps.append(opp)
                self.pos.append(pos)
            self.blocks.append(slice(start, len(self.ids)))
        self.pos = np.array(self.pos)
        self.pool = pool(proj, {P[k][1] for k in self.ids}) if live else {}
        if self.pool:
            from opportunities import profile

            for i, s in self.pool.items():
                if P[i][0] == "RB":
                    s["goal_att"] = inside_five(s, profile(y, w, i))
        self.means = self.forecast(market_weight=weight)
        self.active = np.array(self.active)
        self.sd = np.array(
            [individual(y).get(i, fit(y)[p]) for i, p in zip(self.ids, self.pos)]
        )
        self.games = pd.factorize(
            pd.Series([":".join(sorted(pair)) for pair in zip(self.teams, self.opps)])
        )[0]
        self.off = pd.factorize(
            pd.Series(
                [
                    o if p == "DEF" else t
                    for p, t, o in zip(self.pos, self.teams, self.opps)
                ]
            )
        )[0]

    def chance(self, i):
        tag, body, _, practice = self.report.get(i, [P[i][2], None, None, None])
        return (
            play_chance(tag, body, practice) if self.live and P[i][0] != "DEF" else 1.0
        )

    def weather_factor(self, wind=None):
        factors = []
        for pos, t, x in zip(self.pos, self.teams, self.info):
            wx = x["weather"]
            if wind and t in wind:
                wx = {**wx, "wind": wind[t], "gust": None}
            factors.append(
                1 - penalty(wx) * {"RB": -0.15, "DEF": -0.25, "K": 1.3}.get(pos, 1)
            )
        return np.array(factors)

    def forecast(
        self,
        market_weight=C["market_weight"],
        usage_weight=C["adjustments"]["usage_weight"],
        defense_weight=C["adjustments"]["defense_weight"],
    ):
        out = []
        for x in self.info:
            m = x["base"]
            if x["pred"] is not None:
                m += usage_weight * x["history_factor"] * (x["pred"] - m)
            out.append(
                m
                * (
                    1
                    + market_weight
                    * x["market"]
                    * (C["role"]["promoted_market"] if x["missing"] else 1)
                )
                * (1 + defense_weight * x["defense"].get("effect", 0))
            )
        return np.array(out)

    def experience(self, teams):
        ratios = []
        for b, t in zip(self.blocks, teams):
            m = self.means[b]
            chosen = np.isin(self.ids[b], t["starters"])
            optimum = best(np.where(self.active[b], m, -np.inf)[None, :], self.pos[b])[
                0
            ]
            ratios.append(min(1, m[chosen].sum() / max(1, m[optimum].sum())))
        return np.array(ratios)

    def draw(
        self,
        rng,
        n,
        eff,
        bias,
        injured=None,
        hazard=None,
        persistent=None,
        availability=1.0,
        scale=1.0,
        corr=1.0,
        raw=False,
    ):
        shape = (n, len(self.ids))
        hazard = C["hazard"] if hazard is None else hazard
        persistent = C["persistent"] if persistent is None else persistent
        chance = np.array([self.chance(i) for i in self.ids])
        chance = 1 - (1 - chance) * availability
        uniforms = rng.random(shape)
        available = self.active & (uniforms < chance)
        if injured is not None:
            available &= ~injured
        means = np.broadcast_to(self.means * self.weather_factor(), shape)
        if self.live and not raw:
            loads = {
                k: available[:, j].astype(float)
                for j, k in enumerate(self.ids)
                if k in self.pool
            }
            for k in sorted(self.pool):
                if k not in loads and self.chance(k) < 1:
                    prob = self.chance(k)
                    loads[k] = (rng.random(n) < 1 - (1 - prob) * availability).astype(
                        float
                    )
            if loads:
                means = means + changes(
                    self.ids,
                    self.pool,
                    loads,
                    C["adjustments"]["carry_transfer"],
                    C["adjustments"]["target_transfer"],
                )
        # Managers observe availability, but never the simulated box score.
        start = np.zeros(shape, bool)
        noise = rng.standard_normal(shape)
        for j, b in enumerate(self.blocks):
            rank = means[:, b] + noise[:, b] * min(6, 30 * (1 - eff[j]))
            start[:, b] = best(np.where(available[:, b], rank, -np.inf), self.pos[b])
        p = self.pos

        def factor(index):
            return rng.standard_normal((n, index.max() + 1))[:, index]

        game = np.where(p == "DEF", -0.16, 0.18) * corr
        offense = (
            np.select(
                [p == "QB", p == "DEF", p == "K"], [0.64, -0.55, 0.15], default=0.36
            )
            * corr
        )
        touch = (
            np.select([p == "RB", np.isin(p, ["WR", "TE"])], [-0.48, 0.35], default=0.0)
            * corr
        )
        z = (
            game * factor(self.games)
            + offense * factor(self.off)
            + touch * factor(self.off)
        )
        # A centered vector has negative pairwise covariances within a position group.
        extra = np.zeros(len(p))
        for ix in np.unique(self.off):
            for group in [("WR", "TE"), ("RB",)]:
                cols = np.flatnonzero((self.off == ix) & np.isin(p, group))
                k = len(cols)
                if k < 2:
                    continue
                u = rng.standard_normal((n, k))
                load = 0.56 * corr
                z[:, cols] += (
                    load * (u - u.mean(1, keepdims=True)) * np.sqrt(k / (k - 1))
                )
                extra[cols] = load**2
        z += np.sqrt(1 - game**2 - offense**2 - touch**2 - extra) * rng.standard_normal(
            shape
        )
        z = np.sqrt(1 - persistent**2) * z + persistent * bias
        index = np.clip(np.rint((z + 7) * 2000).astype(int), 0, len(GRID) - 1)
        for pos in POS:
            ix = p == pos
            z[:, ix] = QUANT[pos][index[:, ix]]
        event = rng.random(shape)
        fraction = rng.random(shape)
        if raw:
            return uniforms, noise, self.sd * z, event, fraction
        hit = (event < hazard) & available & (p != "DEF")
        scores = (means + scale * self.sd * z) * np.where(hit, fraction, 1.0)
        scores = np.maximum(scores, np.where(p == "DEF", -4, -2))
        cents = np.rint(scores * 100) * start
        return np.column_stack([cents[:, b].sum(1) for b in self.blocks]), hit
