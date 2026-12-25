"""Compare market-assisted and projection-free PPR estimates on identical games."""

import json
import re

import numpy as np
import pandas as pd

from data import C, D, ppr_rules, read
from lineup import points
from market_lab import observations, schedule
from model import GRID, QUANT, H, Week
from precision import paired
from stat_props import POSITIONS, forecast, history

STATS = {
    "rushing_yards": "rush_yd",
    "receiving_yards": "rec_yd",
    "receptions": "rec",
    "passing_yards": "pass_yd",
}
KEY = ["season", "week", "id", "team"]
ALIAS = {"WSH": "WAS", "JAC": "JAX", "LAR": "LA"}
LIMIT = {
    "receptions": 25,
    "passing_yards": 600,
    "rushing_yards": 300,
    "receiving_yards": 300,
}


def hardrock(folder):
    """Read only displayed closing lines. No invented quote timestamps."""
    items = []
    for file in sorted(folder.glob("*.json")):
        log = json.loads(file.read_text())
        k = log["market"]
        if k not in STATS:
            continue
        for period, opponent, quote in log["lines"]:
            m = re.fullmatch(r"(202[456]) W(\d+)", period)
            price = re.fullmatch(r"(\d+(?:\.\d+)?)(?:\s+[+−-]\d+)?", quote.strip())
            if not m or not price or not 0 < float(price[1]) <= LIMIT[k]:
                continue
            opp = opponent.split()[-1]
            items.append(
                (
                    int(m[1]),
                    int(m[2]),
                    log["gsis"],
                    ALIAS.get(opp, opp),
                    k,
                    float(price[1]),
                )
            )
    frame = pd.DataFrame(
        items, columns=["season", "week", "gsis_id", "opp", "market", "line"]
    )
    links = (
        pd.read_csv(D / "ids.csv", dtype=str, usecols=["gsis_id", "sleeper_id"])
        .dropna()
        .drop_duplicates()
    )
    links = links[
        ~links.gsis_id.duplicated(False) & ~links.sleeper_id.duplicated(False)
    ]
    frame = frame.merge(links, on="gsis_id", validate="many_to_one").rename(
        columns={"sleeper_id": "id"}
    )
    frame = frame.merge(
        schedule()[["season", "week", "opp", "team"]],
        on=["season", "week", "opp"],
        validate="many_to_one",
    )
    return frame.pivot(index=KEY, columns="market", values="line").reset_index()


def cases():
    import enhanced
    from evaluate import forecasts

    frame = enhanced.history()
    frame = frame[frame.pos.isin(POSITIONS)].copy()
    hist = history()
    # The flat history archive ends a week before the local weekly supplement.
    for week in range(
        int(frame.loc[frame.season == C["season"], "week"].max()) + 1, C["week"]
    ):
        year = C["season"]
        week_data = hist[(hist.season == year) & (hist.week == week)]
        if week_data.empty:
            continue
        slate = week_data.set_index("id").team.to_dict()
        H.update({(year, week, i): team for i, team in slate.items()})
        extra = pd.DataFrame(forecasts(year, week)).rename(columns={"player": "id"})
        extra["team"] = extra.id.map(slate)
        frame = pd.concat(
            [frame, extra[(extra.engine == "benchmark") & extra.pos.isin(POSITIONS)]],
            ignore_index=True,
        )
    frame = frame[KEY + ["pos", "actual", "sleeper"]].reset_index(drop=True)
    rules = ppr_rules()
    local = forecast(frame)
    frame["local"] = local.local
    for col in STATS.values():
        frame["db_" + col] = local[col]
    for (y, w), part in frame.groupby(["season", "week"]):
        projected = read(f"{y}-{w}-projections")[0]
        actual = read(f"{y}-{w}-stats")[0]
        for source, col in [(actual, "actual"), (projected, "sleeper")]:
            calc = part.id.map(lambda i: points(source[i], rules))
            if not np.allclose(calc, part[col], atol=0.005):
                raise ValueError(f"{col} scoring mismatch {y} {w}")
        for col in STATS.values():
            frame.loc[part.index, "sl_" + col] = part.id.map(
                lambda i: projected[i].get(col, np.nan)
            )
        model = Week(y, w, [{"players": part.id.tolist()}], rules)
        rng = np.random.default_rng([C["seed"], y, w])
        n = C["simulations"]
        means = {}
        for j, i in enumerate(model.ids):
            z = np.clip(
                np.rint((rng.standard_normal(n) + 7) * 2000).astype(int),
                0,
                len(GRID) - 1,
            )
            raw = np.maximum(
                model.means[j] + model.sd[j] * QUANT[model.pos[j]][z], -2.0
            )
            raw *= np.where(rng.random(n) < C["hazard"], rng.random(n), 1.0)
            means[i] = np.rint(raw * 100).mean() / 100
        frame.loc[part.index, "current"] = part.id.map(means)
        print(y, w, len(part), flush=True)
    if frame.current.isna().any():
        raise ValueError("Missing baseline")
    frame.to_csv(D / "prop-cases.csv", index=False)


def apply(frame, lines):
    """Replace only covered components. All other scoring categories retain the base."""
    g = frame.merge(lines, on=KEY, how="left", validate="one_to_one")
    rules = ppr_rules()
    gaps = {}
    for source in ("sl", "db"):
        diffs = []
        for k, col in STATS.items():
            if k in g:
                diffs.append((g[k] - g[source + "_" + col]) * rules[col])
        gaps[source] = pd.concat(diffs, axis=1).sum(axis=1, min_count=1)
    g["matched"] = gaps["sl"].notna()
    delta = 0.25 * gaps["sl"].fillna(0).clip(-6, 6)
    g["sleeper_props"] = g.sleeper + delta
    g["current_props"] = g.current + delta
    g["local_props"] = g.local + gaps["db"].fillna(0)
    g["local_quarter"] = g.local + 0.25 * gaps["db"].fillna(0).clip(-6, 6)
    return g


def walk_forward(g):
    """Learn one weight for the league on earlier seasons, with no intercept."""
    result = {}
    for y in sorted(g.season.unique()):
        train = g[(g.season < y) & g.matched]
        test = g[(g.season == y) & g.matched].copy()
        if train.empty or test.empty:
            continue
        gap = 4 * (train.current_props - train.current)
        weights = np.linspace(0, 1, 21)
        losses = [
            (train.current + w * gap - train.actual).abs().mean() for w in weights
        ]
        w = float(weights[np.argmin(losses)])
        test["calibrated"] = test.current + w * 4 * (test.current_props - test.current)
        full = g[g.season == y].copy()
        full["calibrated"] = full.current + w * 4 * (full.current_props - full.current)
        result[str(y)] = dict(
            weight=w,
            n_train=len(train),
            vs_sleeper=paired(test, test.sleeper, test.calibrated),
            all_eligible=paired(full, full.sleeper, full.calibrated),
            vs_current=paired(test, test.current, test.calibrated),
            vs_fixed=paired(test, test.current_props, test.calibrated),
        )
    return result


def score(g):
    data = {}
    for season, t in [*g.groupby("season"), ("pooled", g)]:
        if not len(t):
            continue
        t = t.copy()
        t["week"] = t.season * 100 + t.week
        models = {
            k: paired(t, t.sleeper, t[k])
            for k in (
                "current",
                "sleeper_props",
                "current_props",
                "local",
                "local_props",
                "local_quarter",
            )
        }
        data[str(season)] = dict(
            n=len(t),
            weeks=t.week.nunique(),
            players=t.id.nunique(),
            matched=int(t.matched.sum()),
            models=models,
            vs_current=paired(t, t.current, t.current_props),
            vs_local=paired(t, t.local, t.local_props),
        )
        print(
            season,
            len(t),
            int(t.matched.sum()),
            round(models["current"]["mae0"], 4),
            *[round(v["mae"], 4) for v in models.values()],
            models["current_props"]["ci"],
        )
    return data


def rosters(g):
    league = set()
    mine = set()
    started = set()
    for y, w in g.groupby(["season", "week"]).groups:
        key = f"{y}-{w}-match"
        if not (D / (key + ".csv")).exists() or not (D / f"{y}.csv").exists():
            continue
        me = read(str(y))[0].get("mine")
        for team in read(key):
            players = {(y, w, i) for i in team.get("players") or []}
            league.update(players)
            if me is not None and str(team.get("roster_id")) == str(me):
                mine.update(players)
                started.update((y, w, i) for i in team.get("starters") or [])
    keys = pd.MultiIndex.from_frame(g[["season", "week", "id"]])
    return {
        name: score(g[keys.isin(ids)])
        for name, ids in [("rostered", league), ("mine", mine), ("started", started)]
        if ids
    }


def replay():
    frame = pd.read_csv(D / "prop-cases.csv", dtype={"id": str}).dropna(subset="local")
    closing = hardrock(D / "hardrock-logs")
    path = D / "market-props-expanded.csv"
    raw = pd.read_csv(
        path if path.exists() else D / "market-props.csv", dtype={"id": str}
    )
    stamp = observations(raw, schedule(), pd.Timestamp.now(tz="UTC"))[KEY + list(STATS)]
    combined = stamp.set_index(KEY).combine_first(closing.set_index(KEY)).reset_index()
    report = {}
    captured = observations(
        raw[raw.timestamp_type == "captured"] if "timestamp_type" in raw else raw,
        schedule(),
        pd.Timestamp.now(tz="UTC"),
    )[KEY + list(STATS)]
    for label, lines in [
        ("captured", captured),
        ("dated", stamp),
        ("closes", closing),
        ("combined", combined),
    ]:
        g = apply(frame, lines)
        print(label)
        report[label] = score(g[g.matched])
        if label == "combined":
            print("All eligible")
            report["all"] = score(g)
            report.update(rosters(g))
            report["walk"] = walk_forward(g)
            g["calibrated"] = np.nan
            for y, entry in report["walk"].items():
                use = g.season == int(y)
                g.loc[use, "calibrated"] = g.current[use] + 4 * entry["weight"] * (
                    g.current_props[use] - g.current[use]
                )
            report["walk_rosters"] = rosters(
                g.dropna(subset="calibrated").assign(
                    current_props=lambda s: s.calibrated
                )
            )
            report["position"] = {p: score(s) for p, s in g[g.matched].groupby("pos")}
            g.to_csv(D / "prop-comparison.csv", index=False)
    summary = {
        k: {
            y: {
                **{key: v[key] for key in ["n", "weeks", "matched"]},
                "sleeper": v["models"]["current"]["mae0"],
                **{name: score["mae"] for name, score in v["models"].items()},
            }
            for y, v in report[k].items()
        }
        for k in ("combined", "dated", "captured", "all")
    }
    summary["walk"] = report["walk"]
    (D / "prop-audit.json").write_text(json.dumps(summary, allow_nan=False))
    (D / "prop-report.json").write_text(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    cases()
    replay()
