"""Offline, prior-only conditional quantiles for league PPR skill positions."""

import json

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import linear_sum_assignment

import component_replay
import enhanced
from components import KEY, POSITIONS
from data import C, D, read
from precision import paired
from v2_runtime import conditions, recent

LEVELS = np.array([0.2, 0.5, 0.8])
BASES = [
    "sleeper",
    "current",
    "independent",
    "event",
    "enhanced",
    "optimized",
    "typical",
    "median_only",
]
QUANT = ["floor", "v2", "ceiling"]


def prepare(preview=False):
    raw = component_replay.history()
    upcoming = (C["season"], C["week"])
    if preview:
        import app
        from components import inputs, slate

        if not app.refresh_projections():
            raise ValueError("No current Sleeper projections")
        future = inputs(slate(*upcoming, app.P, app.latest_lines)).assign(played=False)
        raw = pd.concat([raw, future], ignore_index=True)
    extras = []
    rosters = {}
    for y, w in raw.groupby(["season", "week"]).groups:
        if y not in rosters:
            rosters[y] = pd.read_csv(
                D / f"roster_weekly_{y}.csv",
                usecols=["week", "sleeper_id", "years_exp"],
                dtype={"sleeper_id": str},
            )
        roster = rosters[y]
        exp = roster[roster.week == w].set_index("sleeper_id").years_exp.to_dict()
        lines = (
            app.latest_lines
            if preview and (y, w) == upcoming
            else read(f"{y}-{w}-projections")[0]
        )
        for i, line in lines.items():
            extras.append((y, w, i, exp.get(i), line.get("rush_att", 0)))
    extra = pd.DataFrame(
        extras, columns=["season", "week", "id", "experience", "rush_att"]
    )
    x = raw.merge(extra, on=KEY[:3], validate="one_to_one").merge(
        conditions(), on=["season", "week", "team"], validate="many_to_one"
    )
    x["room_volume"] = (
        x.groupby(["season", "week", "team", "pos"]).sleeper.transform("sum")
        - x.sleeper
    )
    x["touches"] = x.rec_tgt + x.rush_att
    x["touch_share"] = x.touches / x.groupby(
        ["season", "week", "team"]
    ).touches.transform("sum").clip(lower=1)
    x = recent(x)
    x = x[x.sleeper >= 4].reset_index(drop=True)
    print("Pregame context", len(x), flush=True)
    context, _ = enhanced.design(x[enhanced.INPUTS])
    x = pd.concat([x, context], axis=1)
    x["calendar_week"] = x.week
    x["target_share_change"] = x.route_target_share_1 - x.route_target_share_5
    x["position_rb"] = x.pos.eq("RB").astype(int)
    x["position_te"] = x.pos.eq("TE").astype(int)
    x["market_gap"] = 4 * x.market_delta
    # Explicit allow-list. No outcome, player ID or postgame status is a predictor.
    columns = [
        "sleeper",
        "position_rb",
        "position_te",
        "rec_tgt",
        "rec",
        "rec_yd",
        "rec_td",
        "rush_att",
        "rush_yd",
        "rush_td",
        "competition",
        "zone_td",
        "local_rec_tgt",
        "local_rec",
        "local_rec_yd",
        "local_rush_yd",
        "calendar_week",
        "experience",
        "venue_temp",
        "venue_wind",
        "late",
        "rest",
        "home",
        "room_volume",
        "touches",
        "touch_share",
        "games",
        "gap",
        "role_change",
        "target_change",
        "rush_change",
        "emerging",
        "defense",
        "volatility",
        "past_error_2",
        "past_error_6",
        "past_abs_error_6",
        "past_actual_2",
        "past_actual_6",
        "coverage_unit_ypt",
        "coverage_front_pressure",
        "coverage_line_continuity",
        "coverage_opponent_hit_rate",
        "coverage_opponent_yards_per_rush",
        "market_total",
        "market_margin",
        "market_team_total",
        "market_gap",
        "market_move",
        "market_books",
        "route_target_share_5",
        "route_snap_share_5",
        "target_share_change",
        "injury_previous_out",
        "injury_previous_questionable",
        "injury_current_known",
        "injury_current_questionable",
        "injury_current_limited",
        "injury_current_dnp",
        "script_missing_teammate_work",
        "script_pace",
        "script_pass_rate",
        "script_trailing_pass_rate",
    ]
    data = x.loc[x.played, KEY + ["actual"] + columns].reset_index(drop=True)
    if preview:
        now = x[(x.season == upcoming[0]) & (x.week == upcoming[1])]
        now[KEY + columns].to_csv(D / "v2-upcoming.csv", index=False)
    data.to_csv(D / "v2-inputs.csv", index=False)
    print("Replay sample", data.groupby("season").size().to_dict(), flush=True)
    return data


def split(data, year):
    train = data[data.season < year].copy()
    test = data[data.season == year].copy()
    if train.empty or test.empty or train.season.max() >= test.season.min():
        raise ValueError("Invalid season boundary")
    return train, test


def fit_model(train, depth, iterations):
    cols = [c for c in train if c not in KEY + ["actual"]]
    if any(c.startswith(("actual", "injury_final")) for c in cols):
        raise ValueError("Postgame features forbidden")
    scale = np.sqrt(train.sleeper + 4)
    fit = CatBoostRegressor(
        loss_function="MultiQuantile:alpha=0.2,0.5,0.8",
        iterations=iterations,
        depth=depth,
        random_seed=C["seed"],
        thread_count=4,
        learning_rate=0.05,
        allow_writing_files=False,
        verbose=False,
        l2_leaf_reg=8,
        bootstrap_type="No",
    )
    fit.fit(train[cols], (train.actual - train.sleeper) / scale, sample_weight=scale)
    return fit


def quantiles(train, test, depth, iterations):
    """Predict errors relative to the pregame line, with scale increasing with role."""
    if train.season.max() >= test.season.min():
        raise ValueError("Evaluation season in training")
    fit = fit_model(train, depth, iterations)
    cols = fit.feature_names_
    pred = fit.predict(test[cols], thread_count=4)
    values = (
        test.sleeper.to_numpy()[:, None]
        + np.sqrt(test.sleeper.to_numpy()[:, None] + 4) * pred
    )
    return np.maximum(np.sort(values, axis=1), -2)


def pinball(actual, forecast):
    error = np.asarray(actual)[:, None] - forecast
    return np.maximum(LEVELS * error, (LEVELS - 1) * error).mean(axis=0)


def replay(data, base):
    y = C["season"]
    train, dev = split(data, y - 1)
    scores = {}
    for depth in (3, 5):
        for it in (25, 75, 150):
            scores[depth, it] = float(
                pinball(dev.actual, quantiles(train, dev, depth, it)).mean()
            )
    choice = min(scores, key=scores.get)
    print("Development loss", scores, "selected", choice, flush=True)
    frames = []
    for year in (y - 1, y):
        train, test = split(data, year)
        predictions = test[KEY + ["actual", "sleeper"]].copy()
        predictions[QUANT] = quantiles(train, test, *choice)
        # Quantile baseline from historical, projection-scaled residuals per position.
        residual = (train.actual - train.sleeper) / np.sqrt(train.sleeper + 4)
        for k, q in zip(QUANT, LEVELS):
            bypos = residual.groupby(train.pos).quantile(q)
            predictions["static_" + k] = (
                test.sleeper + np.sqrt(test.sleeper + 4) * test.pos.map(bypos)
            ).clip(lower=-2)
        frames.append(predictions)
    joined = base.merge(
        pd.concat(frames), on=KEY, validate="one_to_one", suffixes=("", "_v2")
    )
    if len(joined) != len(base) or any(
        not np.allclose(joined[k], joined[k + "_v2"]) for k in ("actual", "sleeper")
    ):
        raise ValueError(f"Unmatched scores {len(joined)}/{len(base)}")
    return joined, {
        "depth": choice[0],
        "iterations": choice[1],
        "selection": {str(k): v for k, v in scores.items()},
    }


def eligible(role, pos):
    return role == pos or (role == "FLEX" and pos in POSITIONS)


def best(slots, positions, projections):
    allowed = np.array([[eligible(s, p) for p in positions] for s in slots])
    _, chosen = linear_sum_assignment(np.where(allowed, -np.array(projections), np.inf))
    return chosen


def lineup_metrics(rows, models=None):
    """Keep unmatched starters fixed. Score eligible swaps and jointly optimize covered slots."""
    records = []
    for (y, w), group in rows.groupby(["season", "week"]):
        lookup = group.set_index("id")
        meta = read(str(y))[0]
        owner = meta.get("mine")
        for roster in read(f"{y}-{w}-match"):
            starters = roster.get("starters") or []
            roles = meta["roster_positions"]
            pairs = [(i, roles[j]) for j, i in enumerate(starters) if i in lookup.index]
            bench = sorted((set(roster["players"]) - set(starters)) & set(lookup.index))
            if not pairs or not bench:
                continue
            ids = [p[0] for p in pairs] + bench
            subset = lookup.loc[ids]
            positions = subset.pos.tolist()
            slots = [slot for _, slot in pairs]
            actual = subset.actual.to_numpy()
            if not all(eligible(s, p) for s, p in zip(slots, positions)):
                raise ValueError("Position mismatch")
            n = len(slots)
            alternatives = [
                (i, j)
                for i in range(n)
                for j in range(n, len(ids))
                if eligible(slots[i], positions[j])
            ]
            if not alternatives:
                continue
            for model in (models or BASES + ["v2"]):
                values = subset[model].to_numpy()
                chosen = best(slots, positions, values)
                correct = [
                    (values[j] > values[i]) == (actual[j] > actual[i])
                    for i, j in alternatives
                    if actual[j] != actual[i]
                ]
                records.append(
                    {
                        "season": y,
                        "week": w,
                        "mine": str(owner) == str(roster["roster_id"]),
                        "model": model,
                        "decisions": len(correct),
                        "wins": sum(correct),
                        "gain": actual[chosen].sum() - actual[:n].sum(),
                    }
                )
    return pd.DataFrame(records)


def summarize(g, choices):
    clean = g.assign(week=100 * g.season + g.week)
    out = {"n": len(g), "models": {}, "intervals": {}}
    for name in BASES + ["v2"]:
        m = paired(clean, g[name], g.v2)
        t = choices[choices.model == name]
        out["models"][name] = {
            "mae": m["mae0"],
            "rmse": m["rmse0"],
            "within5": m["before5"],
            "change": m["change"],
            "ci": m["ci"],
            "allowed_pairs": int(t.decisions.sum()),
            "correct": int(t.wins.sum()),
            "gain_per_lineup": float(t.gain.mean()),
            "lineups": len(t),
        }
    for label, cols in [("v2", QUANT), ("static", ["static_" + k for k in QUANT])]:
        q = g[cols].to_numpy()
        hits = (g.actual.to_numpy()[:, None] <= q).mean(axis=0)
        out["intervals"][label] = {
            "coverage": float(((g.actual >= q[:, 0]) & (g.actual <= q[:, 2])).mean()),
            "width": float((q[:, 2] - q[:, 0]).mean()),
            "cdf": hits.tolist(),
            "loss": pinball(g.actual, q).tolist(),
        }
    return out


def run(data):
    base = pd.read_csv(D / "component-replay.csv", dtype={"id": str})
    g, config = replay(data, base)
    choices = lineup_metrics(g)
    reports = {"pooled": summarize(g, choices)}
    for y, rows in g.groupby("season"):
        reports[str(y)] = summarize(rows, choices[choices.season == y])
    owner = set()
    y = C["season"]
    me = read(str(y))[0]["mine"]
    for week in g[g.season == y].week.unique():
        for roster in read(f"{y}-{week}-match"):
            if str(me) == str(roster["roster_id"]):
                owner.update((y, week, i) for i in roster["players"])
    mine = g[pd.MultiIndex.from_frame(g[KEY[:3]]).isin(owner)]
    reports["roster"] = summarize(mine, choices[choices.mine])
    for label, r in reports.items():
        print(label, r["n"], {m: round(v["mae"], 4) for m, v in r["models"].items()})
    g[KEY + ["actual", *BASES, *QUANT]].to_csv(D / "v2-replay.csv", index=False)
    (D / "v2-report.json").write_text(
        json.dumps({"config": config, "results": reports}, allow_nan=False, indent=2)
    )
    summary = []
    for label, group in reports.items():
        for name, m in group["models"].items():
            summary.append(
                {
                    "sample": label,
                    "player_weeks": group["n"],
                    "model": name,
                    "mae": m["mae"],
                    "rmse": m["rmse"],
                    "within5": m["within5"],
                    "correct": m["correct"],
                    "comparable_pairs": m["allowed_pairs"],
                    "lineups": m["lineups"],
                    "gain_per_lineup": m["gain_per_lineup"],
                }
            )
    pd.DataFrame(summary).to_csv(D / "v2-comparison.csv", index=False)
    return reports


def upcoming_forecasts(data):
    from model import P
    from tracker import games

    config = json.loads((D / "v2-report.json").read_text())["config"]
    upcoming = pd.read_csv(D / "v2-upcoming.csv", dtype={"id": str})
    train = data[data.season < C["season"]]
    upcoming[QUANT] = quantiles(train, upcoming, config["depth"], config["iterations"])
    schedule = games(C["season"], C["week"])
    now = pd.Timestamp.now(tz="UTC")
    teams = {
        t for t, g in schedule.items() if g["pre"] and pd.Timestamp(g["kick"]) > now
    }
    upcoming["name"] = upcoming.id.map(lambda i: P[i][3])
    upcoming["team"] = upcoming.id.map(lambda i: P[i][1])
    upcoming["computed_at"] = now
    upcoming[
        upcoming.team.replace({"LAR": "LA", "WSH": "WAS", "JAC": "JAX"}).isin(teams)
    ][KEY + ["name", "team", "computed_at", "sleeper"] + QUANT].to_csv(
        D / "v2-preview.csv", index=False
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-inputs", action="store_true")
    parser.add_argument("--preview", action="store_true")
    opts = parser.parse_args()
    if opts.preview and opts.reuse_inputs:
        parser.error("Preview requires fresh inputs")
    if not opts.reuse_inputs:
        prepare(opts.preview)
    run(pd.read_csv(D / "v2-inputs.csv", dtype={"id": str}))
    if opts.preview:
        upcoming_forecasts(pd.read_csv(D / "v2-inputs.csv", dtype={"id": str}))
