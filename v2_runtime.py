"""Portable numerical inference for experimental Typical V2."""

import json
from functools import lru_cache
import pandas as pd
import numpy as np
from data import C, D, read, ppr_rules
from lineup import points


def conditions():
    games = pd.read_csv(D / "lines.csv", low_memory=False)
    games = (
        games[(games.game_type == "REG") & (games.season >= 2019)]
        .sort_values(["season", "week"])
        .copy()
    )
    games["late"] = games.week.ge(12).astype(int)
    # Same venue/part of season, only completed PRIOR seasons. Never use observed game weather.
    past = (
        games.groupby(["stadium_id", "late", "season"])[["temp", "wind"]]
        .mean()
        .reset_index()
    )
    past[["venue_temp", "venue_wind"]] = past.groupby(["stadium_id", "late"])[
        ["temp", "wind"]
    ].transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    games = games.merge(
        past.drop(columns=["temp", "wind"]),
        how="left",
        on=["season", "late", "stadium_id"],
    )
    sides = []
    for side, other in [("home", "away"), ("away", "home")]:
        side_data = games[["season", "week", "late", "venue_temp", "venue_wind"]].copy()
        side_data["team"] = games[side + "_team"]
        side_data["opp"] = games[other + "_team"]
        side_data["home"] = int(side == "home")
        side_data["rest"] = games[side + "_rest"]
        sides.append(side_data)
    return pd.concat(sides, ignore_index=True)


def recent(rows):
    # History is indexed by game week. Strict as-of lookups include no same-week results.
    x = rows.sort_values(["season", "week", "id"]).reset_index(drop=True).copy()
    x["time"] = (x.season * 100 + x.week).astype("int64")
    prior = x[x.played].copy()
    prior["error"] = prior.actual - prior.sleeper
    prior["abs_error"] = abs(prior.error)
    prior["games"] = prior.groupby("id").cumcount() + 1
    prior["prior_week"] = prior.week
    prior["previous_season"] = prior.season
    group = prior.groupby("id")
    fields = ["games", "prior_week", "previous_season"]
    for k in (
        "error",
        "abs_error",
        "actual",
        "actual_rec_tgt",
        "actual_rush_yd",
        "sleeper",
    ):
        for n in (2, 6):
            col = f"past_{k}_{n}"
            prior[col] = group[k].transform(
                lambda a, n=n: a.rolling(n, min_periods=1).mean()
            )
            fields.append(col)
    prior["volatility"] = group.error.transform(
        lambda a: a.rolling(6, min_periods=2).std()
    )
    fields.append("volatility")
    out = pd.merge_asof(
        x, prior[["time", "id"] + fields], on="time", by="id", allow_exact_matches=False
    )
    out["gap"] = np.where(
        out.season == out.previous_season, out.week - out.prior_week, 0
    )
    out["role_change"] = out.sleeper - out.past_sleeper_6
    out["target_change"] = out.rec_tgt - out.past_actual_rec_tgt_6
    out["rush_change"] = out.rush_yd - out.past_actual_rush_yd_6
    out["emerging"] = out.past_actual_rec_tgt_2 - out.past_actual_rec_tgt_6
    # Shrink sparse opponent histories toward zero points above projection.
    defense = (
        prior.groupby(["season", "week", "opp", "pos"])
        .error.agg(["sum", "count"])
        .reset_index()
    )
    defense["time"] = (defense.season * 100 + defense.week).astype("int64")
    stats = defense.groupby(["season", "opp", "pos"])[["sum", "count"]].cumsum()
    defense["defense"] = stats["sum"] / (stats["count"] + 20)
    by = ["season", "opp", "pos"]
    return pd.merge_asof(
        out,
        defense[["time", "defense"] + by],
        on="time",
        by=by,
        allow_exact_matches=False,
    )


def evaluate(frame, model):
    x = frame[model["features"]].to_numpy(dtype=np.float32)
    out = np.zeros((len(x), 3))
    for splits, leaves in model["trees"]:
        index = np.zeros(len(x), dtype=int)
        for bit, (col, border, nan_high) in enumerate(splits):
            a = x[:, col]
            index |= ((a > np.float32(border)) | (nan_high & np.isnan(a))).astype(
                int
            ) << bit
        out += np.asarray(leaves).reshape(-1, 3)[index]
    scale, bias = model["scale"]
    base = frame.sleeper.to_numpy()[:, None]
    return np.maximum(
        np.sort(base + np.sqrt(base + 4) * (out * scale + bias), axis=1),
        model.get("floor", -2),
    )


@lru_cache(maxsize=1)
def history(year, week, start, players):
    from components import slate

    games = conditions()
    keys = ["season", "week", "team"]
    prior = pd.read_csv(D / "v2-history.csv", dtype={"id": str})
    directory = {i: (p, t) for i, p, t in players}
    batches = [prior]
    for w in range(start, week):
        stats = read(f"{year}-{w}-stats")[0]
        past = slate(year, w, directory, read(f"{year}-{w}-projections")[0])
        past = past[past.id.map(lambda i: bool(stats.get(i, {}).get("gp")))].copy()
        past["actual"] = past.id.map(lambda i: round(points(stats[i], ppr_rules()), 2))
        for k in ("rush_yd", "rec_tgt"):
            past["actual_" + k] = past.id.map(lambda i: stats[i].get(k, 0))
        batches.append(past.merge(games, on=keys).assign(played=True)[prior.columns])
    dummy = pd.DataFrame(players, columns=["id", "pos", "team"]).assign(
        season=year, week=week, played=False, sleeper=0, rec_tgt=0, rush_yd=0
    )
    batches.append(dummy.merge(games, on=keys))
    result = recent(pd.concat(batches, ignore_index=True))
    return result[~result.played].drop(
        columns=[
            "played",
            "sleeper",
            "rec_tgt",
            "rush_yd",
            "actual",
            "actual_rec_tgt",
            "actual_rush_yd",
        ]
    )


def predict(x, lines, directory):
    import enhanced
    from components import ALIASES, POSITIONS

    path = D / "v2-fit.json"
    if not path.exists():
        return {}
    model = json.loads(path.read_text())
    y, w = C["season"], C["week"]
    if model["year"] != y or model["week"] > w:
        return {}
    players = tuple(
        (i, p, ALIASES.get(t, t))
        for i, (p, t, *_) in directory.items()
        if p in POSITIONS and t
    )
    past = history(y, w, model["week"], players)
    x = x.merge(past, on=["season", "week", "id", "pos", "team"], validate="one_to_one")
    x["room_volume"] = x.groupby(["team", "pos"]).sleeper.transform("sum") - x.sleeper
    x["rush_att"] = x.id.map(lambda i: lines[i].get("rush_att", 0))
    x["touches"] = x.rec_tgt + x.rush_att
    x["touch_share"] = x.touches / x.groupby("team").touches.transform("sum").clip(
        lower=1
    )
    context = enhanced.load().get("players", {})
    x = x[x.sleeper.ge(4) & x.id.isin(context)].reset_index(drop=True)
    if x.empty:
        return {}
    features = pd.DataFrame([context[i]["features"] for i in x.id])
    x["experience"] = x.id.map(model["experience"])
    x["calendar_week"] = w
    x["role_change"] += x.sleeper
    x["target_change"] += x.rec_tgt
    x["rush_change"] += x.rush_yd
    x["position_rb"] = x.pos.eq("RB").astype(int)
    x["position_te"] = x.pos.eq("TE").astype(int)
    x["market_gap"] = 4 * features.get("market_delta", np.nan)
    x["target_share_change"] = features.get(
        "route_target_share_1", np.nan
    ) - features.get("route_target_share_5", np.nan)
    for k in model["features"]:
        if k not in x:
            x[k] = features.get(k, np.nan)
    return dict(zip(x.id, evaluate(x, model).tolist()))
