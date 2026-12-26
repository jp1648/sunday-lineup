"""Position-specific V2 features for quarterbacks, kickers and team defenses."""

from functools import lru_cache
import json
import numpy as np
import pandas as pd
from components import ALIASES
from data import C, D, ppr_rules, read
from lineup import points
from model import G, projection
from v2_runtime import evaluate

STATS = {
    "QB": "pass_att pass_yd pass_td pass_int pass_sack rush_att rush_yd rush_td".split(),
    "K": "fga fgm fgm_40_49 fgm_50p fgm_yds xpa xpm".split(),
    "DEF": "sack int ff fum_rec def_td pts_allow yds_allow blk_kick".split(),
}
COMMON = "sleeper home rest team_total opponent_total previous_score previous_error previous_spread opponent_error".split()
KEY = ["season", "week", "id", "pos"]
FILE = "v2-positions.json"


def slate(year, week, directory, lines, scores=None):
    games = G[(G.season == year) & (G.week == week) & (G.game_type == "REG")]
    schedule = {}
    for game in games.itertuples():
        for side, other, sign in [("home", "away", 1), ("away", "home", -1)]:
            schedule[getattr(game, side + "_team")] = dict(
                opp=getattr(game, other + "_team"),
                home=int(sign == 1),
                rest=getattr(game, side + "_rest"),
                team_total=(game.total_line + sign * game.spread_line) / 2,
                opponent_total=(game.total_line - sign * game.spread_line) / 2,
            )
    rows = []
    rules = ppr_rules()
    for i, stats in lines.items():
        pos, team = directory.get(i, (None, None))[:2]
        team = ALIASES.get(team, team)
        if pos not in STATS or team not in schedule:
            continue
        base = projection(i, stats, rules)
        if not np.isfinite(base) or (
            base < 4 if pos != "DEF" else base <= -4 or "pts_allow" not in stats
        ):
            continue
        if scores is not None and not scores.get(i, {}).get("gp"):
            continue
        rows.append(
            dict(
                season=year,
                week=week,
                id=i,
                pos=pos,
                sleeper=base,
                actual=round(points(scores[i], rules), 2)
                if scores is not None
                else np.nan,
                **schedule[team],
                **{k: stats.get(k, 0.0) for k in STATS[pos]},
            )
        )
    return rows


def features(rows):
    x = pd.DataFrame(rows).sort_values(["season", "week", "id"]).reset_index(drop=True)
    x["error"] = x.actual - x.sleeper
    # Aggregate by week before shifting so even two starters against the
    # same opponent cannot see one another's outcomes.
    for key in ("id", "opp"):
        keys = ["season", "pos", key]
        week = keys + ["week"]
        history = x.groupby(week, as_index=False)[["actual", "error"]].mean()
        group = history.groupby(keys)
        if key == "id":
            for name, field, agg in [
                ("previous_score", "actual", "mean"),
                ("previous_error", "error", "mean"),
                ("previous_spread", "error", "std"),
            ]:
                history[name] = group[field].transform(
                    lambda a: getattr(a.shift().rolling(6, min_periods=1), agg)()
                )
        else:
            history["opponent_error"] = group.error.transform(
                lambda a: (
                    a.shift().rolling(6, min_periods=1).sum()
                    / (6 + a.shift().rolling(6, min_periods=1).count())
                )
            )
        x = x.merge(
            history.drop(columns=["actual", "error"]),
            on=week,
            how="left",
            validate="many_to_one",
        )
    return x


@lru_cache(maxsize=1)
def prior(year, week):
    artifact = json.loads((D / FILE).read_text())
    if artifact["year"] != year or artifact["week"] > week:
        return {}, []
    history = artifact["history"]
    for w in range(artifact["week"], week):
        history.extend(
            slate(
                year,
                w,
                artifact["directory"],
                read(f"{year}-{w}-projections")[0],
                read(f"{year}-{w}-stats")[0],
            )
        )
    return artifact["models"], history


def predict(directory, lines):
    y, w = C["season"], C["week"]
    if not (D / FILE).exists():
        return {}
    models, history = prior(y, w)
    now = slate(y, w, directory, lines)
    if not models or not now:
        return {}
    frame = features(history + now)
    result = {}
    for pos, x in frame[frame.week == w].groupby("pos"):
        result.update(zip(x.id, evaluate(x, models[pos]).tolist()))
    return result
