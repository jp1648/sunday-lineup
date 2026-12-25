"""Team target competition. Each projection week sees only prior team appearances."""

from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

from data import D

TEAM = ["season", "week", "team"]
PLAYER = ["season", "team", "id"]
ALIASES = {"WSH": "WAS", "JAC": "JAX", "LAR": "LA"}


@lru_cache(maxsize=4)
def _history(season):
    """Targets and team totals, including receiving appearances with zero targets."""
    links = pd.read_csv(D / "ids.csv", dtype=str, usecols=["gsis_id", "sleeper_id"])
    links = links.dropna().drop_duplicates()
    links = links[
        ~links.gsis_id.duplicated(False) & ~links.sleeper_id.duplicated(False)
    ]
    with duckdb.connect() as db:
        # Include unmapped players in the total. Remove nullified plays and conversions.
        targets = db.execute(
            """select week, posteam as team, receiver_player_id as gsis_id,
                      count(*) as caught_or_missed
               from read_parquet(?) where season_type='REG' and pass_attempt=1
                 and coalesce(two_point_attempt,0)=0 and play_type <> 'no_play'
                 and receiver_player_id is not null and posteam is not null
               group by all""",
            [str(D / f"pbp-{season}.parquet")],
        ).df()
        appearances = db.execute(
            """select distinct week,team,gsis_id from read_csv_auto(?) where season=?
               union select distinct week,team,player_id as gsis_id from read_parquet(?)
               where season=? and season_type='REG'""",
            [str(D / "history.csv"), season, str(D / "current.parquet"), season],
        ).df()
    for x in (appearances, targets):
        x["team"] = x.team.replace(ALIASES)
    targets["budget"] = targets.groupby(["week", "team"]).caught_or_missed.transform(
        "sum"
    )
    totals = targets[["week", "team", "budget"]].drop_duplicates()
    games = (
        appearances.merge(
            targets.drop(columns="budget"), how="outer", on=["week", "team", "gsis_id"]
        )
        .merge(totals, on=["week", "team"])
        .merge(links, on="gsis_id")
    )
    games["targets"] = games.caught_or_missed.fillna(0)
    games["season"] = season
    return games.rename(columns={"sleeper_id": "id"})[
        TEAM + ["id", "targets", "budget"]
    ]


def _shares(games, rows):
    """Prior five same-team games, shrunk toward the projected role by five games."""
    history = games.sort_values("week").reset_index(drop=True)
    recent = (
        history.groupby(PLAYER)[["targets", "budget"]].rolling(5, min_periods=1).sum()
    )
    history[["recent", "volume"]] = recent.droplevel(PLAYER)
    prior = pd.merge_asof(
        rows.assign(order=np.arange(len(rows))).sort_values("week"),
        history[PLAYER + ["week", "recent", "volume"]],
        on="week",
        by=PLAYER,
        allow_exact_matches=False,
    ).sort_values("order")
    return prior[["recent", "volume"]].fillna(0).to_numpy().T


def predict(frame):
    """Conditional means for complete projected team rosters, in input row order.

    Only players with projected targets can receive a share. A missing quarterback
    projection leaves the combined target projection as the budget. Teams without
    history retain the projected proportions. Historical records never add volume.
    """
    if frame.empty:
        return pd.Series(index=frame.index, dtype=float, name="competition")
    rows = frame[TEAM + ["id"]].copy().reset_index(drop=True)
    rows["team"] = rows.team.replace(ALIASES)
    rows["id"] = rows.id.astype(str)
    rows[["season", "week"]] = rows[["season", "week"]].astype("int64")
    tgt = frame.rec_tgt.fillna(0).clip(lower=0).to_numpy(dtype=float)
    rows["tgt"] = tgt
    rows["attempts"] = np.where(
        frame.pos.eq("QB"), frame.pass_att.fillna(0).clip(lower=0), 0
    )
    totals = rows.groupby(TEAM)[["tgt", "attempts"]].transform("sum")
    budget = np.where(
        totals.attempts > 0, np.minimum(totals.tgt, totals.attempts), totals.tgt
    )
    history = pd.concat(
        [_history(int(y)) for y in rows.season.unique()], ignore_index=True
    )
    history[["season", "week"]] = history[["season", "week"]].astype("int64")
    recent, volume = _shares(history, rows)
    # Five typical 32-target games of prior weight. Newcomers rely on projections.
    projected = tgt / totals.tgt.where(totals.tgt > 0, 1).to_numpy()
    rows["weight"] = np.where(tgt > 0, (recent + 160 * projected) / (volume + 160), 0)
    norm = rows.groupby(TEAM).weight.transform("sum").to_numpy()
    means = np.divide(
        rows.weight.to_numpy() * budget, norm, out=tgt.copy(), where=norm > 0
    )
    return pd.Series(means, index=frame.index, name="competition")


def simulate(frame, n, seed, budgets=None, *, expected=None):
    """Draw joint target counts for one team-week, one column per input player.

    Pass an integer team target total per game from a game simulator, or condition
    on the projected total with unbiased stochastic rounding. In either case each
    target goes to exactly one player. predict() gives the default draw means.
    """
    if len(frame[TEAM].drop_duplicates()) != 1 or frame.team.isna().any():
        raise ValueError("Expected one team and week")
    means = (
        predict(frame).to_numpy()
        if expected is None
        else np.asarray(expected, dtype=float)
    )
    if (
        means.shape != (len(frame),)
        or not np.isfinite(means).all()
        or np.any(means < 0)
    ):
        raise ValueError("Invalid expected targets")
    total = means.sum()
    rng = np.random.default_rng(seed)
    if budgets is None:
        budgets = np.floor(total + rng.random(n)).astype(np.int64)
    budgets = np.asarray(budgets)
    if (
        budgets.shape != (n,)
        or not np.issubdtype(budgets.dtype, np.integer)
        or np.any(budgets < 0)
    ):
        raise ValueError("Expected one nonnegative integer target budget per game")
    if total == 0:
        if budgets.any():
            raise ValueError("No eligible target recipients")
        return np.zeros((n, len(frame)), dtype=np.int64)
    active = means > 0
    out = np.zeros((n, len(frame)), dtype=np.int64)
    out[:, active] = rng.multinomial(budgets, means[active] / total)
    return out
