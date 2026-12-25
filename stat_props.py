"""Projection-free player component forecasts from earlier NFL game results.

The rolling component means are based on local NFL player-game records. Native
weekly actuals supply touchdowns, turnovers and uncommon scoring components
that are absent from the compact cloud database. Sleeper *projections* are never
read. A played-only baseline does not model availability or future team changes.
"""

import os
from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from data import D, ppr_rules, read

# These columns exist in both the local database and its compact cloud seed.
LOCAL = {
    "pass_att": "attempts",
    "pass_yd": "passing_yards",
    "rush_att": "carries",
    "rush_yd": "rushing_yards",
    "rec_tgt": "targets",
    "rec": "receptions",
    "rec_yd": "receiving_yards",
}
POSITIONS = {"QB", "RB", "WR", "TE"}


def keys():
    return list(dict.fromkeys([*LOCAL, *ppr_rules()]))


def _source():
    seed = D / "player-games.parquet"
    if seed.exists():
        db = duckdb.connect()
        db.read_parquet(str(seed)).create_view("player_game")
        return db
    path = os.environ.get("NFL_DB")
    if not path or not Path(path).is_file():
        raise FileNotFoundError("Supply the compact player-games.parquet or NFL_DB")
    return duckdb.connect(path, read_only=True)


@lru_cache(maxsize=1)
def history():
    """Return completed games, with one row per uniquely mapped NFL player."""
    links = (
        pd.read_csv(D / "ids.csv", dtype=str, usecols=["gsis_id", "sleeper_id"])
        .dropna()
        .drop_duplicates()
    )
    links = links[
        ~links.gsis_id.duplicated(False) & ~links.sleeper_id.duplicated(False)
    ]
    fields = ["season", "week", "player_id", "team", "position", *LOCAL.values()]
    query = (
        "select "
        + ",".join(fields)
        + " from {} where season_type='REG' and season>=2023"
    )
    with _source() as db:
        frames = [db.execute(query.format("player_game")).df()]
        current = D / "current.parquet"
        if current.exists():
            frames.append(
                db.execute(query.format("read_parquet(?)"), [str(current)]).df()
            )
    local = pd.concat(frames).drop_duplicates(
        ["season", "week", "player_id", "team"], keep="last"
    )
    local = local[local.position.isin(POSITIONS)].merge(
        links,
        left_on="player_id",
        right_on="gsis_id",
        how="inner",
        validate="many_to_one",
    )
    local = local.rename(
        columns={"sleeper_id": "id", **{v: k for k, v in LOCAL.items()}}
    )
    native = []
    for year, week in sorted(set(zip(local.season, local.week))):
        name = f"{year}-{week}-stats"
        if not (D / f"{name}.csv").exists():
            continue
        for player, value in read(name)[0].items():
            if value.get("gp"):
                native.append(
                    {
                        "season": year,
                        "week": week,
                        "id": str(player),
                        **{k: value.get(k, 0) for k in keys() if k not in LOCAL},
                    }
                )
    if not native:
        raise ValueError("No completed weekly actuals are available")
    actual = pd.DataFrame(native)
    # A player can play for at most one team in a given NFL week.
    local = local.sort_values(["season", "week"]).drop_duplicates(
        ["season", "week", "id"], keep="last"
    )
    data = local.merge(
        actual, on=["season", "week", "id"], how="inner", validate="one_to_one"
    )
    data[keys()] = data[keys()].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    data["time"] = data.season.astype(int) * 100 + data.week.astype(int)
    return data.sort_values(["id", "time"]).reset_index(drop=True)


def forecast(rows, games=8, decay=0.84, minimum=2):
    """Predict fantasy-stat components from games completed strictly earlier.

    rows must contain season, week, id and pos. Output preserves the input index.
    At least two earlier appearances are required by default. No actual stats or
    projections from the target week can enter the forecast. Columns not scored
    by this league remain present for component-market comparisons.
    """
    if not {"season", "week", "id", "pos"}.issubset(rows.columns):
        raise ValueError("Expected season, week, id and pos")
    if not rows.index.is_unique:
        raise ValueError("Unique input index required")
    if games < 1 or minimum < 1 or not 0 < decay <= 1:
        raise ValueError("Invalid rolling window")
    hist = history()
    player_history = {pid: df for pid, df in hist.groupby("id", sort=False)}
    columns = keys()
    output = pd.DataFrame(
        np.nan, index=rows.index, columns=columns + ["local", "games_used"], dtype=float
    )
    weights = np.array([ppr_rules().get(k, 0.0) for k in columns])
    for i, row in rows.iterrows():
        if row.pos not in POSITIONS:
            continue
        h = player_history.get(str(row.id))
        if h is None:
            continue
        stop = np.searchsorted(
            h.time.to_numpy(), int(row.season) * 100 + int(row.week), side="left"
        )
        start = max(0, stop - games)
        if stop - start < minimum:
            continue
        old = h.iloc[start:stop]
        if any(old.position != row.pos):
            old = old[old.position == row.pos]
        if len(old) < minimum:
            continue
        recency = decay ** np.arange(len(old) - 1, -1, -1)
        means = np.average(old[columns].to_numpy(float), weights=recency, axis=0)
        output.loc[i, columns] = means
        output.at[i, "local"] = float(means @ weights)
        output.at[i, "games_used"] = len(old)
    return pd.concat([rows[["season", "week", "id"]], output], axis=1)


def market_total(local, quotes):
    """Score charted components at their lines. Keep local estimates elsewhere."""
    rules = ppr_rules()
    total = local["local"]
    for market, stat in (
        ("passing_yards", "pass_yd"),
        ("rushing_yards", "rush_yd"),
        ("receiving_yards", "rec_yd"),
        ("receptions", "rec"),
    ):
        line = quotes.get(market)
        if pd.notna(line):
            total += (float(line) - local[stat]) * rules[stat]
    return float(total)
