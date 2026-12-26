"""Prior play-by-play context for V3, over five team games within a season.

A target per dropback is a receiving opportunity proxy, not a charted route.
Situation shares measure opportunities (carries, targets or QB dropbacks), not
presence on the field. Missing history stays unknown; games without an
opportunity count as zero in team shares, including absences and transfers.
"""

from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

from data import D

ALIASES = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX"}


@lru_cache(maxsize=4)
def _weekly(year):
    ids = (
        pd.read_csv(D / "ids.csv", dtype=str, usecols=["gsis_id", "sleeper_id"])
        .dropna()
        .drop_duplicates()
    )
    ids = ids[~ids.gsis_id.duplicated(False) & ~ids.sleeper_id.duplicated(False)]
    with duckdb.connect(config={"threads": 2}) as db:
        db.register("links", ids)
        db.execute(
            """
        CREATE TEMP TABLE plays AS
        SELECT week AS played, posteam AS team, defteam AS opponent,
           (down=3)::int AS third_down,
           (qtr IN (2,4) AND half_seconds_remaining BETWEEN 0 AND 120)::int AS hurry,
           (yardline_100<=5)::int AS goal,
           (score_differential < -3)::int AS behind_plays,
           (score_differential > 3)::int AS ahead_plays,
           (qb_dropback=1)::int AS dropback,
           (rush_attempt=1)::int AS carry,
           (sack=1)::int AS sacked,
           coalesce(yards_gained,0) AS yards,
           coalesce(air_yards,0) AS air,
           coalesce(epa,0) AS play_epa,
           receiver_player_id AS receiver, rusher_player_id AS rusher,
           passer_player_id AS passer
        FROM read_parquet(?)
        WHERE season=? AND season_type='REG' AND play_type IN ('run','pass')
         AND coalesce(qb_kneel,0)=0 AND coalesce(qb_spike,0)=0
         AND coalesce(two_point_attempt,0)=0 AND posteam IS NOT NULL AND defteam IS NOT NULL
        """,
            [str(D / f"pbp-{year}.parquet"), year],
        )
        teams = db.execute("""
        SELECT played,team,opponent,count(*) AS plays,
          sum(third_down) AS third_down,sum(hurry) AS hurry,sum(goal) AS goal,
          sum(ahead_plays) AS ahead_plays,sum(behind_plays) AS behind_plays,
          sum(dropback) AS dropbacks,sum(ahead_plays*dropback) AS ahead_pass,
          sum(behind_plays*dropback) AS behind_pass,sum(carry) AS carries,
          sum(sacked) AS sacks,sum(yards*carry) AS rush_yards,
          sum(yards*dropback) AS net_pass_yards,sum(play_epa) AS total_epa
        FROM plays GROUP BY ALL ORDER BY played
        """).df()
        players = db.execute("""
        WITH events AS (
          SELECT *,receiver AS person,'target' AS role FROM plays WHERE receiver IS NOT NULL
          UNION ALL
          SELECT *,rusher,'rush' FROM plays WHERE rusher IS NOT NULL AND carry=1
          UNION ALL
          SELECT *,passer,'pass' FROM plays WHERE passer IS NOT NULL AND dropback=1 AND carry=0
        )
        SELECT played,team,sleeper_id AS id,
          sum(third_down) AS third_work,sum(hurry) AS hurry_work,
          sum(goal) AS goal_work,sum(ahead_plays) AS lead_work,sum(behind_plays) AS trail_work,
          count(*) FILTER (role='target') AS targets,
          count(*) FILTER (role='rush') AS rushes,
          sum(yards) FILTER (role='rush') AS run_yards,
          sum(yards) FILTER (role='target') AS target_yards,
          sum(air) FILTER (role='target') AS target_air,
          count(*) AS actions,sum(play_epa) AS action_epa
        FROM events JOIN links ON person=gsis_id GROUP BY ALL
        """).df()
    return teams, players


def _recent(rows, games):
    joined = rows.merge(games, on="team", how="inner")
    return (
        joined[joined.played < joined.week].sort_values("played").groupby("row").tail(5)
    )


def _rate(a, b):
    return a / b.where(b > 0)


def _season(rows, games, players):
    off = _recent(rows, games).merge(
        players, on=["played", "team", "id"], how="left", validate="many_to_one"
    )
    own = off.groupby("row").sum(numeric_only=True)
    n = off.groupby("row").size()
    opp = _recent(
        rows[["row", "week", "opp"]].rename(columns={"opp": "team"}),
        games.rename(columns={"team": "offense", "opponent": "team"}),
    )
    defense = opp.groupby("row").sum(numeric_only=True)
    features = {
        "s_team_plays": own.plays / n,
        "s_team_dropback_rate": _rate(own.dropbacks, own.plays),
        "s_team_trailing_pass": _rate(own.behind_pass, own.behind_plays),
        "s_team_leading_pass": _rate(own.ahead_pass, own.ahead_plays),
        "s_team_epa": _rate(own.total_epa, own.plays),
        "s_def_epa_allowed": _rate(defense.total_epa, defense.plays),
        "s_def_sack_rate": _rate(defense.sacks, defense.dropbacks),
        "s_def_yards_per_carry": _rate(defense.rush_yards, defense.carries),
        "s_def_yards_per_dropback": _rate(defense.net_pass_yards, defense.dropbacks),
        "s_def_goal_plays": defense.goal / opp.groupby("row").size(),
        "s_third_share": _rate(own.third_work, own.third_down),
        "s_two_minute_share": _rate(own.hurry_work, own.hurry),
        "s_inside_five_share": _rate(own.goal_work, own.goal),
        "s_inside_five_per_game": own.goal_work / n,
        "s_leading_share": _rate(own.lead_work, own.ahead_plays),
        "s_trailing_share": _rate(own.trail_work, own.behind_plays),
        "s_targets_per_dropback": _rate(own.targets, own.dropbacks),
        "s_yards_per_carry": _rate(own.run_yards, own.rushes),
        "s_yards_per_target": _rate(own.target_yards, own.targets),
        "s_air_per_target": _rate(own.target_air, own.targets),
        "s_epa_per_action": _rate(own.action_epa, own.actions),
    }
    return pd.DataFrame(features).reindex(rows.row)


def features(frame):
    """Return numeric s_ fields in exact request order, including duplicate indices."""
    x = frame[["season", "week", "id", "team", "opp"]].reset_index(drop=True).copy()
    x["row"] = np.arange(len(x))
    x["id"] = x.id.astype(str)
    for col in ("team", "opp"):
        x[col] = x[col].replace(ALIASES)
    batches = [
        _season(group, *_weekly(int(year))) for year, group in x.groupby("season")
    ]
    if not batches:
        return pd.DataFrame(index=frame.index)
    result = pd.concat(batches).reindex(x.row).astype(float)
    result.index = frame.index
    return result
