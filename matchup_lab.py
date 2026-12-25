"""Pregame receiving opportunity and blocking/front matchup features.

Snap counts from Pro-Football-Reference via nflverse. Play participation from
FTN Data via nflverse, licensed CC-BY-SA 4.0, available only after the season.
On-field pass opportunities are not confirmed routes. Defensive pressure and
rushing efficiency are team outcomes, not individual offensive-line grades.
"""

from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

from data import D

TEAM = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX"}
OL = {"T", "G", "C", "OT", "OG", "OL"}


def _path(kind, year):
    if kind == "snap":
        for name in (f"snap_counts_{year}.parquet", f"snap-{year}.parquet"):
            if (D / name).exists():
                return D / name
    return D / f"{kind}-{year}.parquet"


def build_year(year, *, participation=False):
    """Build small caches from nflverse game files, entirely without NFL_DB.

    Participation for year Y may only be used from Y+1 onward. Refresh caches
    after new games and before a new weekly release, never use season Y's full
    participation to simulate any week in season Y.
    """
    c = duckdb.connect()
    pbp = _path("pbp", year)
    if not pbp.exists():
        raise FileNotFoundError(pbp.name)
    team = c.execute(
        """select season, week, posteam as team, defteam as opp,
        count(*) filter (where pass_attempt=1 or sack=1) as dropbacks,
        sum(coalesce(qb_hit,0)) as qb_hits,
        sum(coalesce(sack,0)) as sacks,
        count(*) filter (where rush_attempt=1) as carries,
        sum(case when rush_attempt=1 then coalesce(rushing_yards,0) else 0 end) as rush_yd,
        count(*) filter (where receiver_player_id is not null) as targets
        from read_parquet(?) where season_type='REG' and posteam is not null
        group by season,week,posteam,defteam""",
        [str(pbp)],
    ).df()
    player = c.execute(
        """select season,week,posteam as team,receiver_player_id as gsis,
        count(*) as targets
        from read_parquet(?) where season_type='REG' and posteam is not null
        and receiver_player_id is not null group by 1,2,3,4""",
        [str(pbp)],
    ).df()
    team.to_csv(D / f"matchup-team-{year}.csv", index=False)
    player.to_csv(D / f"matchup-player-{year}.csv", index=False)
    snap = _path("snap", year)
    if not snap.exists():
        raise FileNotFoundError(snap.name)
    data = c.execute(
        "select season,week,team,pfr_player_id as pfr,position,offense_pct from read_parquet(?) where game_type='REG' and offense_snaps>0",
        [str(snap)],
    ).df()
    data.to_csv(D / f"matchup-snap-{year}.csv", index=False)
    if participation:
        file = _path("participation", year)
        if not file.exists():
            raise FileNotFoundError(file.name)
        frame = c.execute(
            """with play as (
          select p.season,p.posteam as team,p.play_id,p.game_id,p.receiver_player_id,
                 x.offense_players,x.route
          from read_parquet(?) p join read_parquet(?) x
          on p.game_id=x.nflverse_game_id and p.play_id=x.play_id
          where p.season_type='REG' and (p.pass_attempt=1 or p.sack=1)
          and p.posteam is not null and x.offense_players is not null),
        field as (select season,team,unnest(string_split(offense_players,';')) as gsis
                  from play),
        exposure as (select season,team,gsis,count(*) as pass_snaps from field group by 1,2,3),
        totals as (select season,team,count(*) as team_dropbacks from play group by 1,2)
        select e.*,t.team_dropbacks from exposure e join totals t using(season,team)""",
            [str(pbp), str(file)],
        ).df()
        frame.to_csv(D / f"matchup-participation-{year}.csv", index=False)
    c.close()
    _data.cache_clear()


@lru_cache(maxsize=12)
def _data(kind, year):
    p = D / f"matchup-{kind}-{year}.csv"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_csv(p, dtype={"gsis": str, "pfr": str})
    for column in ("team", "opp"):
        if column in d:
            d[column] = d[column].replace(TEAM)
    return d


@lru_cache(maxsize=1)
def _links():
    d = pd.read_csv(
        D / "ids.csv", dtype=str, usecols=["gsis_id", "pfr_id", "sleeper_id"]
    )
    d = d.dropna(subset=["sleeper_id"]).drop_duplicates()
    result = {}
    for k in ("gsis_id", "pfr_id"):
        subset = d.dropna(subset=[k])[[k, "sleeper_id"]].drop_duplicates()
        subset = subset[
            ~subset[k].duplicated(False) & ~subset.sleeper_id.duplicated(False)
        ]
        result[k] = dict(zip(subset.sleeper_id, subset[k]))
    return result


def _recent(data, year, week, team, limit=5):
    if data.empty:
        return data
    return (
        data[(data.season == year) & (data.week < week) & (data.team == team)]
        .sort_values("week")
        .tail(limit)
    )


def _rate(a, b):
    return float(a / b) if b and np.isfinite(b) else np.nan


def _last_snaps(data, year, week, team, pfr):
    if data.empty or not pfr:
        return pd.DataFrame()
    a = data[
        (data.season == year)
        & (data.week < week)
        & (data.team == team)
        & (data.pfr == pfr)
    ]
    return a.sort_values("week").tail(5)


def _routes_import(season, week, ids, teams, cutoffs):
    """Optional timestamped actual route chart, strictly earlier games only.

    CSV columns season, week, id, team, routes, team_dropbacks, observed_at.
    Observations must have an explicit timezone and precede target kickoff.

    A source's licensing and timestamp accuracy remain the caller's obligation.
    """
    p = D / "route_observations.csv"
    out = {}
    if not p.exists():
        return out
    x = pd.read_csv(p, dtype={"id": str})
    required = {
        "season",
        "week",
        "id",
        "team",
        "routes",
        "team_dropbacks",
        "observed_at",
    }
    if not required.issubset(x.columns):
        raise ValueError("route observations missing required columns")
    aware = x.observed_at.map(
        lambda v: (
            isinstance(v, str) and ("+" in v[10:] or v.endswith("Z") or "-" in v[10:])
        )
    )
    x = x[aware].copy()
    x["observed_at"] = pd.to_datetime(x.observed_at, utc=True, errors="coerce")
    x = x[
        (x.season == season)
        & (x.week < week)
        & x.routes.ge(0)
        & x.team_dropbacks.gt(0)
        & x.routes.le(x.team_dropbacks)
    ]
    for i, team in zip(ids, teams):
        cutoff = cutoffs.get(team)
        if cutoff is None:
            continue
        q = x[(x.id == i) & (x.team.replace(TEAM) == team) & (x.observed_at < cutoff)]
        q = (
            q.sort_values("observed_at")
            .drop_duplicates(["season", "week", "id"], keep="last")
            .sort_values("week")
            .tail(5)
        )
        if len(q):
            out[i] = _rate(q.routes.sum(), q.team_dropbacks.sum())
    return out


def features(rows):
    """Return numeric, prior-only player/opponent features on input index.

    Expected season,week,id,pos,team,opp,sleeper. Missing features stay NaN.
    All feature names begin route_ or coverage_. No target-week outcomes used.
    """
    required = {"season", "week", "id", "pos", "team", "opp", "sleeper"}
    if not required.issubset(rows.columns):
        raise ValueError("Missing matchup feature columns")
    links = _links()
    games = pd.read_csv(D / "lines.csv", low_memory=False)
    output = pd.DataFrame(
        index=rows.index,
        columns=[
            "route_target_share_5",
            "route_snap_share_5",
            "route_target_share_1",
            "route_pass_snap_prior_season",
            "route_observed_share_5",
            "coverage_ol_continuity",
            "coverage_ol_experience",
            "coverage_offense_hit_rate",
            "coverage_offense_sack_rate",
            "coverage_offense_yards_per_rush",
            "coverage_opponent_hit_rate",
            "coverage_opponent_sack_rate",
            "coverage_opponent_yards_per_rush",
        ],
        dtype=float,
    )
    for (year, week), part in rows.groupby(["season", "week"], sort=True):
        year = int(year)
        week = int(week)
        teams = _data("team", year)
        players = _data("player", year)
        snaps = _data("snap", year)
        prior = _data("participation", year - 1)
        slate = games[(games.season == year) & (games.week == week)]
        cutoffs = {}
        for game in slate.itertuples():
            if pd.isna(game.gameday) or pd.isna(game.gametime):
                continue
            stamp = pd.Timestamp(
                str(game.gameday) + " " + str(game.gametime), tz="America/New_York"
            ).tz_convert("UTC")
            for t in (game.home_team, game.away_team):
                cutoffs[TEAM.get(t, t)] = stamp
        normalized = part.team.replace(TEAM)
        imported = _routes_import(year, week, part.id.astype(str), normalized, cutoffs)
        team_tables = {}
        for t in set(normalized.dropna()):
            past = _recent(teams, year, week, t)
            state = {"has_team_games": bool(len(past))}
            if len(past):
                state.update(
                    coverage_offense_hit_rate=_rate(
                        past.qb_hits.sum(), past.dropbacks.sum()
                    ),
                    coverage_offense_sack_rate=_rate(
                        past.sacks.sum(), past.dropbacks.sum()
                    ),
                    coverage_offense_yards_per_rush=_rate(
                        past.rush_yd.sum(), past.carries.sum()
                    ),
                )
            if not snaps.empty:
                ol = snaps[
                    (snaps.season == year)
                    & (snaps.week < week)
                    & (snaps.team == t)
                    & snaps.position.isin(OL)
                ]
                weeks = sorted(ol.week.unique())[-2:]
                if weeks:
                    recent_ol = ol[(ol.week == weeks[-1]) & (ol.offense_pct >= 0.5)]
                    state["coverage_ol_experience"] = float(len(recent_ol))
                    if len(weeks) > 1:
                        prior_ids = set(
                            ol[
                                (ol.week == weeks[-2]) & (ol.offense_pct >= 0.5)
                            ].pfr.dropna()
                        )
                        now_ids = set(recent_ol.pfr.dropna())
                        state["coverage_ol_continuity"] = _rate(
                            len(prior_ids & now_ids), len(prior_ids | now_ids)
                        )
            history = {}
            if len(past) and not players.empty:
                subset = players[
                    (players.season == year)
                    & (players.week.isin(past.week))
                    & (players.team == t)
                ]
                total = past.targets.sum()
                last = past.tail(1)
                last_week = last.week.iloc[0]
                for gsis, player in subset.groupby("gsis"):
                    history[gsis] = (
                        _rate(player.targets.sum(), total),
                        _rate(
                            player.loc[player.week == last_week, "targets"].sum(),
                            last.targets.sum(),
                        ),
                    )
            state["past_targets"] = history
            team_tables[t] = state
        opp_tables = {}
        for t in set(part.opp.replace(TEAM).dropna()):
            if teams.empty:
                continue
            against = (
                teams[(teams.season == year) & (teams.week < week) & (teams.opp == t)]
                .sort_values("week")
                .tail(5)
            )
            if len(against):
                opp_tables[t] = {
                    "coverage_opponent_hit_rate": _rate(
                        against.qb_hits.sum(), against.dropbacks.sum()
                    ),
                    "coverage_opponent_sack_rate": _rate(
                        against.sacks.sum(), against.dropbacks.sum()
                    ),
                    "coverage_opponent_yards_per_rush": _rate(
                        against.rush_yd.sum(), against.carries.sum()
                    ),
                }
        snap_values = {}
        if not snaps.empty:
            subset = snaps[(snaps.season == year) & (snaps.week < week)].sort_values(
                "week"
            )
            for key, group in subset.groupby(["team", "pfr"]):
                snap_values[key] = float(group.tail(5).offense_pct.mean())
        prior_values = {}
        if not prior.empty:
            subset = prior[prior.season == year - 1]
            for gsis, group in subset.groupby("gsis"):
                prior_values[gsis] = _rate(
                    group.pass_snaps.sum(), group.team_dropbacks.sum()
                )
        for idx, row in part.iterrows():
            team = TEAM.get(row.team, row.team)
            opp = TEAM.get(row.opp, row.opp)
            pid = str(row.id)
            state = team_tables.get(team, {})
            for key, value in state.items():
                if key not in ("past_targets", "has_team_games"):
                    output.loc[idx, key] = value
            for key, value in opp_tables.get(opp, {}).items():
                output.loc[idx, key] = value
            gsis = links["gsis_id"].get(pid)
            pfr = links["pfr_id"].get(pid)
            history = state.get("past_targets", {}).get(gsis)
            if history:
                output.loc[idx, "route_target_share_5"] = history[0]
                output.loc[idx, "route_target_share_1"] = history[1]
            elif gsis and (team, pfr) in snap_values and state.get("has_team_games"):
                output.loc[idx, "route_target_share_5"] = 0.0
                output.loc[idx, "route_target_share_1"] = 0.0
            if (team, pfr) in snap_values:
                output.loc[idx, "route_snap_share_5"] = snap_values[team, pfr]
            if gsis in prior_values:
                output.loc[idx, "route_pass_snap_prior_season"] = prior_values[gsis]
            if pid in imported:
                output.loc[idx, "route_observed_share_5"] = imported[pid]
    return output
