"""Pregame team script, workload and timestamp-aware injury features.

Retrospective reports without timestamps can be requested for sensitivity analysis.
They do not establish what was known at lineup lock and must not train live models.
"""

import json
from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

from data import C, D, read

TEAM = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS"}


def code(value):
    return TEAM.get(value, value)


def flag(status, practice):
    status = str(status or "").lower()
    practice = str(practice or "").lower()
    return {
        "out": float(status in ("out", "ir", "pup", "sus")),
        "doubtful": float(status == "doubtful"),
        "questionable": float(status == "questionable"),
        "dnp": float("did not" in practice or practice == "dnp"),
        "limited": float("limited" in practice),
    }


@lru_cache(None)
def schedules():
    df = pd.read_csv(D / "lines.csv", low_memory=False)
    result = {}
    for row in df[df.game_type == "REG"].itertuples():
        if pd.isna(row.gameday) or pd.isna(row.gametime):
            continue
        start = pd.Timestamp(
            row.gameday + " " + row.gametime, tz="America/New_York"
        ).tz_convert("UTC")
        for team, side in ((code(row.home_team), -1), (code(row.away_team), 1)):
            spread = float(row.spread_line) if pd.notna(row.spread_line) else np.nan
            total = float(row.total_line) if pd.notna(row.total_line) else np.nan
            result[(int(row.season), int(row.week), team)] = (
                start,
                side * spread,
                total,
            )
    return result


@lru_cache(None)
def id_map():
    df = (
        pd.read_csv(D / "ids.csv", dtype=str, usecols=["gsis_id", "sleeper_id"])
        .dropna()
        .drop_duplicates()
    )
    df = df[~df.gsis_id.duplicated(False) & ~df.sleeper_id.duplicated(False)]
    return dict(zip(df.gsis_id, df.sleeper_id))


@lru_cache(None)
def reports(year):
    path = D / f"injuries-{year}.parquet"
    if not path.exists():
        return {}
    data = duckdb.execute("select * from read_parquet(?)", [str(path)]).df()
    data = data[data.game_type == "REG"]
    links = id_map()
    result = {}
    for row in data.to_dict("records"):
        pid = links.get(row["gsis_id"])
        if not pid:
            continue
        week = int(row["week"])
        start = schedules().get((year, week, code(row["team"])))
        modified = row.get("date_modified")
        valid = False
        if start and pd.notna(modified):
            try:
                stamp = pd.Timestamp(modified)
                valid = bool(stamp.tzinfo and stamp.tz_convert("UTC") < start[0])
            except (ValueError, TypeError):
                pass
        result[(week, pid)] = (
            flag(row.get("report_status"), row.get("practice_status")),
            valid,
        )
    return result


@lru_cache(None)
def live_context(year, week):
    path = D / f"context-{year}-{week}.json"
    if not path.exists():
        return {}, None
    try:
        context = json.loads(path.read_text())
        stamp = pd.Timestamp(context["updated"])
        if not stamp.tzinfo:
            return {}, None
        return context.get("injuries", {}), stamp.tz_convert("UTC")
    except (KeyError, TypeError, ValueError, OSError):
        return {}, None


@lru_cache(None)
def previous_players(year, week):
    """Only earlier player appearances define team and role; never this week's box score."""
    h = pd.read_csv(D / "history.csv", dtype={"id": str}, low_memory=False)
    h = h[(h.season == year) & (h.week < week) & h.id.notna()]
    h = h.sort_values("week").drop_duplicates("id", keep="last")
    result = {r.id: code(r.team) for r in h.itertuples() if pd.notna(r.team)}
    if year == C["season"] and week == C["week"]:
        for pid, row in read("players")[0].items():
            if row[1]:
                result[pid] = code(row[1])
    return result


@lru_cache(None)
def team_history(year, week):
    """Prior-play-game pace and play-calling tendencies, filtered before week."""
    path = D / f"pbp-{year}.parquet"
    if not path.exists():
        return {}
    sql = """SELECT posteam AS team,week,
        sum(case when pass_attempt=1 or sack=1 then 1 else 0 end) AS passes,
        sum(case when rush_attempt=1 then 1 else 0 end) AS rushes,
        sum(case when qtr>=3 and score_differential < -7 and pass_attempt=1 then 1 else 0 end) AS trailing_pass,
        sum(case when qtr>=3 and score_differential < -7 and (pass_attempt=1 or rush_attempt=1) then 1 else 0 end) AS trailing_plays
        FROM read_parquet(?) WHERE season_type='REG' AND week<? AND posteam IS NOT NULL
        AND (pass_attempt=1 OR rush_attempt=1 OR sack=1) GROUP BY 1,2 ORDER BY 2"""
    frame = duckdb.execute(sql, [str(path), week]).df()
    result = {}
    for team, rows in frame.groupby("team"):
        rows = rows.tail(5)
        n = len(rows)
        plays = rows.passes + rows.rushes
        result[code(team)] = {
            "script_pace": float((plays.sum() + 60 * 3) / (n + 3)),
            "script_pass_rate": float(
                (rows.passes.sum() + 0.59 * 180) / (plays.sum() + 180)
            ),
            "script_trailing_pass_rate": float(
                (rows.trailing_pass.sum() + 0.65 * 50)
                / (rows.trailing_plays.sum() + 50)
            ),
        }
    return result


def get_injury(pid, team, year, week, retrospective=False):
    """The current snapshot is usable only if its own timestamp precedes kickoff."""
    start = schedules().get((year, week, team))
    live, stamp = live_context(year, week)
    if start and stamp is not None and stamp < start[0] and pid in live:
        a = live[pid]
        return flag(a[0], a[3] if len(a) > 3 else None), True
    item = reports(year).get((week, pid))
    if item and (retrospective or item[1]):
        return item[0], item[1]
    return None, False


def features(rows, retrospective=False):
    """Numeric frame keyed by input index, with no current-week outcome values.

    ``retrospective=True`` adds final weekly reports even when timestamps are
    unavailable. Those extra ``injury_final_*`` columns are for sensitivity only.
    """
    output = []
    for (year, week), group in rows.groupby(["season", "week"], sort=False):
        year, week = int(year), int(week)
        prior = reports(year)
        prevteams = previous_players(year, week)
        pace = team_history(year, week)
        previous = {}
        for lookback in range(max(1, week - 3), week):
            path = D / f"{year}-{lookback}-stats.csv"
            if path.exists():
                for pid, stats in read(path.stem)[0].items():
                    if stats.get("gp"):
                        previous.setdefault(pid, []).append(
                            float(stats.get("rush_att", 0))
                            + float(stats.get("rec_tgt", 0))
                        )
        unavailable = {}
        for pid, team in prevteams.items():
            state, known = get_injury(pid, team, year, week)
            if state and known and state["out"]:
                unavailable.setdefault(team, {})[pid] = float(
                    np.mean(previous.get(pid, [0]))
                )
        for i, r in group.iterrows():
            team = code(r.team)
            slate = schedules().get((year, week, team))
            values = {
                "script_line": (slate[1] if slate else np.nan),
                "script_total": (slate[2] if slate else np.nan),
            }
            values.update(pace.get(team, {}))
            current, known = get_injury(str(r.id), team, year, week)
            earlier = prior.get((week - 1, str(r.id)))
            values["injury_current_known"] = float(known)
            for k in ("out", "doubtful", "questionable", "dnp", "limited"):
                values["injury_current_" + k] = (
                    current[k] if current and known else np.nan
                )
                values["injury_previous_" + k] = earlier[0][k] if earlier else np.nan
            lost = unavailable.get(team, {})
            values["script_missing_teammate_work"] = (
                sum(v for p, v in lost.items() if p != str(r.id)) if lost else np.nan
            )
            if retrospective:
                final, trusted = get_injury(
                    str(r.id), team, year, week, retrospective=True
                )
                for k in ("out", "doubtful", "questionable", "dnp", "limited"):
                    values["injury_final_" + k] = final[k] if final else np.nan
                values["injury_final_timestamp_verified"] = float(trusted)
            output.append((i, values))
    return pd.DataFrame.from_dict(dict(output), orient="index").reindex(rows.index)


def scenario(pos, team_shock, role_share, lost_work, active=1):
    """Zero-centered script and conditional workload factor for scenario testing.

    Team shock is shared across a team's players and represents an unexpected
    lead. Backfield work increases in positive scripts; target-heavy roles move
    the other direction. ``lost_work`` is projected eligible teammate touches,
    after availability sampling. These coefficients are assumptions until tested.
    """
    z = np.asarray(team_shock, dtype=float)
    availability = np.clip(np.asarray(active, dtype=float), 0, 1)
    share = np.clip(np.asarray(role_share, dtype=float), 0, 1)
    lost = np.maximum(0, np.asarray(lost_work, dtype=float))
    script = {"RB": 0.08, "WR": -0.055, "TE": -0.045, "QB": -0.04}.get(pos, 0.0)
    factor = np.maximum(0, 1 + script * z + np.minimum(0.35, 0.018 * lost * share))
    return availability * factor


@lru_cache(None)
def fit_script(year, week):
    """Fit a regularized pass/rush relationship using prior game states only.

    Score differential is the offense's lead at the snap. This observational
    relationship is used to form game scenarios, not as an estimate of causality.
    """
    from scipy.optimize import minimize
    from scipy.special import expit

    blocks = []
    for season in range(year - 2, year + 1):
        path = D / f"pbp-{season}.parquet"
        if not path.exists():
            continue
        stop = week if season == year else 19
        df = duckdb.execute(
            """SELECT CAST(ROUND(least(30,greatest(-30,score_differential))/3) AS INTEGER) AS bin,
            SUM(CASE WHEN pass_attempt=1 OR sack=1 THEN 1 ELSE 0 END) AS pass_count,
            COUNT(*) AS n FROM read_parquet(?) WHERE season_type='REG' AND week<?
            AND qtr IN (3,4) AND score_differential IS NOT NULL
            AND (pass_attempt=1 OR rush_attempt=1 OR sack=1)
            AND COALESCE(qb_kneel,0)=0 AND COALESCE(qb_spike,0)=0 GROUP BY 1""",
            [str(path), stop],
        ).df()
        blocks.append(df)
    if not blocks:
        return None
    data = pd.concat(blocks).groupby("bin", as_index=False)[["pass_count", "n"]].sum()
    if data.n.sum() < 1000:
        return None
    x = data["bin"].to_numpy() * 0.3
    n = data.n.to_numpy()
    y = data.pass_count.to_numpy()

    def objective(b):
        logits = b[0] + b[1] * x
        loss = np.sum(n * np.logaddexp(0, logits) - y * logits) + 10 * b[1] ** 2
        resid = n * expit(logits) - y
        return float(loss), np.array([resid.sum(), resid @ x + 20 * b[1]])

    result = minimize(objective, np.zeros(2), jac=True, method="BFGS")
    if not result.success and np.max(np.abs(result.jac)) > 1e-3:
        raise ValueError("Game-script fit did not converge")
    return {
        "intercept": float(result.x[0]),
        "slope": float(result.x[1]),
        "plays": int(n.sum()),
        "through": [int(year), int(week) - 1],
    }


def fitted_scenario(pos, team_shock, role_share, lost_work, active, model):
    """Apply fitted pass/rush changes to correlated lead scenarios.

    Caller supplies a common standard-normal shock for each team and simulates
    teammate availability separately. Share describes the player's fraction of
    a missing teammate's opportunities and should be learned independently.
    The score-only relationship is observational, with a 10-point shock scale.
    """
    from scipy.special import expit

    z = np.asarray(team_shock, dtype=float)
    if model is None or pos not in ("RB", "WR", "TE", "QB"):
        return np.asarray(active, dtype=float)
    baseline = expit(model["intercept"])
    pass_rate = expit(model["intercept"] + model["slope"] * z)
    factor = (
        ((1 - pass_rate) / (1 - baseline)) if pos == "RB" else (pass_rate / baseline)
    )
    factor = np.clip(factor, 0.6, 1.4)
    if factor.ndim and factor.size > 1:
        factor = factor / np.mean(factor)
    transfer = np.minimum(
        0.35, 0.018 * np.maximum(0, lost_work) * np.clip(role_share, 0, 1)
    )
    return np.asarray(active, dtype=float) * (factor + transfer)


def injury_group(state):
    """Classify a timestamp-verified injury/practice report."""
    status = (
        "out"
        if state["out"]
        else "doubtful"
        if state["doubtful"]
        else "questionable"
        if state["questionable"]
        else "other"
    )
    practice = "dnp" if state["dnp"] else "limited" if state["limited"] else "other"
    return status + ":" + practice


@lru_cache(None)
def report_positions(year):
    path = D / f"injuries-{year}.parquet"
    if not path.exists():
        return {}
    data = duckdb.execute(
        "select gsis_id,position from read_parquet(?)", [str(path)]
    ).df()
    links = id_map()
    return {
        links[r.gsis_id]: r.position for r in data.itertuples() if r.gsis_id in links
    }


@lru_cache(None)
def fit_availability(year, week):
    """Estimate active probabilities from timestamp-verified past reports.

    Eligible outcomes include missed games. A player must have a matched Sleeper
    ID and a supported fantasy position. Historical final reports without a
    pre-kickoff timestamp are excluded. This does not infer in-game injury risk.
    """
    by_group = {}
    for season in range(max(2023, year - 3), year + 1):
        archive = reports(season)
        positions = report_positions(season)
        stop = week if season == year else 19
        for w in range(1, stop):
            path = D / f"{season}-{w}-stats.csv"
            if not path.exists():
                continue
            stats = read(path.stem)[0]
            for (rw, pid), (state, trusted) in archive.items():
                if (
                    rw != w
                    or not trusted
                    or positions.get(pid) not in ("QB", "RB", "WR", "TE", "K")
                ):
                    continue
                key = injury_group(state)
                active = int(bool(stats.get(pid, {}).get("gp")))
                counts = by_group.setdefault(key, [0, 0])
                counts[0] += active
                counts[1] += 1
    # Shrink sparse practice/status groups toward fixed preseason assumptions.
    priors = {"out": 0.04, "doubtful": 0.15, "questionable": 0.82, "other": 0.96}
    result = {}
    for status, prior in priors.items():
        for practice in ("dnp", "limited", "other"):
            key = status + ":" + practice
            active, total = by_group.get(key, (0, 0))
            result[key] = {
                "p": (active + 20 * prior) / (total + 20),
                "active": active,
                "n": total,
            }
    return {"as_of": [int(year), int(week)], "groups": result}


def availability(model, state):
    """Return None when the individual's current report is not verified."""
    if state is None or model is None:
        return None
    return model["groups"][injury_group(state)]["p"]
