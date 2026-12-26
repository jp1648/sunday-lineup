"""Prior-game workload and projected teammate competition for V3.

Only the requested week's schedule and projected opportunities are contemporaneous.
An absent name in the projected room means unprojected work, not a verified injury.
"""

from collections import defaultdict, deque
from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

from data import D, C, read

ALIASES = {"WSH": "WAS", "LAR": "LA", "JAC": "JAX"}
FIELDS = (
    "snaps",
    "snap_share",
    "starts",
    "carries",
    "targets",
    "touch_rate",
    "redzone",
    "goal_line",
    "third_down",
    "two_minute",
    "rush_yd",
    "rec_yd",
    "receptions",
    "pass_att",
    "pass_yd",
    "td",
)
ROOM = ("carries", "targets", "lead_share", "starters_share", "rotation", "team_snaps")


@lru_cache(maxsize=1)
def _schedule():
    games = pd.read_csv(D / "lines.csv", low_memory=False)
    schedule = {}
    for g in games[games.game_type.eq("REG") & games.season.ge(2023)].itertuples():
        for side in ("home", "away"):
            t = getattr(g, side + "_team")
            schedule[g.season, g.week, t] = (
                pd.Timestamp(g.gameday).toordinal(),
                getattr(g, side + "_coach"),
            )
    return schedule


@lru_cache(maxsize=1)
def _ids():
    table = pd.read_csv(
        D / "ids.csv", dtype=str, usecols=["gsis_id", "sleeper_id"]
    ).dropna()
    return table.set_index("gsis_id").sleeper_id.to_dict()


def _source(y, stop):
    ids = _ids()
    games = {}
    role = {}
    with duckdb.connect() as db:
        for path in ("player-games.parquet", "current.parquet"):
            for w, g, t, p in db.execute(
                """
                SELECT week,player_id,team,position FROM read_parquet(?)
                WHERE season=? AND season_type='REG' AND week<? AND position IN ('RB','WR','TE','QB','K','FB')
                """,
                [str(D / path), y, stop],
            ).fetchall():
                if g in ids:
                    games[w, ids[g]] = (t, "RB" if p == "FB" else p)
        path = D / f"pbp-{y}.parquet"
        if path.exists():
            for w, g, goal, third, late in db.execute(
                """
                SELECT week, coalesce(rusher_player_id,receiver_player_id),
                       count(*) FILTER(WHERE rush_attempt=1 AND yardline_100<=5),
                       count(*) FILTER(WHERE down=3),
                       count(*) FILTER(WHERE qtr IN (2,4) AND half_seconds_remaining<=120)
                FROM read_parquet(?) WHERE season_type='REG' AND week<?
                  AND (rush_attempt=1 OR pass_attempt=1)
                  AND (rusher_player_id IS NOT NULL OR receiver_player_id IS NOT NULL)
                GROUP BY 1,2
                """,
                [str(path), stop],
            ).fetchall():
                if g in ids:
                    role[w, ids[g]] = (goal, third, late)
    return games, role


@lru_cache(maxsize=5)
def _season(y, stop):
    games, role = _source(y, stop)
    records = {}
    for w in range(1, stop):
        played = {}
        for i, s in read(f"{y}-{w}-stats")[0].items():
            if not s.get("gp"):
                continue
            t, pos = games.get((w, i), (None, None))
            if not t and (y, w, ALIASES.get(i, i)) in _schedule():
                t, pos = ALIASES.get(i, i), "DEF"
            if not t and not (
                s.get("off_snp")
                or s.get("rush_att")
                or s.get("rec_tgt")
                or s.get("fga")
            ):
                continue
            c, targets = s.get("rush_att", 0), s.get("rec_tgt", 0)
            team_snaps = s.get("tm_off_snp", 0)
            snaps = s.get("off_snp", 0) if team_snaps else np.nan
            pbp = role.get((w, i), (0.0, 0.0, 0.0))
            played[i] = (
                t,
                pos,
                team_snaps,
                np.array(
                    [
                        snaps,
                        snaps / team_snaps if team_snaps else np.nan,
                        s.get("gs", 0),
                        c,
                        targets,
                        (c + s.get("rec", 0)) / snaps if snaps > 0 else np.nan,
                        s.get("rush_rz_att", 0) + s.get("rec_rz_tgt", 0),
                        *pbp,
                        s.get("rush_yd", 0),
                        s.get("rec_yd", 0),
                        s.get("rec", 0),
                        s.get("pass_att", 0),
                        s.get("pass_yd", 0),
                        s.get("rush_td", 0) + s.get("rec_td", 0),
                    ],
                    dtype=float,
                ),
            )
        records[w] = played
    return records


def _vector_average(a):
    count = np.isfinite(a).sum(axis=0)
    return np.divide(
        np.nansum(a, axis=0), count, where=count > 0, out=np.full(a.shape[1], np.nan)
    )


def _personal(out, hist, year, week, day, team):
    # The live service reads this season plus its immediate predecessor.
    # A longer replay must not grant long-absent players extra history.
    hist = [v for v in hist if v[0] >= year - 1]
    if not hist:
        return
    y, w, t, last, _ = hist[-1]
    out["days_since_play"] = day - last
    out["weeks_since_play"] = week - w if year == y else np.nan
    out["team_change"] = float(t != team) if t else np.nan
    out["return_gap"] = float(day - last >= 21) if np.isfinite(day - last) else np.nan
    values = np.array([v[-1] for v in hist])
    out["history_size"] = len(values)
    for n in (1, 3, 5):
        avg = values[-1] if n == 1 else _vector_average(values[-n:])
        for key, val in zip(FIELDS[:10], avg):
            out[f"{key}_{n}"] = val
    totals = np.nansum(values, axis=0)
    out["rush_efficiency"] = (totals[10] + 4.2 * 20) / (totals[3] + 20)
    out["target_efficiency"] = (totals[11] + 7 * 10) / (totals[4] + 10)
    out["catch_rate"] = (totals[12] + 6.5) / (totals[4] + 10)
    out["pass_efficiency"] = (totals[14] + 7 * 30) / (totals[13] + 30)
    out["tds_per_game"] = totals[15] / len(values)
    out["snap_trend"] = out["snap_share_1"] - out["snap_share_5"]
    out["work_change"] = (
        out["own_carries"] + out["own_targets"] - out["carries_3"] - out["targets_3"]
    )


def _update_rooms(rooms, played, year, week, schedule, players):
    byroom = defaultdict(dict)
    for i, (team, pos, team_snaps, v) in played.items():
        day, coach = schedule.get((year, week, team), (np.nan, None))
        players[i].append((year, week, team, day, v))
        if team and pos:
            byroom[team, pos][i] = (v[3], v[4], v[2], team_snaps)
    for key, room in byroom.items():
        team, pos = key
        coach = schedule.get((year, week, team), (None, None))[1]
        arr = np.array(list(room.values()))
        work = arr[:, 0] + arr[:, 1]
        share = work / max(1, work.sum())
        summary = np.array(
            [
                arr[:, 0].sum(),
                arr[:, 1].sum(),
                share.max(),
                share @ arr[:, 2],
                1 - share @ share,
                arr[:, 3].max(),
            ]
        )
        rooms[key].append((coach, summary, room))


def _room(history, projected, coach):
    if not history:
        return {}
    prior = np.array([r[1] for r in history])
    out = {"room_" + k: v for k, v in zip(ROOM, prior.mean(axis=0))}
    same = [r[1] for r in history if isinstance(coach, str) and r[0] == coach]
    if same:
        out["coach_lead_share"] = np.mean([s[2] for s in same])
        out["coach_starter_share"] = np.mean([s[3] for s in same])
    vacated = np.zeros(2)
    for _, _, past in list(history)[-3:]:
        for i, vals in past.items():
            if i not in projected:
                vacated += vals[:2]
    out["vacated_carries"], out["vacated_targets"] = vacated / min(3, len(history))
    return out


COLUMNS = [
    *("room_" + k for k in ROOM),
    "coach_lead_share",
    "coach_starter_share",
    "vacated_carries",
    "vacated_targets",
    "own_carries",
    "own_targets",
    "proj_carry_share",
    "proj_target_share",
    "competing_carries",
    "competing_targets",
    "days_since_play",
    "weeks_since_play",
    "team_change",
    "return_gap",
    "history_size",
    *(f"{key}_{n}" for n in (1, 3, 5) for key in FIELDS[:10]),
    "rush_efficiency",
    "target_efficiency",
    "catch_rate",
    "pass_efficiency",
    "tds_per_game",
    "snap_trend",
    "work_change",
]


def features(frame):
    """Compute numerical signals in the incoming order, before ingesting each week's outcomes."""
    if frame.empty:
        return pd.DataFrame(index=frame.index, columns=COLUMNS, dtype=float).add_prefix(
            "u_"
        )
    x = frame[["season", "week", "id", "team", "pos"]].copy().reset_index(drop=True)
    x["team"] = x.team.replace(ALIASES)
    for k in ("rush_att", "rec_tgt"):
        x[k] = (
            pd.to_numeric(frame[k], errors="coerce").fillna(0).clip(lower=0).to_numpy()
            if k in frame
            else 0.0
        )
    schedule = _schedule()
    players = defaultdict(lambda: deque(maxlen=5))
    rooms = defaultdict(lambda: deque(maxlen=5))
    output = [{} for _ in range(len(x))]
    weeks = x.groupby(["season", "week"]).indices
    first, last = int(x.season.min()), int(x.season.max())
    for year in range(max(2023, first - 1), last + 1):
        stop = int(x.loc[x.season == year, "week"].max()) if year == last else 18
        if year == C["season"] and stop > C["week"]:
            raise ValueError("Usage inputs exceed available pregame history")
        stats = _season(year, stop)
        for week in range(1, stop + 1):
            if (year, week) in weeks:
                batch = x.iloc[weeks[year, week]]
                for (team, pos), room in batch.groupby(["team", "pos"]):
                    day, coach = schedule.get((year, week, team), (np.nan, None))
                    rows = list(room.itertuples())
                    active = {r.id for r in rows if r.rush_att + r.rec_tgt > 0}
                    common = _room(rooms[team, pos], active, coach)
                    carries = sum(r.rush_att for r in rows)
                    targets = sum(r.rec_tgt for r in rows)
                    for r in rows:
                        out = output[r.Index]
                        out.update(common)
                        out.update(
                            own_carries=r.rush_att,
                            own_targets=r.rec_tgt,
                            proj_carry_share=r.rush_att / max(1, carries),
                            proj_target_share=r.rec_tgt / max(1, targets),
                            competing_carries=max(
                                (o.rush_att for o in rows if o.id != r.id), default=0.0
                            ),
                            competing_targets=max(
                                (o.rec_tgt for o in rows if o.id != r.id), default=0.0
                            ),
                        )
                        _personal(out, players[r.id], year, week, day, team)
            if week < stop:
                _update_rooms(rooms, stats[week], year, week, schedule, players)
    return pd.DataFrame(
        output, index=frame.index, columns=COLUMNS, dtype=float
    ).add_prefix("u_")
