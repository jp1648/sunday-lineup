"""Pregame personnel matchups from prior PFR coverage and line snaps."""

from functools import lru_cache
import duckdb
import numpy as np
import pandas as pd
from data import D

OL = {"C", "G", "T", "OL"}
BOX = {"LB", "S", "SS", "FS", "DB"}
CORNER = {"CB", "DB"}
FRONT = {"LB", "DE", "DT", "DL", "NT"}


@lru_cache(4)
def records(year):
    def load(prefix):
        return duckdb.read_parquet(str(D / f"{prefix}_{year}.parquet")).df()

    snap = load("snap_counts")
    stats = load("advstats_week_def")
    keys = ["week", "team", "pfr_player_id"]
    fields = [
        "def_targets",
        "def_yards_allowed",
        "def_completions_allowed",
        "def_pressures",
    ]
    return snap[snap.game_type == "REG"].merge(
        stats[keys + fields], on=keys, how="left", validate="many_to_one"
    )


def unit(history):
    """Only players active in the last game, weighted by last four games."""
    if history.empty:
        return {}
    recent = history[history.week.isin(sorted(history.week.unique())[-4:])]
    last = recent[recent.week == recent.week.max()]
    by_id = recent.groupby("pfr_player_id")
    names = last.set_index("pfr_player_id").player.to_dict()
    line = recent[recent.position.isin(OL) & (recent.offense_pct >= 0.6)]
    counts = line.pfr_player_id.value_counts().head(5)
    result = {"continuity": counts.sum() / (5 * recent.week.nunique())}
    defenders = last[last.defense_pct.ge(0.3)]
    for name, positions in [("wide", CORNER), ("short", BOX), ("front", FRONT)]:
        candidates = defenders[defenders.position.isin(positions)].pfr_player_id
        values = []
        for i in candidates.dropna().unique():
            sample = by_id.get_group(i)
            if not sample.def_targets.notna().any() and name != "front":
                continue
            targets = sample.def_targets.sum()
            value = (sample.def_yards_allowed.sum() + 8 * 7.5) / (targets + 8)
            snaps = sample.defense_snaps.sum()
            if name == "front":
                if not sample.def_pressures.notna().any():
                    continue
                value = (sample.def_pressures.sum() + 2) / (snaps + 100)
            values.append((snaps, i, value))
        if values:
            ranked = sorted(values, reverse=True)[:3]
            result[name] = np.average(
                [x[2] for x in ranked], weights=[x[0] for x in ranked]
            )
            result[name + "_lead"] = ranked[0][2]
            result[name + "_name"] = names[ranked[0][1]]
    return result


def build(rows):
    units = {}
    out = []
    labels = []
    for y, w, t, o, p in rows[["season", "week", "team", "opp", "pos"]].itertuples(
        index=False, name=None
    ):
        if (y, w) not in units:
            df = records(y)
            units[y, w] = {team: unit(v) for team, v in df[df.week < w].groupby("team")}
        own = units[y, w].get(t, {})
        defense = units[y, w].get(o, {})
        role = "wide" if p in ("WR", "QB") else "short"
        stats = {}
        label = {}
        if p in ("RB", "TE", "WR", "QB"):
            stats = dict(
                coverage_unit_ypt=defense.get(role),
                coverage_primary_ypt=defense.get(role + "_lead"),
                coverage_front_pressure=defense.get("front"),
                coverage_line_continuity=own.get("continuity"),
            )
            if "front" in defense and "continuity" in own:
                stats["coverage_pressure_risk"] = defense["front"] * (
                    2 - own["continuity"]
                )
            label = dict(
                defender=defense.get(role + "_name"), rusher=defense.get("front_name")
            )
        out.append(stats)
        labels.append(label)
    return pd.DataFrame(out, index=rows.index, dtype=float), labels
