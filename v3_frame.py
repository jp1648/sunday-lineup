"""Shared V3 pregame inputs. Outcomes are kept in a separate table."""

import pandas as pd
import numpy as np
from components import ALIASES, KEY
from data import C, D, read, ppr_rules
from model import P, projection, market
from lineup import points
from v2_runtime import conditions

POSITIONS = ("QB", "RB", "WR", "TE", "K", "DEF")
STATS = "pass_att pass_yd pass_td pass_int pass_sack rush_att rush_yd rush_td rec rec_tgt rec_yd rec_td fga fgm fgm_yds fgm_50p xpm sack int pts_allow yds_allow ff fum_rec def_td".split()


def rows(year, week, directory, lines):
    games = market(year, week)
    rules = ppr_rules()
    for i, a in lines.items():
        pos, t = directory.get(i, (None, None))[:2]
        team = ALIASES.get(t, t)
        if pos not in POSITIONS or team not in games:
            continue
        yield dict(
            season=year,
            week=week,
            id=i,
            pos=pos,
            team=team,
            opp=games[team][0],
            sleeper=projection(i, a, rules),
            **{k: a.get(k, 0.0) for k in STATS},
        )


def archive():
    names = {}
    for i, a in P.items():
        names.setdefault((a[0], a[3]), []).append(i)
    inputs = []
    targets = []
    for year in range(C["season"] - 2, C["season"] + 1):
        ro = pd.read_csv(
            D / f"roster_weekly_{year}.csv",
            dtype={"sleeper_id": str},
            usecols=[
                "week",
                "sleeper_id",
                "team",
                "position",
                "full_name",
                "game_type",
            ],
        )
        for week in range(1, C["week"] if year == C["season"] else 18):
            directory = {i: a[:2] for i, a in P.items() if a[0] == "DEF"}
            for row in ro[(ro.week == week) & (ro.game_type == "REG")].itertuples():
                i = row.sleeper_id
                if pd.isna(i):
                    match = names.get((row.position, row.full_name), [])
                    if len(match) != 1:
                        continue
                    i = match[0]
                directory[i] = (row.position, row.team)
            scores = read(f"{year}-{week}-stats")[0]
            for r in rows(year, week, directory, read(f"{year}-{week}-projections")[0]):
                inputs.append(r)
                a = scores.get(r["id"], {})
                if not a.get("gp"):
                    continue
                targets.append(
                    {
                        **{k: r[k] for k in KEY},
                        "actual": round(points(a, ppr_rules()), 2),
                        "y_snaps": a.get("off_snp", 0)
                        if a.get("tm_off_snp")
                        else np.nan,
                        "y_carries": a.get("rush_att", 0),
                        "y_targets": a.get("rec_tgt", 0),
                        "y_td": int((a.get("rush_td", 0) + a.get("rec_td", 0)) > 0),
                        "y_ry": a.get("rush_yd", 0),
                        "y_ty": a.get("rec_yd", 0),
                    }
                )
    return pd.DataFrame(inputs), pd.DataFrame(targets)


def common(frame):
    import market_lab, script_lab

    keys = ["season", "week", "team", "opp"]
    x = frame.merge(conditions(), on=keys, how="left", validate="many_to_one")
    assert x.id.equals(frame.id)
    x["week_num"] = x.week
    x["implied_ypc"] = x.rush_yd / x.rush_att.clip(lower=1)
    x["implied_ypt"] = x.rec_yd / x.rec_tgt.clip(lower=1)
    x["implied_td"] = 1 - np.exp(-x.rush_td - x.rec_td)
    ctx = frame[KEY + ["team", "opp", "sleeper"]]
    return pd.concat([x, market_lab.features(ctx), script_lab.features(ctx)], axis=1)


def join(x):
    import v3_usage, v3_situations

    data = x[KEY + ["team", "opp", "sleeper", "rush_att", "rec_tgt"]]
    for module in (v3_usage, v3_situations):
        v = module.features(data.copy())
        if not x.index.equals(v.index):
            raise ValueError("row order changed")
        x = pd.concat([x, v], axis=1, verify_integrity=True)
    return x[
        (x.sleeper >= 4) | ((x.pos == "DEF") & (x.pts_allow > 0) & (x.sleeper > -4))
    ].reset_index(drop=True)


if __name__ == "__main__":
    x, y = archive()
    print("slate", len(x), flush=True)
    common(x).to_csv(D / "v3-context.csv", index=False)
    y.to_csv(D / "v3-labels.csv", index=False)
