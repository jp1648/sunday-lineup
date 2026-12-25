"""Weekly performance export from the local database, with an online PPR audit."""

import os
from urllib.request import urlopen

import duckdb
import pandas as pd

from data import C, D, ppr_rules, read
from lineup import FIELDS


def build():
    ids = D / "ids.csv"
    if not ids.exists():
        with urlopen(
            "https://raw.githubusercontent.com/dynastyprocess/data/master/files/db_playerids.csv",
            timeout=90,
        ) as f:
            ids.write_bytes(f.read())
    links = (
        pd.read_csv(ids, dtype=str, usecols=["gsis_id", "sleeper_id"])
        .dropna()
        .drop_duplicates()
    )
    links = links[
        ~links.gsis_id.duplicated(False) & ~links.sleeper_id.duplicated(False)
    ]
    rules = ppr_rules()

    def score(r):
        return "+".join(
            f"coalesce({col},0)*{float(r.get(k, 0))}" for k, col in FIELDS.items()
        )

    kicking = """3*coalesce(fg_made,0)+coalesce(pat_made,0)-coalesce(pat_missed,0)-coalesce(fg_missed,0)
    +0.1*coalesce(list_sum(list_transform(string_split(fg_made_list,';'), lambda x: greatest(try_cast(x as integer)-30,0))),0)"""
    with duckdb.connect(os.environ["NFL_DB"], read_only=True) as db:
        df = db.execute(f"""select season,week,player_id as gsis_id,player_display_name as name,
        position,team,opponent_team,fantasy_points_ppr as local_ppr,
        round(({score(rules)})+({kicking})+6*coalesce(special_teams_tds,0)+6*coalesce(fumble_recovery_tds,0),2) as league_points
        from player_game where season_type='REG' and position in ('QB','RB','WR','TE','K')
        order by season,week,player_id""").df()
    df = df.merge(links, how="left", on="gsis_id").rename(columns={"sleeper_id": "id"})
    online = []
    for y in range(2023, C["season"] + 1):
        for w in range(1, C["week"] if y == C["season"] else 18):
            for i, x in read(f"{y}-{w}-stats")[0].items():
                if x.get("gp"):
                    online.append(
                        (
                            y,
                            w,
                            i,
                            x.get("pts_ppr", 0),
                            round(sum(x.get(k, 0) * v for k, v in rules.items()), 2),
                        )
                    )
    check = pd.DataFrame(
        online, columns=["season", "week", "id", "sleeper_ppr", "sleeper_league"]
    )
    df = df.merge(
        check, on=["season", "week", "id"], how="left", validate="many_to_one"
    )
    df.to_csv(D / "history.csv", index=False)
    meta = read(str(C["season"]))[0]
    roster = {i: int(t) for t, v in meta["teams"].items() for i in v["players"]}
    players = read("players")[0]
    detail = (
        df[df.id.isin(roster)]
        .drop(columns=["sleeper_ppr", "sleeper_league"])
        .merge(check[check.id.isin(roster)], how="outer", on=["season", "week", "id"])
    )
    detail["roster"] = detail.id.map(roster)
    detail["name"] = detail.id.map(lambda i: players[i][3] or i)
    detail["position"] = detail.position.fillna(detail.id.map(lambda i: players[i][0]))
    detail["ppr_points"] = detail.sleeper_league.fillna(detail.league_points)
    detail["source"] = detail.sleeper_league.notna().map(
        {True: "Sleeper", False: "nflverse"}
    )
    detail = detail.drop(
        columns=["local_ppr", "sleeper_ppr", "league_points", "sleeper_league"]
    )
    detail.sort_values(["roster", "name", "season", "week"]).to_csv(
        D / "roster_history.csv", index=False
    )
    print("Roster coverage", detail.id.nunique(), len(roster))

    print(len(df), df.season.min(), df.season.max())
    q = df[df.sleeper_ppr.notna() & (df.position != "K")].copy()
    q["ppr_match"] = (q.local_ppr - q.sleeper_ppr).abs() < 0.005
    q["league_match"] = (q.league_points - q.sleeper_league).abs() < 0.005
    print(q.groupby("season")[["ppr_match", "league_match"]].agg(["size", "sum"]))
    print(df[df.season >= 2023].groupby(["season", "position"]).id.count())


if __name__ == "__main__":
    build()
