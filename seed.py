"""One-time compact training seed. Excludes account, roster and league identifiers."""
import os
import json
import duckdb
from zipfile import ZipFile, ZIP_DEFLATED
from data import C, D, read


def export():
    path = D / "training-seed.zip"
    history = D / "player-games.parquet"
    with duckdb.connect(os.environ["NFL_DB"], read_only=True) as db:
        db.execute("""COPY (SELECT season,week,season_type,player_id,team,opponent_team,
        position,carries,targets,receptions,attempts,rushing_yards,receiving_yards,
        passing_yards,sacks_suffered,def_qb_hits FROM player_game
        WHERE season_type='REG' AND season>=2023 AND season*100+week < ?)
        TO ? (FORMAT parquet)""", [100*C["season"]+C["week"], str(history)])
    matches = {}
    for y in (C["season"]-1, C["season"]):
        for w in range(1, C["week"] if y == C["season"] else 18):
            key = f"{y}-{w}-match"
            matches[key] = sorted({i for r in read(key) for i in r["players"] or []})
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        z.write(history, history.name)
        z.writestr("matches.json", json.dumps(matches))
    print("Seed weeks", len(matches), "bytes", path.stat().st_size)


if __name__ == "__main__":
    export()
