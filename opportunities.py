"""Prior-only play context. Download missing NFL play-by-play on explicit refresh."""

import shutil
from collections import defaultdict
from functools import lru_cache
from urllib.request import urlopen

import duckdb
import numpy as np

from data import C, D, read
from model import P, hist, market


def download():
    for y in range(2023, C["season"] + 1):
        path = D / f"pbp-{y}.parquet"
        if path.exists():
            continue
        with (
            urlopen(
                f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.parquet",
                timeout=100,
            ) as src,
            path.with_suffix(".tmp").open("wb") as f,
        ):
            shutil.copyfileobj(src, f)
        path.with_suffix(".tmp").replace(path)


@lru_cache(None)
def log(y):
    file = str(D / f"pbp-{y}.parquet")
    with duckdb.connect() as db:
        drives = db.execute(
            """select week,posteam,defteam,count(distinct fixed_drive),sum(pass_attempt)-sum(sack),sum(rush_attempt),sum(passing_yards),sum(rushing_yards)
            from read_parquet(?) where season_type='REG' and posteam is not null and (pass_attempt=1 or rush_attempt=1)
            group by all order by week""",
            [file],
        ).fetchall()
        gl = db.execute(
            """select week,rusher_player_id,count(*) from read_parquet(?) where season_type='REG' and rush_attempt=1 and yardline_100<=5 group by all""",
            [file],
        ).fetchall()
    mapping = (
        hist.reset_index().drop_duplicates("gsis_id").set_index("gsis_id").id.to_dict()
    )
    goal = {(w, mapping.get(g)): c for w, g, c in gl}
    stats = defaultdict(list)
    for w in range(1, C["week"] if y == C["season"] else 18):
        for i, s in read(f"{y}-{w}-stats")[0].items():
            if not s.get("gp"):
                continue
            stats[i].append(
                (
                    w,
                    s.get("rec_tgt", 0),
                    s.get("rush_att", 0),
                    s.get("rec_air_yd", 0),
                    s.get("rec_rz_tgt", 0),
                    goal.get((w, i), 0),
                    s.get("off_snp", 0) / max(1, s.get("tm_off_snp", 0)),
                    s.get("pass_att", 0),
                )
            )
    return drives, stats


@lru_cache(None)
def context(y, w):
    # Remove each offense's pregame expected yards/attempt before crediting its opponent.
    attacks = defaultdict(list)
    against = defaultdict(list)
    counts = defaultdict(list)
    for week, t, d, n, pa, ra, py, ry in log(y)[0]:
        if week >= w:
            break
        prior = np.array([7.0, 4.3])
        expected = (4 * prior + np.sum(attacks[t], axis=0)) / (4 + len(attacks[t]))
        actual = np.array([(py or 0) / max(pa, 1), (ry or 0) / max(ra, 1)])
        against[d].append(actual / expected - 1)
        attacks[t].append(actual)
        counts[t].append((n, pa, ra))
    out = {}
    for t, (opp, _) in market(y, w).items():
        pace = (4 * np.array([10.5, 33.0, 27.0]) + np.sum(counts[t], axis=0)) / (
            4 + len(counts[t])
        )
        effect = np.clip(
            np.sum(against[opp], axis=0) / (8 + len(against[opp])), -0.2, 0.2
        )
        out[t] = (*pace, *np.broadcast_to(effect, 2))
    return out


def profile(y, w, i):
    g = [v for v in log(y)[1].get(i, []) if v[0] < w][-5:]
    if not g:
        return {}
    a = np.array(g)
    pos = P[i][0]
    work = a[:, 7] if pos == "QB" else a[:, 1] + a[:, 2]
    return {
        "games": len(g),
        "targets": a[:, 1].mean(),
        "carries": a[:, 2].mean(),
        "air": a[:, 3].sum() / max(1, a[:, 1].sum()),
        "red": a[:, 4].sum(),
        "goal": a[:, 5].sum(),
        "snap": a[:, 6].mean(),
        "work": work.mean(),
        "spread": work.std(),
        "attempts": a[:, 7].mean(),
    }


if __name__ == "__main__":
    download()
