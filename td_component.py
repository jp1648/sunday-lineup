"""Prior-only expected receiving TD counts from public NFL play-by-play.

Estimate how often each receiver gets each kind of opportunity. Estimate its
conversion separately to avoid treating a handful of touchdowns as stable skill.
The four buckets are mutually exclusive, in priority order.
"""

from functools import lru_cache

import duckdb
import pandas as pd

from data import D, read

BUCKETS = ("end_zone", "red_zone", "explosive", "other")
POSITIONS = ("WR", "TE", "RB")


@lru_cache(maxsize=1)
def _directory():
    ids = pd.read_csv(D / "ids.csv", dtype=str, usecols=["gsis_id", "sleeper_id"])
    ids = ids.dropna().drop_duplicates()
    ids = ids[~ids.gsis_id.duplicated(False) & ~ids.sleeper_id.duplicated(False)]
    return ids.set_index("gsis_id").sleeper_id, {
        key: row[0] for key, row in read("players")[0].items()
    }


@lru_cache(maxsize=5)
def _plays(year):
    """Aggregate before caching. An end-zone throw is inferred from depth."""
    file = D / f"pbp-{year}.parquet"
    if not file.exists():
        return pd.DataFrame(columns=["week", "id", "pos", "bucket", "n", "td"])
    with duckdb.connect() as db:
        rows = db.execute(
            """SELECT week, receiver_player_id,
                CASE WHEN air_yards >= yardline_100 THEN 'end_zone'
                     WHEN yardline_100 <= 20 THEN 'red_zone'
                     WHEN receiving_yards >= 20 THEN 'explosive'
                     ELSE 'other' END AS bucket,
                count(*) AS n, sum(coalesce(pass_touchdown,0)) AS td
               FROM read_parquet(?)
               WHERE season_type='REG' AND pass_attempt=1
                 AND play_type!='no_play' AND coalesce(two_point_attempt,0)=0
                 AND receiver_player_id IS NOT NULL
               GROUP BY ALL""",
            [str(file)],
        ).df()
    ids, positions = _directory()
    rows["id"] = rows.receiver_player_id.map(ids)
    rows["pos"] = rows.id.map(positions)
    return rows.dropna(subset=["id"])


def _rates(prior):
    """Previous season position mix and conversion rates, pooled for rare events."""
    totals = prior.groupby("bucket")[["n", "td"]].sum().reindex(BUCKETS, fill_value=0)
    mix = totals.n / totals.n.sum()
    rate = totals.td / totals.n.clip(lower=1)
    result = {}
    for pos in POSITIONS:
        group = prior[prior.pos == pos]
        stats = (
            group.groupby("bucket")[["n", "td"]].sum().reindex(BUCKETS, fill_value=0)
        )
        # League pseudocounts keep sparse position buckets (e.g. RB end-zone
        # targets) from producing extreme priors.
        weights = (stats.n + 100 * mix) / (stats.n.sum() + 100)
        conversion = (stats.td + 80 * rate) / (stats.n + 80)
        result[pos] = (weights.to_numpy(), conversion.to_numpy())
    return result


def _counts(rows):
    return rows.pivot_table(
        index="id", columns="bucket", values="n", aggfunc="sum", fill_value=0
    ).reindex(columns=BUCKETS, fill_value=0)


def predict(frame):
    """Expected receiving TDs, not a probability of scoring at least once.

    A missing prior season or unsupported position keeps the supplied forecast.
    For known positions, rookies start at their position's league conversion.
    All volume comes from pregame target forecasts, never realized targets.
    """
    data = frame.reset_index(drop=True)
    output = data.rec_td.fillna(0).clip(lower=0).astype(float).copy()
    targets = data.competition.fillna(data.rec_tgt).fillna(0).clip(lower=0)
    for year, sample in data[data.pos.isin(POSITIONS)].groupby("season"):
        prior = _plays(int(year) - 1)
        if prior.empty:
            continue
        current = _plays(int(year))
        rates = _rates(prior)
        previous = _counts(prior) * 0.5
        for week, batch in sample.groupby("week"):
            earlier = current[current.week < week]
            counts = (
                previous
                if earlier.empty
                else previous.add(_counts(earlier), fill_value=0)
            )
            for pos, rows in batch.groupby("pos"):
                mix, conversion = rates[pos]
                # Each player's opportunity mix has a 40-target position prior.
                buckets = (
                    counts.reindex(rows.id.astype(str), fill_value=0).to_numpy()
                    + 40 * mix
                )
                expectation = (buckets @ conversion) / buckets.sum(axis=1)
                output.loc[rows.index] = targets.loc[rows.index] * expectation
    output.index = frame.index
    return output.rename("receiving_td")
