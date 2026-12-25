"""Calibrate central 80% intervals on earlier years only."""

from functools import lru_cache

import numpy as np
import pandas as pd

from data import D


def band(value):
    return ["<8", "8–12", "12–16", "16–20", "20+"][
        int(np.searchsorted([8, 12, 16, 20], value, side="right"))
    ]


def corrections(df):
    result = {}
    for key, rows in df.groupby(["engine", "pos"]):
        miss = np.maximum(rows.low - rows.actual, rows.actual - rows.high)
        k = min(len(miss), int(np.ceil(0.8 * (len(miss) + 1))))
        result[key] = float(np.sort(miss)[k - 1])
    return result


def calibration(df):
    prior = corrections(df[df.season < 2026])
    test = df[df.season == 2026].copy()
    test["delta"] = [prior[k] for k in zip(test.engine, test.pos)]
    test["calibrated"] = (test.actual >= test.low - test.delta) & (
        test.actual <= test.high + test.delta
    )
    test.groupby(["engine", "pos"]).agg(
        n=("actual", "size"),
        adjustment=("delta", "first"),
        raw=("covered", "mean"),
        calibrated=("calibrated", "mean"),
    ).to_csv(D / "interval_check.csv")


@lru_cache(None)
def history():
    df = pd.read_csv(D / "player_replay.csv")
    summary = {}
    for engine, rows in df.groupby("engine"):
        p = rows.groupby(["season", "week"])
        summary[engine] = {
            "n": len(rows),
            "mae": rows.mae.mean(),
            "baseline": rows.sleeper_mae.mean(),
            "coverage": rows.covered.mean(),
            "crps": rows.crps.mean(),
            "weeks": p.ngroups,
        }
    pairs = pd.read_csv(D / "start_sit.csv")
    for engine, rows in pairs[pairs.source == "mean"].groupby("engine"):
        summary[engine]["rank"] = rows.correct.sum() / rows.pairs.sum()
    base = pairs[(pairs.source == "sleeper") & (pairs.engine == "benchmark")]
    summary["sleeper_rank"] = base.correct.sum() / base.pairs.sum()
    summary["thresholds"] = pd.read_csv(D / "thresholds.csv").to_dict("records")
    stats = (
        pd.read_csv(D / "player_reliability.csv")
        .set_index(["engine", "pos", "band"])
        .to_dict("index")
    )
    return summary, stats, corrections(df)


def reliability(engine, pos, mean, bounds):
    _, stats, delta = history()
    key = band(mean)
    row = stats.get((engine, pos, key), {})
    correction = delta[engine, pos]
    return {
        "band": key,
        "stats": row if row.get("n", 0) >= 40 else None,
        "interval": [
            min(bounds[3], bounds[2] - correction),
            max(bounds[3], bounds[4] + correction),
        ],
    }
