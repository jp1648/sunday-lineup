"""Experimental calibration of central 80% prediction intervals.

Selection used 2025 weeks 9--17 and strictly earlier observations. The sampled
population was active players with recorded projections. Calibration has not
been validated for injury overrides, in-progress games, custom prop scenarios,
or the extreme tails. Point forecasts and threshold probabilities are unchanged.
"""

import numpy as np
import pandas as pd

ALPHA = 0.20
BOUNDARIES = (8, 12, 16, 20)
SHRINK = 150
MIN_SAMPLES = 200


def _finite_quantile(values):
    values = np.sort(np.asarray(values, dtype=float))
    index = min(len(values), int(np.ceil((len(values) + 1) * (1 - ALPHA)))) - 1
    return float(values[max(0, index)])


def _feature_band(value):
    return int(np.searchsorted(BOUNDARIES, value, side="left"))


def fit(frame, engine, season, week):
    """Fit strictly before season/week. Caller must supply as-of-valid replays.

    Required columns are season, week, pos, actual, low, high and mean, with
    optional engine. ``mean`` is the pregame simulated mean, not final points.
    The result is JSON serializable and cannot cause future rows to enter fit.
    """
    if engine not in ("independent", "benchmark", "events"):
        raise ValueError("Unknown engine")
    required = {"season", "week", "pos", "actual", "low", "high", "mean"}
    if not required <= set(frame):
        raise ValueError("Missing replay columns")
    data = frame.loc[
        (frame.season < season) | ((frame.season == season) & (frame.week < week))
    ].copy()
    if "engine" in data:
        data = data[data.engine == engine]
    fields = ["actual", "low", "high", "mean"]
    for field in fields:
        data[field] = pd.to_numeric(data[field], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=fields + ["pos"])
    data = data[data.low <= data.high].copy()
    result = {
        "engine": engine,
        "as_of": [int(season), int(week)],
        "n": len(data),
        "pooled": 0.0,
        "positions": {},
        "bands": {},
        "method": "none",
    }
    if engine == "events" or len(data) < MIN_SAMPLES:
        return result
    data["miss"] = np.maximum(data.low - data.actual, data.actual - data.high)
    result["pooled"] = _finite_quantile(data.miss)
    result["method"] = "pooled"
    if engine == "independent":
        return result
    result["method"] = "position-band"
    data["band"] = data["mean"].map(_feature_band)
    for pos, group in data.groupby("pos"):
        pos = str(pos)
        value = (
            len(group) * _finite_quantile(group.miss) + SHRINK * result["pooled"]
        ) / (len(group) + SHRINK)
        result["positions"][pos] = float(value)
        for b, sub in group.groupby("band"):
            result["bands"][f"{pos}:{int(b)}"] = float(
                (len(sub) * _finite_quantile(sub.miss) + SHRINK * value)
                / (len(sub) + SHRINK)
            )
    return result


def interval(model, pos, mean, low, high):
    """Return calibrated endpoints for one pregame central 80% interval."""
    if low > high or not all(np.isfinite(v) for v in (mean, low, high)):
        raise ValueError("Invalid interval")
    method = model["method"]
    delta = 0.0 if method == "none" else model["pooled"]
    if method == "position-band":
        delta = model["bands"].get(
            f"{pos}:{_feature_band(mean)}", model["positions"].get(pos, delta)
        )
    midpoint = (low + high) / 2
    return min(midpoint, low - delta), max(midpoint, high + delta)


def interval_score(actual, low, high):
    """Proper interval score, with a tenfold penalty outside an 80% interval."""
    return high - low + (2 / ALPHA) * (max(low - actual, 0) + max(actual - high, 0))


def reference(engine, pos, mean, bounds, baseline, artifact):
    """Supplemental pregame estimates. Never alter the simulation draws."""
    if (
        not artifact
        or engine not in artifact
        or (engine != "independent" and baseline < 4)
    ):
        return None
    spec = artifact[engine]
    if engine == "independent":
        lo, hi = interval(spec, pos, mean, bounds[2], bounds[4])
        return {"range": [float(lo), float(hi)]}
    if pos not in spec:
        return None
    base = mean if engine == "benchmark" else 0.75 * mean + 0.25 * baseline
    return {"typical": float(base + spec[pos])}
