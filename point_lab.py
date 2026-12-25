"""Position-specific point calibration using strictly earlier outcomes.

This candidate does not read projections from Sleeper. It is an experimental
point forecast and is not a calibrated replacement for a predictive distribution.
"""

import numpy as np


def fit_calibrator(replay, prediction_year):
    """Fit one linear correction per position from years before prediction_year.

    replay is a DataFrame with season, pos, forecast, and actual columns. A
    caller evaluating the following year may pass multiple historical years,
    but must choose that window before inspecting the evaluation outcomes.
    """
    required = {"season", "pos", "forecast", "actual"}
    if not required.issubset(replay.columns):
        raise ValueError("Missing replay columns")
    if len(replay) and replay.season.max() >= prediction_year:
        raise ValueError("Calibration requires strictly earlier seasons")
    coefficients = {}
    for pos, rows in replay.groupby("pos"):
        rows = rows.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["forecast", "actual"]
        )
        if len(rows) < 75:
            continue
        x = rows.forecast.to_numpy(dtype=float)
        residual = rows.actual.to_numpy(dtype=float) - x
        X = np.column_stack((np.ones(len(x)), x))
        if np.linalg.matrix_rank(X) < 2:
            continue
        intercept, slope = np.linalg.lstsq(X, residual, rcond=None)[0]
        coefficients[str(pos)] = (float(intercept), float(slope))
    return coefficients


def calibrated_forecast(forecast, position, coefficients):
    """Return the experimental point estimate, honoring existing score floors."""
    value = float(forecast)
    if not np.isfinite(value):
        raise ValueError("Forecast must be finite")
    intercept, slope = coefficients.get(position, (0.0, 0.0))
    floor = -4.0 if position == "DEF" else -2.0
    return max(floor, value + intercept + slope * value)
