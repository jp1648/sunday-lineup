"""Position-shrunk median errors applied to the fresh full-PPR Sleeper line."""

import json
import math

from data import C, D

POSITIONS = ("RB", "WR", "TE")
MINIMUM = 4
PRIOR = 100


def fit(frame, year):
    train = frame[
        (frame.season < year)
        & frame.played
        & frame.pos.isin(POSITIONS)
        & (frame.sleeper >= MINIMUM)
    ]
    residual = train.actual - train.sleeper
    if train.empty or not all(map(math.isfinite, residual)):
        raise ValueError("Missing median training results")
    pooled = residual.median()
    offsets = {
        pos: float(
            (len(group) * group.median() + PRIOR * pooled) / (len(group) + PRIOR)
        )
        for pos, group in residual.groupby(train.pos)
    }
    if set(offsets) != set(POSITIONS):
        raise ValueError("Incomplete position coverage")
    return offsets


def predict(offsets, pos, sleeper):
    if (
        pos not in offsets
        or sleeper is None
        or not math.isfinite(sleeper)
        or sleeper < MINIMUM
    ):
        return None
    return max(0.0, sleeper + offsets[pos])


def load():
    path = D / "sleeper-median.json"
    if not path.exists():
        return {}
    artifact = json.loads(path.read_text())
    if artifact["year"] != C["season"] or not artifact["passed"]:
        return {}
    return artifact
