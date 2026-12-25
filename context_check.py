"""Same active player-games, common random numbers and simulated script changes."""

import json
import numpy as np
import pandas as pd
from data import C, D, ppr_rules
from model import Week, GRID, QUANT
from precision import paired
from script_lab import fit_script
from enhanced import simulate
from enhanced import build


def check(y):
    frame = pd.read_csv(D / f"enhanced-{y}.csv", dtype={"id": str})
    n = C["simulations"]
    data = []
    for w, part in frame.groupby("week"):
        rng = np.random.default_rng([C["seed"], y, int(w)])
        state = fit_script(y, int(w))
        for start in range(0, len(part), 20):
            sub = part.iloc[start : start + 20].set_index("id")
            m = Week(y, int(w), [{"players": sub.index.tolist()}], ppr_rules())
            # Player marginal errors have a standard normal input before
            # the gamma transform. No lineup-level probabilities use this replay.
            pts = np.empty((n, len(m.ids)))
            for j, (i, pos) in enumerate(zip(m.ids, m.pos)):
                z = np.clip(
                    np.rint((rng.standard_normal(n) + 7) * 2000).astype(int),
                    0,
                    len(GRID) - 1,
                )
                raw = np.maximum(
                    m.means[j] + m.sd[j] * QUANT[pos][z], -4 if pos == "DEF" else -2
                )
                if pos != "DEF":
                    raw *= np.where(rng.random(n) < C["hazard"], rng.random(n), 1.0)
                pts[:, j] = np.rint(raw * 100)
            players = {
                i: dict(features={}, terms={"all": r.enhanced - r.current})
                for i, r in sub.iterrows()
            }
            new, _ = simulate(
                dict(players=players, script=state),
                m,
                pts,
                np.ones_like(pts),
                np.zeros_like(pts),
                {},
                0.0,
            )
            for j, i in enumerate(m.ids):
                actual = sub.loc[i, "actual"]
                row = dict(id=i, week=int(w), actual=actual)
                for key, arr in [
                    ("base", pts[:, j] / 100),
                    ("change", new[:, j] / 100),
                ]:
                    lo, hi = np.quantile(arr, [0.1, 0.9])
                    row[key] = arr.mean()
                    row[key + "_brier"] = ((arr >= 10).mean() - (actual >= 10)) ** 2
                    row[key + "_coverage"] = float(lo <= actual <= hi)
                    row[key + "_width"] = hi - lo
                    row[key + "_score"] = (
                        hi - lo + 10 * max(lo - actual, actual - hi, 0)
                    )
                data.append(row)
        print(y, w, len(data), flush=True)
    df = pd.DataFrame(data)
    assert len(df) == len(frame)
    df.to_csv(D / f"context-check-{y}.csv", index=False)
    result = paired(df, df.base, df.change)
    result.update(df.filter(regex="_(brier|coverage|width|score)$").mean().to_dict())
    return result


def publish_metrics():
    dest = D / "enhanced-fit.json"
    artifact = json.loads(dest.read_text())
    for entry in artifact["metrics"]:
        y = entry["year"]
        cases = pd.read_csv(D / f"enhanced-{y}.csv", dtype={"id": str})
        sim = pd.read_csv(D / f"context-check-{y}.csv", dtype={"id": str})
        t = cases.merge(sim, on=["week", "id", "actual"], validate="one_to_one")
        if len(t) != entry["n"] or not np.allclose(
            t.current
            + t[list(("market", "route", "injury", "coverage", "script"))]
            .sum(axis=1)
            .clip(-3, 3),
            t.enhanced,
        ):
            raise ValueError("Inconsistent replay")
        entry["simulation"] = json.loads((D / f"context-check-{y}.json").read_text())
        entry["simModels"] = {
            k: paired(t, t["base" if k == "current" else k], t.change)
            for k in entry["models"]
        }
    dest.write_text(json.dumps(artifact, allow_nan=False))
    build()


if __name__ == "__main__":
    for year in (2026, 2025):
        scores = check(year)
        print(json.dumps(scores))
        (D / f"context-check-{year}.json").write_text(json.dumps(scores))
    publish_metrics()
