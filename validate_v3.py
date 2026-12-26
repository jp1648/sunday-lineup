"""Report chronological league comparisons on shared player-games and eligible swaps."""

import json
import numpy as np
import pandas as pd
from components import KEY
from data import C, D, read
from typical_v2 import BASES, lineup_metrics
from v3 import artifact, simulate


def load(name):
    return pd.read_csv(D / (name + ".csv"), dtype={"id": str})


def compare(x, models):
    out = {}
    for key in models:
        z = x.dropna(subset=[key, "v3"])
        if z.empty:
            continue
        e = abs(z[key] - z.actual)
        v = abs(z.v3 - z.actual)
        weeks = (e - v).groupby(z.week).agg(["sum", "count"]).to_numpy()
        samples = weeks[
            np.random.default_rng(C["seed"]).integers(
                len(weeks), size=(5000, len(weeks))
            )
        ].sum(axis=1)
        out[key] = dict(
            n=len(z),
            mae=e.mean(),
            v3=v.mean(),
            delta_ci=np.percentile(samples[:, 0] / samples[:, 1], [2.5, 97.5]).tolist(),
        )
    return out


def run():
    y = C["season"]
    x = load("v3-holdout").copy()
    models = artifact()
    if set(x.season) != {y}:
        raise ValueError("Incorrect holdout")
    x[["p20", "v3", "p80"]] = [
        simulate(r.id, y, r.week, r.v3, r.pos, models[r.pos], 100000)
        for r in x.itertuples()
    ]
    x["covered"] = x.actual.between(x.p20, x.p80)
    report = {}
    for pos, z in x.groupby("pos"):
        report[pos] = {
            **compare(z, ["sleeper"])["sleeper"],
            "coverage": z.covered.mean(),
        }
    league = (
        load("v2-replay")
        .query("season==@y")
        .merge(
            x[KEY + ["actual", "sleeper", "v3", "covered"]],
            on=KEY,
            validate="one_to_one",
            suffixes=("", "_check"),
        )
    )
    for k in ["actual", "sleeper"]:
        np.testing.assert_allclose(league[k], league[k + "_check"], atol=0.005)
    keys = BASES + ["v2", "v3"]
    league = league.dropna(subset=keys)
    report["skill"] = compare(league, keys)
    report["coverage"] = league.covered.mean()
    owner = read(str(y))[0]["mine"]
    roster = set()
    for w in league.week.unique():
        for r in read(f"{y}-{w}-match"):
            if str(r["roster_id"]) == str(owner):
                roster.update((w, i) for i in r["players"])
    mine = league[[k in roster for k in zip(league.week, league.id)]]
    report["roster"] = compare(mine, keys)
    report["by_position"] = {pos: compare(g, keys) for pos, g in league.groupby("pos")}
    choices = lineup_metrics(league, keys)
    report["choices"] = (
        choices.groupby("model")[["decisions", "wins"]].sum().to_dict("index")
    )
    report["lineups"] = choices.groupby("model").gain.mean().to_dict()
    shared = league.copy()
    estimates = shared[
        [
            "sleeper",
            "current",
            "typical",
            "independent",
            "v2",
            "v3",
            "median_only",
            "optimized",
        ]
    ]
    shared["spread"] = estimates.max(axis=1) - estimates.min(axis=1)
    report["alerts"] = {
        name: compare(z, ["sleeper", "independent", "v2"])
        for name, z in shared.groupby(
            shared.spread.ge(5).map({True: "flagged", False: "other"})
        )
    }
    extra = load(f"enhanced-{y}").query('pos in ["QB","K","DEF"]')
    extra = extra.merge(
        load("prop-comparison")[KEY + ["calibrated"]].rename(
            columns={"calibrated": "optimized"}
        ),
        on=KEY,
        how="left",
        validate="one_to_one",
    )
    extra = extra.merge(
        pd.concat(
            [load("v2-" + p + "-replay")[KEY + ["v2"]] for p in ["QB", "DEF", "K"]]
        ),
        on=KEY,
        validate="one_to_one",
    )
    extra = extra.merge(
        x[KEY + ["actual", "sleeper", "v3", "covered"]],
        on=KEY,
        suffixes=("", "_check"),
        validate="one_to_one",
    )
    for k in ["actual", "sleeper"]:
        np.testing.assert_allclose(extra[k], extra[k + "_check"], atol=0.005)
    extra = extra.drop(columns=["typical"], errors="ignore")
    report["all"] = compare(pd.concat([extra, league]), keys)
    report["all_positions_vs_v2"] = compare(
        pd.concat(
            [
                league[KEY + ["actual", "v2", "v3"]],
                pd.concat(
                    [
                        load("v2-" + p + "-replay")[KEY + ["v2"]]
                        for p in ["QB", "DEF", "K"]
                    ]
                ).merge(x[KEY + ["actual", "v3"]], on=KEY),
            ]
        ),
        ["v2"],
    )
    report["workload"] = {
        p: {
            k: float(abs(z[f"r_{k}"] - z[f"y_{k}"]).mean())
            for k in ["snaps", "carries", "targets"]
        }
        for p, z in x[x.pos.isin(["QB", "RB", "TE", "WR"])].groupby("pos")
    }
    shared.to_csv(D / "v3-matched.csv", index=False)
    (D / "v3-report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["skill"], report["choices"])


if __name__ == "__main__":
    run()
