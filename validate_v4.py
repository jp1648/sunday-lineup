"""Compare decisions on identical legal alternatives. No trial changes are applied."""

import json, itertools
import pandas as pd
from hybrid_lab import adjust, inputs
import numpy as np
from scipy.special import expit
import v4
from train_v4 import train
from typical_v2 import best
from validate_v3 import load
from data import C, D, read, ppr_rules
from lineup import points
from components import KEY
from model import projection, P


def candidates(slots, pos):
    for group in itertools.combinations(range(len(pos)), len(slots)):
        if all(
            sum(pos[j] == role for j in group) >= slots.count(role) for role in v4.SKILL
        ):
            yield list(group)


def check():
    z, rows, m = train()
    hold = load("v3-holdout").set_index(KEY)
    z["v3"] = [
        hold.at[tuple(k), "v3"] if k[0] == C["season"] else np.nan
        for k in z[KEY].to_numpy()
    ]
    year = C["season"]
    settings = json.loads((D / "hybrid-report.json").read_text())
    w, d = inputs(z)
    prior = z.season < year
    for key, features in [("workload", w), ("hybrid", pd.concat([w, d], axis=1))]:
        z[key] = adjust(features, z, prior, ~prior, settings[key]["penalty"])
    z["average"] = (z.v2 + z.v3) / 2
    keys = [
        "average",
        "workload",
        "hybrid",
        "sleeper",
        "current",
        "event",
        "independent",
        "optimized",
        "typical",
        "median_only",
        "enhanced",
        "v2",
        "v3",
        "rank4",
    ]
    metrics = {
        k: dict(picks=0, points=[], wins=[], pair_brier=[], weeks=[])
        for k in keys + ["matchup4", "submitted"]
    }
    n = C["simulations"]
    draws = np.random.default_rng(C["seed"])
    projection_map = {}
    for week in z[z.season == year].week.unique():
        s = read(f"{year}-{week}-projections")[0]
        projection_map[week] = {
            i: projection(i, p, ppr_rules()) for i, p in s.items() if i in P
        }
        final = read(f"{year}-{week}-stats")[0]
        for t in read(f"{year}-{week}-match"):
            assert round(
                sum(points(final.get(i, {}), ppr_rules()) for i in t["starters"]), 2
            ) == round(t["points"], 2)
    for row in rows:
        original, other = row["team"], row["other"]
        if not other:
            raise ValueError("Missing opponent")
        ids = row["ids"]
        slots = row["slots"]
        x = z.loc[ids]
        pos = x.pos.tolist()
        actual = x.actual.to_numpy()
        old = list(range(len(slots)))
        starters = [i for i in original["starters"] if i not in set(x.id)]
        # Project the remaining score margin using only the submitted names
        # and pregame stats. Actual points enter only after selecting a lineup.
        pre = projection_map[row["week"]]
        mean = sum(pre.get(i, 0) for i in starters) - sum(
            pre.get(i, 0) for i in other["starters"]
        )
        std = 7 * np.sqrt(len(starters) + len(other["starters"]))
        fixed = draws.normal(mean, std, n)
        scores = np.array(
            [
                v4.sample(dict(base=r.v2, pos=r.pos, shares=r.shares), n, draws)
                for r in x.itertuples()
            ]
        )
        legal = list(candidates(slots, pos))
        odds = [np.mean(fixed + scores[c].sum(axis=0) > 0) for c in legal]
        chosen = legal[int(np.argmax(odds))]
        for k, value in metrics.items():
            if k == "submitted":
                choice = old
            elif k == "matchup4":
                choice = chosen
            else:
                choice = best(slots, pos, x[k].to_numpy())
                for i, j in row["pairs"]:
                    diff = z.at[i, k] - z.at[j, k]
                    truth = int(z.at[i, "actual"] > z.at[j, "actual"])
                    value["picks"] += int((diff >= 0) == truth)
                    value["pair_brier"].append(
                        (expit(diff * m["ranker"]["slope"]) - truth) ** 2
                    )
            gain = actual[choice].sum() - actual[old].sum()
            margin = round(original["points"] + gain - other["points"], 2)
            value["points"].append(gain)
            value["wins"].append(float(margin > 0) + 0.5 * (margin == 0))
            value["weeks"].append(row["week"])
    report = {}
    for k, v in metrics.items():
        report[k] = dict(
            n=len(v["points"]),
            gain=float(np.mean(v["points"])),
            wins=sum(v["wins"]),
            correct=v["picks"],
            pairs=len(v["pair_brier"]),
            brier=float(np.mean(v["pair_brier"])) if v["pair_brier"] else None,
        )
    for k in ["matchup4", "rank4"]:
        v = metrics[k]
        diff = np.array(v["points"]) - metrics["v2"]["points"]
        weeks = np.array(v["weeks"])
        byweek = np.array(
            [[diff[weeks == w].sum(), (weeks == w).sum()] for w in sorted(set(weeks))]
        )
        sample = byweek[draws.integers(len(byweek), size=(5000, len(byweek)))].sum(1)
        report[k]["gain_vs_v2_ci"] = np.percentile(
            sample[:, 0] / sample[:, 1], [2.5, 97.5]
        ).tolist()
        report[k]["better"] = int((diff > 1e-5).sum())
        report[k]["worse"] = int((diff < -1e-5).sum())
    rb = z[(z.season == year) & (z.pos == "RB") & z.bucket.notna()]
    prior_share = (
        z.loc[prior & z.pos.eq("RB"), "bucket"]
        .value_counts(normalize=True)
        .sort_index()
        .to_numpy()
    )
    report["rb"] = dict(
        prior_brier=float(
            ((prior_share - np.eye(5)[rb.bucket.astype(int)]) ** 2).sum(1).mean()
        ),
        n=len(rb),
        pred=np.vstack(rb.shares).mean(0).tolist(),
        observed=np.bincount(rb.bucket.astype(int), minlength=5).astype(float).tolist(),
        brier=float(
            ((np.vstack(rb.shares) - np.eye(5)[rb.bucket.astype(int)]) ** 2)
            .sum(1)
            .mean()
        ),
    )
    i, j = np.asarray([pair for row in rows for pair in row["pairs"]]).T

    def pick(k):
        values = z[k].to_numpy()
        return values[i] >= values[j]

    spread = d["spread"].to_numpy()
    v2 = z.v2.to_numpy()
    report["subsets"] = {}
    for label, mask in [
        ("changed", pick("v2") != pick("rank4")),
        ("disagreement", np.maximum(spread[i], spread[j]) >= 5),
        ("close", abs(v2[i] - v2[j]) < 2),
    ]:
        report["subsets"][label] = dict(
            n=int(mask.sum()),
            correct={k: int(((pick(k) == pick("actual")) & mask).sum()) for k in keys},
        )
    print(json.dumps(report, indent=2))
    (D / "v4-report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    check()
