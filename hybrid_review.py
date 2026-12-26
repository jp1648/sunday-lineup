"""Compare conditional forecast errors and league decisions, offline only."""

import json

import numpy as np
import pandas as pd
from scipy.special import softmax

import v4
from components import KEY
from data import C, D, ppr_rules, read
from hybrid_final import YEAR
from lineup import points


def adaptive(x):
    if x.season.nunique() != 1:
        raise ValueError("Reset online weights at season boundary")
    experts = ("v2", "sleeper", "v3", "candidate")
    # Start with a V2 prior, then update for each position before each new week.
    prior = np.array([0.6, 0.15, 0.125, 0.125])
    result = pd.DataFrame(
        index=x.index, columns=["adaptive", "calibrated"], dtype=float
    )
    weights = {}
    for pos, g in x.groupby("pos"):
        loss = np.zeros(len(experts))
        errors = []
        for week, rows in g.groupby("week", sort=True):
            w = softmax(np.log(prior) - 0.08 * loss)
            result.loc[rows.index, "adaptive"] = rows[list(experts)].to_numpy() @ w
            correction = (
                np.median(errors) * len(errors) / (len(errors) + 200) if errors else 0
            )
            result.loc[rows.index, "calibrated"] = rows.v2 + np.clip(correction, -1, 1)
            obs = rows.actual.to_numpy()
            loss += abs(rows[list(experts)].to_numpy() - obs[:, None]).sum(axis=0)
            errors.extend(obs - rows.v2.to_numpy())
        weights[pos] = dict(zip(experts, softmax(np.log(prior) - 0.08 * loss)))
    return result, weights


def summary(x, keys):
    assert np.isfinite(x[keys + ["actual"]]).all().all()
    diff = x[keys].sub(x.actual, axis=0)
    loss = diff.abs()
    weeks = loss.groupby(x.week).sum()
    counts = x.groupby("week").size()
    rng = np.random.default_rng(C["seed"])
    idx = rng.integers(len(weeks), size=(5000, len(weeks)))
    output = {}
    for k in keys:
        ci = {}
        for ref in ["v2", "sleeper"]:
            sample = (weeks[ref] - weeks[k]).to_numpy()[idx].sum(1) / counts.to_numpy()[
                idx
            ].sum(1)
            ci[ref] = np.quantile(sample, [0.025, 0.975]).tolist()
        output[k] = {
            "mae": float(loss[k].mean()),
            "rmse": float(np.sqrt((diff[k] ** 2).mean())),
            "within3": float((loss[k] <= 3).mean()),
            "improvement_ci": ci,
        }
    return {"n": len(x), "models": output}


def league(z, keys):
    import train_v4
    from typical_v2 import best
    from validate_v4 import candidates

    z = z.reset_index(drop=True)
    rec = list(train_v4.records(z))
    me = str(read(str(YEAR))[0]["mine"])
    res = {}
    for k in keys + ["v2_decision", "adaptive_decision"]:
        base = k.removesuffix("_decision")
        gains = []
        wins = []
        mine = []
        correct = []
        for r in rec:
            t = r["team"]
            other = r["other"]
            s = z.loc[r["ids"]]
            values = s[base].to_numpy()
            choice = best(r["slots"], s.pos.tolist(), values)
            if base != k:
                # Let V4 break close calls within one point of the best legal lineup.
                cutoff = values[choice].sum() - 1
                rank = s.rank4.to_numpy()
                choice = max(
                    (
                        c
                        for c in candidates(r["slots"], s.pos.tolist())
                        if values[c].sum() >= cutoff
                    ),
                    key=lambda c: rank[c].sum(),
                )
            gain = float(
                s.actual.iloc[choice].sum() - s.actual.iloc[: len(choice)].sum()
            )
            margin = round(t["points"] + gain - other["points"], 2)
            wins.append(float(margin > 0) + 0.5 * (margin == 0))
            gains.append(gain)
            if str(t["roster_id"]) == me:
                mine.append(gain)
            for i, j in r["pairs"]:
                rule = (
                    "rank4"
                    if base != k and abs(z.at[i, base] - z.at[j, base]) <= 1
                    else base
                )
                correct.append(
                    (z.at[i, rule] >= z.at[j, rule])
                    == (z.at[i, "actual"] > z.at[j, "actual"])
                )
        res[k] = {
            "n": len(gains),
            "gain": float(np.mean(gains)),
            "wins": sum(wins),
            "calls": len(correct),
            "correct": int(sum(correct)),
            "mine_n": len(mine),
            "mine_gain": float(np.mean(mine)) if mine else None,
        }
    return res


def matched(x):
    import hybrid_lab
    import train_v4
    from typical_v2 import BASES

    z, a, _ = train_v4.dataset()
    z["rank4"] = v4.utility(z.v2.to_numpy(), a, v4.artifact()["ranker"])
    w, d = hybrid_lab.inputs(z)
    prior = z.season < YEAR
    settings = json.loads((D / "hybrid-report.json").read_text())
    for k, f in [("workload", w), ("hybrid", pd.concat([w, d], axis=1))]:
        z[k] = hybrid_lab.adjust(f, z, prior, ~prior, settings[k]["penalty"])
    z = z.loc[~prior]
    paired = x.merge(
        z[KEY + BASES + ["actual", "v2", "rank4", "workload", "hybrid"]],
        on=KEY,
        suffixes=("", "_orig"),
        validate="one_to_one",
    )
    assert len(paired) == len(z)
    for k in ["v2", "sleeper", "actual"]:
        np.testing.assert_allclose(paired[k], paired[k + "_orig"], atol=0.005)
    return paired


def review():
    from typical_v2 import BASES
    from validate_v3 import load

    x = load("hybrid-final")
    assert set(x.season) == {YEAR} and not x.duplicated(KEY).any()
    predictions, weights = adaptive(x)
    x = x.join(predictions)
    owner = read(str(YEAR))[0]["mine"]
    roster = set()
    for w in x.week.unique():
        final = read(f"{YEAR}-{w}-stats")[0]
        for t in read(f"{YEAR}-{w}-match"):
            assert round(
                sum(points(final.get(i, {}), ppr_rules()) for i in t["starters"]), 2
            ) == round(t["points"], 2)
            if str(t["roster_id"]) == str(owner):
                roster.update((w, i) for i in t["players"])
    x["mine"] = [(r.week, r.id) in roster for r in x.itertuples()]
    keys = [
        "sleeper",
        "v2",
        "v3",
        "average",
        "blend75",
        "blend3",
        "candidate",
        "pooled_stack",
        "consensus",
        "adaptive",
        "calibrated",
    ]
    report = {
        "weights_next_week": weights,
        "all": summary(x, keys),
        "mine": summary(x[x.mine], keys),
        "by_pos": {p: summary(g, keys) for p, g in x.groupby("pos")},
        "coverage": {
            n: float(((x.candidate - x.actual).abs() <= x["radius" + n]).mean())
            for n in ["60", "80"]
        },
    }
    mine = x[x.mine]
    advantage = abs(mine.actual - mine.v2) - abs(mine.actual - mine.candidate)
    weekly = advantage.groupby(mine.week).mean()
    report["mine_check"] = {
        "better_weeks": int((weekly > 0).sum()),
        "weeks": len(weekly),
        "without_best_week": float(advantage[mine.week != weekly.idxmax()].mean()),
        "without_top_five": float(advantage.sort_values().iloc[:-5].mean()),
    }
    paired = matched(x)
    names = keys + BASES[1:] + ["workload", "hybrid"]
    report["skill"] = summary(paired, names)
    report["mine_skill"] = summary(paired[paired.mine], names)
    report["lineups"] = league(paired, names + ["rank4"])
    (D / "hybrid-review.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(
        pd.DataFrame(
            {
                k: {m: t["mae"] for m, t in report[k]["models"].items()}
                for k in ["all", "mine", "skill", "mine_skill"]
            }
        )
        .join(pd.DataFrame(report["lineups"]).T, how="outer")
        .round(4)
        .to_string()
    )
    for k in ["adaptive", "candidate", "v2", "calibrated"]:
        print(k, report["all"]["models"][k])
    print(report["coverage"], report["mine"]["n"])


if __name__ == "__main__":
    review()
