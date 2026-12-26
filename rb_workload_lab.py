"""Offline RB model comparison. No live predictions or archive writes."""

import numpy as np
import pandas as pd
import xgboost as xgb
from components import KEY
from data import C, D, read
from typical_v2 import quantiles


def augment(data):
    rows = []
    for y, season in data.groupby("season"):
        roster = pd.read_csv(
            D / f"roster_weekly_{y}.csv",
            usecols=["game_type", "team", "sleeper_id", "week", "position"],
            dtype={"sleeper_id": str},
        )
        roster = roster[(roster.position == "RB") & (roster.game_type == "REG")]
        past = {}
        for w in range(1, int(season.week.max()) + 1):
            teams = roster[roster.week == w].set_index("sleeper_id").team.to_dict()
            proj = read(f"{y}-{w}-projections")[0]
            stats = read(f"{y}-{w}-stats")[0]
            for i in season[season.week == w].id:
                if not stats.get(i, {}).get("gp"):
                    raise ValueError("Missing appearance")
                carries = proj[i].get("rush_att", 0)
                peers = [
                    line.get("rush_att", 0)
                    for j, line in proj.items()
                    if j != i and i in teams and teams.get(j) == teams[i]
                ]
                row = dict(
                    season=y,
                    week=w,
                    id=i,
                    runner_share=carries / max(1, carries + sum(peers)),
                    competition_carries=max(peers, default=0),
                )
                history = past.get(i, [])
                if history:
                    a = np.array(history[-5:])
                    for j, key in enumerate(
                        [
                            "snaps",
                            "share",
                            "carries",
                            "redzone",
                            "targets",
                            "carry_error",
                            "touch_rate",
                        ]
                    ):
                        row[key + "_last"] = a[-1, j]
                        row[key + "_avg"] = a[:, j].mean()
                        row[key + "_trend"] = a[-2:, j].mean() - a[:, j].mean()
                    row["carry_change"] = carries - row["carries_avg"]
                row["actual_carries"] = stats[i].get("rush_att", 0)
                row["actual_snaps"] = (
                    stats[i].get("off_snp", 0) if stats[i].get("tm_off_snp") else np.nan
                )
                rows.append(row)
            # Update only after everyone's pregame features for this week are built.
            for i, line in stats.items():
                if not line.get("gp") or not line.get("tm_off_snp"):
                    continue
                n = line.get("off_snp", 0)
                c = line.get("rush_att", 0)
                t = line.get("rec_tgt", 0)
                past.setdefault(i, []).append(
                    (
                        n,
                        n / line["tm_off_snp"],
                        c,
                        line.get("rush_rz_att", 0),
                        t,
                        c - proj.get(i, {}).get("rush_att", 0),
                        (c + t) / max(1, n),
                    )
                )
    return pd.DataFrame(rows)


def forecast(train, test, cols, target):
    tx = xgb.DMatrix(train[cols], label=target, nthread=3)
    fit = xgb.train(
        dict(
            objective="reg:absoluteerror",
            max_depth=3,
            min_child_weight=20,
            eta=0.05,
            seed=C["seed"],
            nthread=3,
            tree_method="hist",
        ),
        tx,
        num_boost_round=25,
    )
    return fit.predict(xgb.DMatrix(test[cols], nthread=3))


def first_stage(rb, cols):
    # Train once per preseason and use forward blocks to seed the first season.
    rb = rb.copy()
    first = rb.season.min()
    for year in sorted(rb.season.unique()):
        for w in range(5, 18, 4) if year == first else [1]:
            train = rb[(rb.season < year) | ((rb.season == year) & (rb.week < w))]
            test = rb[
                (rb.season == year)
                & (rb.week >= w)
                & (rb.week < w + 4 if year == first else True)
            ]
            if test.empty:
                continue
            active = train.dropna(subset=["actual_snaps"])
            rb.loc[test.index, "snap_pred"] = forecast(
                active, test, cols, active.actual_snaps
            )
            rb.loc[test.index, "carry_pred"] = (
                test.rush_att
                + forecast(train, test, cols, train.actual_carries - train.rush_att)
            ).clip(lower=0)
    rb["snap_shift"] = rb.snap_pred - rb.snaps_avg
    return rb


def run():
    data = pd.read_csv(D / "v2-inputs.csv", dtype={"id": str})
    base = [k for k in data if k not in KEY + ["actual"]]
    rb = data[data.pos == "RB"].copy()
    rb = rb.merge(augment(rb), on=["season", "week", "id"], validate="one_to_one")
    extended = [k for k in rb if k not in KEY and not k.startswith("actual")]
    rb = first_stage(rb, extended)
    scores = pd.read_csv(D / "v2-replay.csv", dtype={"id": str})
    for year in (C["season"] - 1, C["season"]):
        train = rb[rb.season < year]
        test = rb[rb.season == year].copy()
        for label, cols in [("base", base), ("usage", extended)]:
            test["xgb_" + label] = test.sleeper + forecast(
                train, test, cols, train.actual - train.sleeper
            )
            test["cat_" + label] = quantiles(
                train[KEY + ["actual"] + cols], test, 3, 25
            )[:, 1]
        stage = base + ["carry_pred", "snap_pred", "snap_shift"]
        test["two_stage"] = quantiles(train[KEY + ["actual"] + stage], test, 3, 25)[
            :, 1
        ]
        test = test.merge(
            scores[
                KEY
                + [
                    "current",
                    "independent",
                    "optimized",
                    "typical",
                    "median_only",
                    "v2",
                ]
            ],
            on=KEY,
            validate="one_to_one",
        )
        for group, z in [
            ("all", test),
            ("disagreement", test[abs(test.independent - test.sleeper) >= 5]),
            ("role change", test[test.carry_change.abs() >= 4]),
        ]:
            print(
                year,
                group,
                len(z),
                {
                    k: round(float(abs(z[k] - z.actual).mean()), 3)
                    for k in (
                        "sleeper",
                        "current",
                        "independent",
                        "optimized",
                        "typical",
                        "median_only",
                        "v2",
                        "xgb_base",
                        "xgb_usage",
                        "cat_base",
                        "cat_usage",
                        "two_stage",
                    )
                },
            )
        print(
            "carry MAE, Sleeper & XGB",
            abs(test.rush_att - test.actual_carries).mean(),
            abs(test.carry_pred - test.actual_carries).mean(),
            "snap MAE, 5-game & XGB",
            abs(test.snaps_avg - test.actual_snaps).mean(),
            abs(test.snap_pred - test.actual_snaps)
            .where(test.snaps_avg.notna())
            .mean(),
        )
        test.to_csv(D / f"rb-workload-{year}.csv", index=False)


if __name__ == "__main__":
    run()
