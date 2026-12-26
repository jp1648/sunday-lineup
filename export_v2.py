"""Export validated numerical trees and pre-week stats for the cloud image."""

import json
import tempfile
import pandas as pd
import numpy as np
from data import C, D
import component_replay
from typical_v2 import fit_model
from v2_runtime import evaluate, conditions


def portable(fit, year, week):
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        file = tmp + "/trees.json"
        fit.save_model(file, format="json")
        source = json.load(open(file))
    info = source["features_info"]["float_features"]
    trees = []
    for tree in source["oblivious_trees"]:
        splits = []
        for split in tree["splits"]:
            if split["split_type"] != "FloatFeature":
                raise ValueError("Unsupported split")
            field = info[split["float_feature_index"]]
            splits.append(
                [
                    field["flat_feature_index"],
                    split["border"],
                    field["nan_value_treatment"] == "AsTrue",
                ]
            )
        trees.append([splits, tree["leaf_values"]])
    model = dict(
        features=fit.feature_names_,
        trees=trees,
        scale=source["scale_and_bias"],
        year=year,
        week=week,
    )
    return model


def export():
    year, week = C["season"], C["week"]
    data = pd.read_csv(D / "v2-inputs.csv", dtype={"id": str})
    cfg = json.loads((D / "v2-report.json").read_text())["config"]
    params = cfg["depth"], cfg["iterations"]
    train = data[data.season < year]
    fit = fit_model(train, *params)
    model = portable(fit, year, week)
    test = pd.concat([data, pd.read_csv(D / "v2-upcoming.csv")], ignore_index=True)
    # Compare both inference paths on identical inputs. This is not a holdout score.
    native = fit.predict(test[fit.feature_names_], thread_count=4)
    base = test.sleeper.to_numpy()[:, None]
    expected = np.maximum(np.sort(base + np.sqrt(base + 4) * native, axis=1), -2)
    np.testing.assert_allclose(evaluate(test, model), expected, rtol=0, atol=1e-6)
    print(
        "Parity",
        len(test),
        sorted({model["features"][i] for splits, _ in trees for i, _, _ in splits}),
        flush=True,
    )
    roster = pd.read_csv(
        D / f"roster_weekly_{year}.csv", dtype={"sleeper_id": str}, low_memory=False
    )
    model["experience"] = (
        roster[roster.week.eq(week) & roster.sleeper_id.notna()]
        .set_index("sleeper_id")
        .years_exp.dropna()
        .to_dict()
    )
    raw = component_replay.history()
    prior = raw[raw.played].merge(conditions(), on=["season", "week", "team"])
    prior[
        [
            "season",
            "week",
            "id",
            "pos",
            "opp",
            "played",
            "sleeper",
            "actual",
            "actual_rec_tgt",
            "actual_rush_yd",
        ]
    ].to_csv(D / "v2-history.csv", index=False)
    (D / "v2-fit.json").write_text(json.dumps(model, allow_nan=False))


if __name__ == "__main__":
    export()
