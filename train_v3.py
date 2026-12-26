"""Freeze V3 choices on prior-year predictions and evaluate on the latest season."""

import itertools, json
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge, BayesianRidge, QuantileRegressor
from catboost import CatBoostRegressor
import xgboost as xgb
import lightgbm as lgb
from data import C, D
from components import KEY
from v3 import FILE, matrix, infer, center, roles, SKILL
from v3_frame import join


def spec(x, cols):
    cols = [k for k in cols if x[k].nunique() > 1 and x[k].count() > 15]
    return dict(cols=cols, fill=x[cols].median().tolist())


def linear(x, cols, target, alpha):
    m = spec(x, cols)
    a = matrix(x, m)
    sd = np.maximum(a.std(0), 0.01)
    model = (
        BayesianRidge()
        if alpha == "bayes"
        else QuantileRegressor(alpha=0.08, quantile=0.5, solver="highs")
        if alpha == "quantile"
        else Ridge(alpha=alpha)
    ).fit(((a - m["fill"]) / sd).clip(-4, 4), target)
    return dict(
        m,
        scale=sd.tolist(),
        coef=model.coef_.T.tolist(),
        bias=model.intercept_.tolist(),
    )


def fit_role(x, cols):
    a = x.dropna(subset=["y_snaps"]).copy()
    # Partial pooling for noisy per-touch efficiency outcomes.
    y = np.column_stack(
        [
            a.y_snaps,
            a.y_carries,
            a.y_targets,
            a.y_td,
            (a.y_ry + 10 * a.u_rush_efficiency.fillna(4.2)) / (10 + a.y_carries),
            (a.y_ty + 8 * a.u_target_efficiency.fillna(7)) / (8 + a.y_targets),
        ]
    )
    return linear(a, cols, y, 150)


def forward_roles(x, cols):
    parts = []
    first = x.season.min()
    for year in sorted(x.season.unique()):
        for w in range(5, 18, 4) if year == first else [1]:
            prior = x[(x.season < year) | ((x.season == year) & (x.week < w))]
            test = x[
                (x.season == year)
                & (x.week >= w)
                & (x.week < w + 4 if year == first else True)
            ]
            if not test.empty:
                parts.append(roles(test, fit_role(prior, cols)))
    return pd.concat(parts).sort_index()


def tree_model(x, z, cols, name, depth, count):
    m = spec(x, cols)
    a = matrix(x, m)
    b = matrix(z, m)
    y = (x.actual - x.sleeper).to_numpy()
    seed = C["seed"]
    trees = []
    if name == "cat":
        fit = CatBoostRegressor(
            depth=depth,
            iterations=count,
            learning_rate=0.05,
            loss_function="MAE",
            thread_count=3,
            verbose=False,
            random_seed=seed,
            allow_writing_files=False,
        )
        fit.fit(a, y)
        import tempfile

        with tempfile.TemporaryDirectory(dir=D) as folder:
            path = folder + "/model.json"
            fit.save_model(path, format="json")
            with open(path) as f:
                raw = json.load(f)
        for tree in raw["oblivious_trees"]:
            splits = tree["splits"] or []
            nodes = []

            def walk(bit, leaf):
                i = len(nodes)
                nodes.append(None)
                if bit == len(splits):
                    nodes[i] = [-1, tree["leaf_values"][leaf], 0, 0]
                else:
                    s = splits[bit]
                    nodes[i] = [
                        s["float_feature_index"],
                        float(np.float32(s["border"])),
                        walk(bit + 1, leaf),
                        walk(bit + 1, leaf + (1 << bit)),
                    ]
                return i

            walk(0, 0)
            trees.append(nodes)
        expected = fit.predict(b, thread_count=2)
    elif name in ("rf", "extra"):
        klass = RandomForestRegressor if name == "rf" else ExtraTreesRegressor
        fit = klass(
            n_estimators=count,
            min_samples_leaf=28,
            max_depth=depth,
            max_features=0.45,
            random_state=seed,
            n_jobs=2,
        ).fit(a, y)
        for estimator in fit.estimators_:
            t = estimator.tree_
            trees.append(
                [
                    [
                        int(k),
                        float(val[0, 0] / count) if k < 0 else float(t.threshold[i]),
                        int(t.children_left[i]),
                        int(t.children_right[i]),
                    ]
                    for i, (k, val) in enumerate(zip(t.feature, t.value))
                ]
            )
        expected = fit.predict(b)
    else:
        if name == "xgb":
            fit = xgb.train(
                dict(
                    objective="reg:absoluteerror",
                    max_depth=depth,
                    min_child_weight=25,
                    eta=0.05,
                    nthread=3,
                    seed=seed,
                ),
                xgb.DMatrix(a, label=y, nthread=3),
                num_boost_round=count,
            )
            source = [json.loads(t) for t in fit.get_dump(dump_format="json")]
            expected = fit.predict(xgb.DMatrix(b, nthread=3))
        else:
            fit = lgb.train(
                dict(
                    objective="regression_l1",
                    max_depth=depth,
                    num_leaves=2**depth,
                    min_data_in_leaf=35,
                    learning_rate=0.05,
                    seed=seed,
                    num_threads=3,
                    verbosity=-1,
                    force_col_wise=True,
                ),
                lgb.Dataset(a, label=y),
                num_boost_round=count,
            )
            source = [t["tree_structure"] for t in fit.dump_model()["tree_info"]]
            expected = fit.predict(b, num_threads=3)
        for t in source:
            nodes = []

            def flatten(node):
                i = len(nodes)
                nodes.append(None)
                if "leaf_value" in node or "leaf" in node:
                    nodes[i] = [-1, node.get("leaf", node.get("leaf_value")), 0, 0]
                elif name == "xgb":
                    cutoff = np.nextafter(
                        np.float32(node["split_condition"]), np.float32(-np.inf)
                    )
                    nodes[i] = [
                        int(node["split"][1:]),
                        float(cutoff),
                        *(flatten(child) for child in node["children"]),
                    ]
                else:
                    nodes[i] = [
                        node["split_feature"],
                        node["threshold"],
                        flatten(node["left_child"]),
                        flatten(node["right_child"]),
                    ]
                return i

            flatten(t)
            trees.append(nodes)
    m.update(trees=trees, depth=depth, bias=0.0)
    if name == "xgb":
        raw = json.loads(fit.save_config())["learner"]["learner_model_param"][
            "base_score"
        ]
        m["bias"] = float(raw.strip("[]"))
    elif name == "cat":
        m["bias"] = raw["scale_and_bias"][1][0]
    np.testing.assert_allclose(infer(z, m), expected, atol=2e-5, rtol=0)
    return m


def fit_all(x, z, cols, selected=None):
    models = {}
    for name, depth, count in [
        ("cat", 2, 15),
        ("cat", 3, 40),
        ("xgb", 2, 15),
        ("xgb", 4, 40),
        ("lgb", 2, 20),
        ("lgb", 4, 50),
        ("rf", 4, 40),
        ("extra", 5, 50),
    ]:
        key = name + str(depth)
        if selected is None or key in selected:
            models[key] = tree_model(x, z, cols, name, depth, count)
    for alpha in (200, 1500):
        key = "ridge" + str(alpha)
        if selected is None or key in selected:
            models[key] = linear(x, cols, x.actual - x.sleeper, alpha)
    compact = [
        k
        for k in cols
        if k
        in (
            "sleeper",
            "market_margin",
            "market_team_total",
            "market_delta",
            "pass_yd",
            "rush_att",
            "rec_tgt",
            "sack",
            "fgm",
            "pts_allow",
            "u_snap_trend",
            "u_tds_per_game",
            "u_room_rotation",
            "s_inside_five_share",
            "s_team_trailing_pass",
            "s_def_epa_allowed",
            "u_return_gap",
            "u_vacated_carries",
            "u_vacated_targets",
            "u_work_change",
            "u_starts_5",
            "s_third_share",
            "s_two_minute_share",
            "u_snap_share_5",
            "u_proj_carry_share",
        )
        or k.startswith("r_")
    ]
    for key in ("quantile", "bayes", "compact"):
        if selected is None or key in selected:
            models[key] = linear(
                x, compact, x.actual - x.sleeper, 200 if key == "compact" else key
            )
    for name in ("xgb", "cat", "lgb"):
        key = "compact_" + name
        if selected is None or key in selected:
            models[key] = tree_model(x, z, compact, name, 3, 25)
    # Empirical Bayes partial pooling by position, then projected volume tier.
    diff = x.actual - x.sleeper
    cuts = np.unique(x.sleeper.quantile([0.25, 0.5, 0.75])).tolist()
    tier = np.searchsorted(cuts, x.sleeper)
    offsets = []
    for b in range(len(cuts) + 1):
        sub = diff[tier == b]
        offsets.append(
            float(
                (sub.sum() + 80 * diff.mean()) / (len(sub) + 80)
                + diff.median()
                - diff.mean()
            )
        )
    models["pooled"] = dict(cols=[], fill=[], bins=cuts, offset=offsets)
    models["median"] = dict(cols=[], fill=[], bins=[], offset=[float(diff.median())])
    models["sleeper"] = dict(cols=[], fill=[], bins=[], offset=[0.0])
    return models


def select(x, models, skill):
    cols = list(models)
    a = np.column_stack([infer(x, m) for m in models.values()])
    y = (x.actual - x.sleeper).to_numpy()
    weights = []
    for size in (1, 2, 3):
        for subset in itertools.combinations(range(len(cols)), size):
            w = np.zeros(len(cols))
            w[list(subset)] = 1 / size
            weights.append(w)
            if size == 2:
                for first in [0.25, 0.75]:
                    w = w.copy()
                    w[list(subset)] = [first, 1 - first]
                    weights.append(w)
    # Cross-model stacks on the development year with L1 loss.
    from scipy.optimize import minimize

    for shrink in (0.01, 0.1, 0.5):
        init = np.ones(len(cols)) / len(cols)
        fit = minimize(
            lambda v: np.abs(a @ v - y).mean() + shrink * np.sum(v * v),
            init,
            method="SLSQP",
            bounds=[(0, 1)] * len(cols),
            constraints={"type": "eq", "fun": lambda v: v.sum() - 1},
        )
        if fit.success:
            v = np.where(fit.x > 0.005, fit.x, 0)
            weights.append(v / v.sum())
    weights = np.array(weights)
    # Keep part of each final score anchored in the workload regression.
    if skill:
        weights *= 0.9
        weights[:, cols.index("ridge1500")] += 0.1
    err = np.abs(a @ weights.T - y[:, None]).mean(0)
    best = weights[err.argmin()]
    return (
        {k: float(v) for k, v in zip(cols, best) if v > 0},
        len(weights),
        dict(zip(cols, np.abs(a - y[:, None]).mean(0).tolist())),
    )


def train(x, pos):
    year = C["season"]
    assert not x.duplicated(KEY).any()
    cols = [
        k
        for k in x
        if k not in KEY + ["team", "opp", "actual"] and not k.startswith("y_")
    ]
    skill = pos in SKILL + ("QB",)
    role = None
    if skill:
        role = fit_role(x[x.season < year], cols)
        x = forward_roles(x, cols)
        cols += list(x.filter(regex="^r_"))
    old = x[x.season < year - 1]
    dev = x[x.season == year - 1]
    test = x[x.season == year].copy()
    candidates = fit_all(old, dev, cols)
    weights, count, loss = select(dev, candidates, skill)
    pre = center(dev, dict(weights=weights, models=candidates))
    cuts = np.unique(np.quantile(pre, [0.25, 0.5, 0.75])).tolist()
    pools = {
        str(i): (dev.actual.to_numpy() - pre)[np.searchsorted(cuts, pre) == i].tolist()
        for i in range(len(cuts) + 1)
    }
    models = fit_all(x[x.season < year], test, cols, weights)
    final = dict(
        role=role,
        models={k: models[k] for k in weights},
        weights=weights,
        cuts=cuts,
        pools=pools,
    )
    test["v3"] = center(test, final)
    print(pos, len(dev), len(test), weights, flush=True)
    return final, dict(weights=weights, combinations=count, dev_mae=loss), test


def run():
    x = join(pd.read_csv(D / "v3-context.csv", dtype={"id": str})).merge(
        pd.read_csv(D / "v3-labels.csv", dtype={"id": str}),
        on=KEY,
        validate="one_to_one",
    )
    models = {}
    report = {}
    frames = []
    for pos, g in x.groupby("pos"):
        models[pos], report[pos], z = train(g, pos)
        frames.append(z)
    (D / FILE).write_text(
        json.dumps(dict(year=C["season"], positions=models), allow_nan=False)
    )
    (D / "v3-selection.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    pd.concat(frames).to_csv(D / "v3-holdout.csv", index=False)


if __name__ == "__main__":
    run()
