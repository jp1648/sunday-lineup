"""Reproduce the matched league comparison and export an approved fit."""

import json

import numpy as np
import pandas as pd

from components import FIELDS, KEY, POSITIONS, estimates, fit, inputs, slate
from data import C, D, ppr_rules, read
from lineup import points
from precision import paired
import sleeper_median


def history():
    batches = []
    scores = []
    for year in range(C["season"] - 2, C["season"] + 1):
        r = pd.read_csv(
            D / f"roster_weekly_{year}.csv",
            dtype={"sleeper_id": str},
            usecols=["sleeper_id", "team", "position", "week", "game_type"],
        )
        r = r[(r.game_type == "REG") & r.sleeper_id.notna()]
        for week, group in r.groupby("week"):
            if week > 17 or (year == C["season"] and week >= C["week"]):
                continue
            directory = {v.sleeper_id: (v.position, v.team) for v in group.itertuples()}
            batches.append(
                slate(year, week, directory, read(f"{year}-{week}-projections")[0])
            )
            for pid, x in read(f"{year}-{week}-stats")[0].items():
                if x.get("gp"):
                    scores.append(
                        dict(
                            season=year,
                            week=week,
                            id=pid,
                            actual=round(points(x, ppr_rules()), 2),
                            **{"actual_" + k: x.get(k, 0.0) for k in FIELDS},
                        )
                    )
    x = inputs(pd.concat(batches, ignore_index=True))
    x = x.merge(pd.DataFrame(scores), on=KEY[:3], how="left", validate="one_to_one")
    x["played"] = x.actual.notna()
    return x


def compare(x, year):
    model = fit(x, year)
    sample = x[x.season == year]
    forecasts = estimates(sample, model)
    results = forecasts.join(sample[["actual"] + ["actual_" + k for k in FIELDS]])
    offsets = sleeper_median.fit(x, year)
    results["median_only"] = [
        sleeper_median.predict(offsets, p, v)
        for p, v in zip(sample.pos, sample.sleeper)
    ]
    for k in FIELDS:
        results["sleeper_" + k] = sample[k]
    baseline = pd.read_csv(D / f"enhanced-{year}.csv", dtype={"id": str})
    props = pd.read_csv(D / "prop-comparison.csv", dtype={"id": str})
    old = baseline[baseline.pos.isin(POSITIONS)].merge(
        props[KEY + ["calibrated", "matched", "current"]].rename(
            columns={"current": "current100", "calibrated": "optimized"}
        ),
        on=KEY,
        validate="one_to_one",
    )
    test = results.merge(
        old[
            KEY
            + [
                "current100",
                "sleeper",
                "actual",
                "independent",
                "event",
                "enhanced",
                "optimized",
                "matched",
            ]
        ],
        on=KEY,
        suffixes=("", "_check"),
        validate="one_to_one",
    )
    for name in ("actual", "sleeper"):
        if not np.allclose(test[name], test[name + "_check"], atol=0.005):
            raise ValueError("Score mismatch " + name)
    print(year, "matched", len(test), "of", len(old), flush=True)
    if len(test) < 0.98 * len(old):
        print(old[~old.id.isin(test.id)].id.unique()[:25])
        raise ValueError("Insufficient matched coverage")
    return test.rename(columns={"current100": "current"}), model


def metrics(g):
    names = [
        "sleeper",
        "current",
        "independent",
        "event",
        "enhanced",
        "optimized",
        "median_only",
        "expected",
        "typical",
    ]
    if not np.isfinite(g[names + ["actual"]].values).all():
        raise ValueError("Incomplete predictions")
    clean = g.assign(week=g.season * 100 + g.week)
    return dict(
        n=len(g),
        models={k: paired(clean, g[k], g.typical) for k in names},
        adjusted={k: paired(clean, g[k], g.median_only) for k in names},
        week_wins={
            k: int(
                ((g[k] - g.actual).abs() - (g.median_only - g.actual).abs())
                .groupby(clean.week)
                .mean()
                .gt(0)
                .sum()
            )
            for k in names
        },
        weeks=int(clean.week.nunique()),
        components={
            k: dict(
                mae=float(abs(g[k] - g["actual_" + k]).mean()),
                sleeper=float(abs(g["sleeper_" + k] - g["actual_" + k]).mean()),
            )
            for k in FIELDS
        },
    )


def run():
    x = history()
    y = C["season"]
    fits = {}
    groups = {}
    for year in [y - 1, y]:
        groups[year], fits[year] = compare(x, year)
    pooled = pd.concat(groups.values(), ignore_index=True)
    results = {str(k): metrics(g) for k, g in groups.items()}
    results["pooled"] = metrics(pooled)
    results["quoted"] = metrics(pooled[pooled.matched])
    # Personal results only use weeks with an explicit owner mapping.
    for season, played in groups.items():
        owner = read(str(season))[0].get("mine")
        if owner is None:
            continue
        mine = set()
        for week in played.week.unique():
            for team in read(f"{season}-{week}-match"):
                if str(team.get("roster_id")) == str(owner):
                    mine.update((week, pid) for pid in team.get("players", []))
        personal = played[pd.MultiIndex.from_frame(played[["week", "id"]]).isin(mine)]
        if not personal.empty:
            results[f"roster-{season}"] = metrics(personal)
    for pos in POSITIONS:
        results[pos] = metrics(pooled[pooled.pos == pos])
    for k, row in results.items():
        print(
            k,
            row["n"],
            {name: round(v["mae0"], 4) for name, v in row["models"].items()},
        )
    passed = all(
        results[k]["models"][b]["change"] > 0
        for k in [str(y), "pooled"]
        for b in ["sleeper", "current"]
    )
    latest = results[str(y)]
    report = dict(
        n=latest["n"],
        mae=latest["models"]["typical"]["mae"],
        year=y,
        **{k: latest["models"][k]["mae0"] for k in ["current", "sleeper", "optimized"]},
    )
    artifact = dict(year=y, passed=bool(passed), report=report, model=fits[y])
    pooled.to_csv(D / "component-replay.csv", index=False)
    (D / "component-validation.json").write_text(
        json.dumps(dict(results=results, fits=fits), allow_nan=False, indent=2)
    )
    (D / "component-fit.json").write_text(json.dumps(artifact, allow_nan=False))
    baselines = [
        "current",
        "sleeper",
        "event",
        "enhanced",
        "optimized",
        "independent",
        "typical",
    ]
    improved = all(
        results[s]["adjusted"][k]["change"] > 0
        for s in ("pooled", str(y))
        for k in baselines
    )
    median = dict(
        year=y,
        passed=bool(improved),
        offsets=sleeper_median.fit(x, y),
        report=dict(
            n=latest["n"],
            year=y,
            mae=latest["adjusted"]["sleeper"]["mae"],
            typical=latest["adjusted"]["typical"]["mae0"],
            sleeper=latest["adjusted"]["sleeper"]["mae0"],
        ),
    )
    (D / "sleeper-median.json").write_text(json.dumps(median, allow_nan=False))
    print("Typical gate:", passed, "Sleeper median gate:", improved)


if __name__ == "__main__":
    run()
