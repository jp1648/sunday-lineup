"""As-of game and player markets for PPR analysis.

Optional SIM_DATA/market-props.csv stores a timestamped main line per book,
player and market. Run this file with the PropLine NFL sample filename to
normalize the public extract. PropLine (prop-line.com), CC BY 4.0,
https://huggingface.co/datasets/propline/graded-player-props-sample
Custom CSVs must include season, week, team (nflverse), id (Sleeper), market,
line, book and captured_at (timezone-aware ISO 8601). For binary 0.5 touchdown
lines also include over_decimal and under_decimal. Never provide live prices.
Closing estimates are last valid observations, not necessarily a final trade.
Only player IDs, game identifiers, pre-kickoff times, lines and prices enter.
The archive's grades, actual stats and scores are deliberately never loaded.
"""

import sys

import numpy as np
import pandas as pd

from data import D, ppr_rules, read

KEY = ["season", "week", "team"]
PK = KEY + ["id"]
RULES = ppr_rules()
STATS = {
    "rushing_yards": ("rush_yd", RULES["rush_yd"]),
    "receiving_yards": ("rec_yd", RULES["rec_yd"]),
    "passing_yards": ("pass_yd", RULES["pass_yd"]),
    "receptions": ("rec", RULES["rec"]),
    "rushing_attempts": ("rush_att", 0.43),
}
TD = "anytime_touchdowns"
MARKETS = [*STATS, TD]
COLUMNS = ["total", "margin", "win", "team_total", *MARKETS, "books", "move", "delta"]
BOOKS = {
    "draftkings",
    "fanduel",
    "betmgm",
    "pinnacle",
    "betrivers",
    "fanatics",
    "betonlineag",
    "betway",
    "bovada",
    "hardrock",
}


def decimal(price):
    value = pd.to_numeric(price, errors="coerce").where(lambda x: x.abs() >= 100)
    return 1 + (value / 100).where(value > 0, 100 / value.abs())


def schedule():
    g = pd.read_csv(D / "lines.csv", low_memory=False)
    g = g[(g.game_type == "REG") & (g.season >= 2023)].copy()
    g["kick"] = (
        pd.to_datetime(g.gameday + " " + g.gametime, errors="coerce")
        .dt.tz_localize("America/New_York")
        .dt.tz_convert("UTC")
    )
    views = []
    for a, b, sign in [("home", "away", 1), ("away", "home", -1)]:
        view = g[["season", "week", "kick"]].copy()
        view["team"] = g[a + "_team"]
        view["opp"] = g[b + "_team"]
        view["total"] = g.total_line
        view["margin"] = sign * g.spread_line
        view["team_total"] = (view.total + view.margin) * 0.5
        own = decimal(g[a + "_moneyline"])
        other = decimal(g[b + "_moneyline"])
        view["win"] = other / (own + other)
        views.append(view)
    return pd.concat(views, ignore_index=True)


def normalize_propline(path):
    """Convert the 14-day CC BY sample to our book-level observation schema."""
    fields = [
        "player_id",
        "home_team",
        "away_team",
        "commence_time",
        "market",
        "bookmaker",
        "outcome_name",
    ]
    cols = fields + [
        phase + "_" + k
        for phase in ["opening", "closing"]
        for k in ["at", "point", "price"]
    ]
    raw = pd.read_csv(path, usecols=cols)
    raw = raw[
        raw.bookmaker.isin(BOOKS) & raw.outcome_name.isin(["Over", "Under"])
    ].copy()
    ids = (
        pd.read_csv(D / "ids.csv", usecols=["espn_id", "sleeper_id"], dtype=str)
        .dropna()
        .drop_duplicates()
    )
    ids = ids[~ids.espn_id.duplicated(False) & ~ids.sleeper_id.duplicated(False)]
    raw["id"] = raw.player_id.map(dict(zip("espn:" + ids.espn_id, ids.sleeper_id)))
    raw["commence"] = pd.to_datetime(raw.commence_time, utc=True, format="mixed")
    raw["day"] = raw.commence.dt.normalize()
    raw["market"] = raw.market.map(
        {
            "player_reception_yds": "receiving_yards",
            "player_pass_yds": "passing_yards",
            "player_rush_yds": "rushing_yards",
            "player_receptions": "receptions",
        }
    )
    raw = raw.dropna(subset=["id", "market"])
    teams = dict(
        zip(
            [
                "Cardinals",
                "Falcons",
                "Ravens",
                "Bills",
                "Panthers",
                "Bears",
                "Bengals",
                "Browns",
                "Cowboys",
                "Broncos",
                "Lions",
                "Packers",
                "Texans",
                "Colts",
                "Jaguars",
                "Chiefs",
                "Chargers",
                "Rams",
                "Raiders",
                "Dolphins",
                "Vikings",
                "Patriots",
                "Saints",
                "Giants",
                "Jets",
                "Eagles",
                "Steelers",
                "49ers",
                "Seahawks",
                "Buccaneers",
                "Titans",
                "Commanders",
            ],
            [
                "ARI",
                "ATL",
                "BAL",
                "BUF",
                "CAR",
                "CHI",
                "CIN",
                "CLE",
                "DAL",
                "DEN",
                "DET",
                "GB",
                "HOU",
                "IND",
                "JAX",
                "KC",
                "LAC",
                "LA",
                "LV",
                "MIA",
                "MIN",
                "NE",
                "NO",
                "NYG",
                "NYJ",
                "PHI",
                "PIT",
                "SF",
                "SEA",
                "TB",
                "TEN",
                "WAS",
            ],
        )
    )
    raw["home"] = raw.home_team.str.split().str[-1].map(teams)
    raw["away"] = raw.away_team.str.split().str[-1].map(teams)
    # Game and team IDs only; this linkage has no in-game statistical fields.
    hist = (
        pd.read_csv(D / "history.csv", dtype={"id": str}, usecols=PK)
        .dropna()
        .drop_duplicates()
    )
    games = schedule().merge(hist, on=KEY)
    games["day"] = games.kick.dt.normalize()
    same = raw.merge(games, on=["day", "id"], validate="many_to_one")
    # Some source timestamps record an actual kickoff a few minutes after schedule.
    same = same[(same.kick - same.commence).abs() <= pd.Timedelta(minutes=15)].copy()
    same["kick"] = same[["kick", "commence"]].min(axis=1)
    same = same[
        ((same.home == same.team) & (same.away == same.opp))
        | ((same.away == same.team) & (same.home == same.opp))
    ]
    pairs = []
    for phase in ["opening", "closing"]:
        x = same.copy()
        x["captured_at"] = pd.to_datetime(
            x[phase + "_at"], utc=True, errors="coerce", format="mixed"
        )
        x["price"] = decimal(x[phase + "_price"])
        x["line"] = x[phase + "_point"]
        x = x[
            (x.captured_at < x.kick) & (x.captured_at >= x.kick - pd.Timedelta(days=14))
        ]
        fields = PK + ["bookmaker", "market", "captured_at", "line"]
        x = (
            x.pivot_table(
                index=fields, columns="outcome_name", values="price", aggfunc="median"
            )
            .dropna()
            .reset_index()
        )
        x["phase"] = phase
        x["distance"] = (x.Under / (x.Over + x.Under) - 0.5).abs()
        # Choose the most balanced two-way market at each timestamp, not ladders.
        x = x[x.distance <= 0.15].sort_values(["captured_at", "distance", "line"])
        pairs.append(x.drop_duplicates(fields[:-1], keep="first"))
    normalized = (
        pd.concat(pairs)
        .drop_duplicates(subset=fields + ["Over", "Under"], keep="last")
        .rename(
            columns={
                "bookmaker": "book",
                "Over": "over_decimal",
                "Under": "under_decimal",
            }
        )
    )
    return normalized.drop(columns="distance").sort_values(PK + ["captured_at"])


def observations(props, games, asof):
    required = PK + ["market", "line", "book", "captured_at"]
    if not set(required).issubset(props):
        raise ValueError("Missing player-market keys")
    q = props.merge(games[KEY + ["kick"]], on=KEY, validate="many_to_one")
    stamp = q.captured_at.astype(str)
    aware = stamp.str.contains(r"(?:[Zz]|[+-]\d\d:?\d\d)$")
    q["time"] = pd.to_datetime(
        stamp.where(aware), utc=True, errors="coerce", format="mixed"
    )
    q["line"] = pd.to_numeric(q.line, errors="coerce")
    q = q[
        q.market.isin(MARKETS)
        & q.line.between(0, 600)
        & (q.time < q.kick)
        & (q.time <= asof)
        & (q.time >= q.kick - pd.Timedelta(days=14))
        & q.book.notna()
    ].copy()
    td = q.market == TD
    if td.any():
        a = pd.to_numeric(q.get("over_decimal", np.nan), errors="coerce")
        b = pd.to_numeric(q.get("under_decimal", np.nan), errors="coerce")
        q.loc[td, "line"] = np.where(
            (q.line == 0.5) & (a > 1) & (b > 1) & np.isfinite(a + b),
            b / (a + b),
            np.nan,
        )[td]
    keys = PK + ["market", "book"]
    q = q.dropna(subset=["line"]).sort_values("time")
    # Conflicting same-time quotes cannot determine a unique main line.
    q = q[q.groupby(keys + ["time"]).line.transform("nunique") == 1]
    if q.empty:
        return pd.DataFrame(columns=PK + MARKETS + ["books", "move"])
    latest = (
        q.groupby(keys)
        .agg(first=("line", "first"), last=("line", "last"), ticks=("time", "nunique"))
        .reset_index()
    )
    latest["move"] = (latest["last"] - latest["first"]).where(latest.ticks > 1)
    result = (
        latest.groupby(PK + ["market"])["last"]
        .median()
        .unstack()
        .reindex(columns=MARKETS)
    )
    change = (
        latest.groupby(PK + ["market"]).move.median().unstack().reindex(columns=STATS)
    )
    change.loc[change.rushing_yards.notna(), "rushing_attempts"] = np.nan
    result["move"] = change.mul({k: v[1] for k, v in STATS.items()}).sum(
        axis=1, min_count=1
    )
    result["books"] = latest.groupby(PK).book.nunique()
    return result.reset_index()


def features(rows):
    """Use archived team lines and the latest valid pregame quote per book."""
    if not (D / "lines.csv").exists():
        return pd.DataFrame(
            np.nan, index=rows.index, columns=["market_" + k for k in COLUMNS]
        )
    schedule_data = schedule()
    pairs = rows[PK + ["opp"]].copy()
    pairs["id"] = pairs.id.astype(str)
    m = pairs.merge(schedule_data, on=KEY + ["opp"], how="left", validate="many_to_one")
    path = D / "market-props-expanded.csv"
    if not path.exists():
        path = D / "market-props.csv"
    if path.exists():
        raw = pd.read_csv(path, dtype={"id": str})
        book = observations(raw, schedule_data, pd.Timestamp.now(tz="UTC"))
        m = m.merge(book, on=PK, how="left", validate="many_to_one")
        m.loc[m.kick.isna(), MARKETS + ["move", "books"]] = np.nan
        # Prespecified partial adjustment, using only comparably defined components.
        m["delta"] = np.nan
        for (y, w), subset in m[m.books.notna()].groupby(["season", "week"]):
            key = f"{y}-{w}-projections"
            if not (D / (key + ".csv")).exists():
                continue
            projected = read(key)[0]
            for idx, r in subset.iterrows():
                baseline = projected.get(r.id, {})
                diff = [
                    (r[stat] - baseline[field]) * weight
                    for stat, (field, weight) in STATS.items()
                    if pd.notna(r[stat])
                    and field in baseline
                    and (stat != "rushing_attempts" or pd.isna(r.rushing_yards))
                ]
                if diff:
                    m.loc[idx, "delta"] = float(np.clip(sum(diff), -6, 6) * 0.25)
    out = m.reindex(columns=COLUMNS).astype(float).add_prefix("market_")
    out.index = rows.index
    return out


if __name__ == "__main__":
    data = normalize_propline(sys.argv[1])
    data.to_csv(D / "market-props.csv", index=False, mode="x")
    print("Normalized pregame quotes", len(data))
