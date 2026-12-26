"""Reproduce supplemental historical player lines in private SIM_DATA.

Run python free_props.py --fetch once and omit --fetch for offline replay.
The original market-props.csv is untouched. The model prefers the expanded
file when present. Public sources are linked below. Never redistribute raw
snapshots. A Git commit timestamp dates the snapshot, not the underlying odds.
Only game identity is taken from nflverse weekly rosters and schedule.
"""

import argparse
import gzip
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from data import D
from market_lab import BOOKS, PK, decimal, schedule

REPO = "mackman08/nfl-prop-data"
PATH = "odds/nfl_player_props_latest.csv"
SAMPLE = "https://endzoneapi.com/samples/nfl-player-props-sample.csv"
ROSTERS = "https://github.com/nflverse/nflverse-data/releases/download/weekly_rosters/roster_weekly_{}.csv"
HQ = "https://sportsdatahq.com/samples/data-packages/"
PACKAGES = [
    "nfl-s2024-props-sample.zip",
    "nfl-s2025-props-sample.zip",
    "nfl-props-sample.zip",
    "nfl-complete-sample.zip",
]
CACHE = D / "free-props-cache"
INDEX = D / "free-props-commits.csv"
TEAMS = dict(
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
        strict=True,
    )
)
MARKETS = {
    "Passing Yards": "passing_yards",
    "Rushing Yards": "rushing_yards",
    "Receptions": "receptions",
    "Receiving Yards": "receiving_yards",
    "player_reception_yds": "receiving_yards",
    "player_receptions": "receptions",
    "player_rush_attempts": "rushing_attempts",
    "player_pass_yds": "passing_yards",
    "player_rush_yds": "rushing_yards",
}
COLS = PK + [
    "book",
    "market",
    "captured_at",
    "line",
    "over_decimal",
    "under_decimal",
    "phase",
    "source",
    "timestamp_type",
    "revision",
]


def fetch(url, **params):
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r


def update():
    rows = []
    page = 1
    while True:
        records = fetch(
            f"https://api.github.com/repos/{REPO}/commits",
            path=PATH,
            per_page=100,
            page=page,
        ).json()
        rows.extend((x["sha"], x["commit"]["committer"]["date"]) for x in records)
        if len(records) < 100:
            break
        page += 1
    pd.DataFrame(rows, columns=["sha", "captured_at"]).drop_duplicates().to_csv(
        INDEX, index=False
    )
    (D / SAMPLE.split("/")[-1]).write_bytes(fetch(SAMPLE).content)
    for package in PACKAGES:
        (D / package).write_bytes(fetch(HQ + package).content)
    for y in [2024, 2025, 2026]:
        (D / f"roster_weekly_{y}.csv").write_bytes(fetch(ROSTERS.format(y)).content)


def download(sha):
    path = CACHE / (sha + ".csv.gz")
    if not path.exists():
        body = fetch(f"https://raw.githubusercontent.com/{REPO}/{sha}/{PATH}").content
        path.write_bytes(gzip.compress(body))


def names(series):
    return (
        series.str.lower()
        .str.replace(r"\s+(?:jr|sr|ii|iii|iv|v)\.?$", "", regex=True)
        .str.replace("[^a-z0-9]", "", regex=True)
    )


def roster(games):
    fields = [
        "season",
        "week",
        "team",
        "full_name",
        "sleeper_id",
        "gsis_id",
        "game_type",
    ]
    frames = [
        pd.read_csv(
            D / f"roster_weekly_{y}.csv", dtype={"sleeper_id": str}, usecols=fields
        )
        for y in [2024, 2025, 2026]
    ]
    r = pd.concat(frames, ignore_index=True).query("game_type=='REG'").copy()
    cross = (
        pd.read_csv(D / "ids.csv", dtype=str, usecols=["gsis_id", "sleeper_id"])
        .dropna()
        .drop_duplicates()
    )
    cross = cross[~cross.gsis_id.duplicated(False)]
    r["id"] = r.sleeper_id.fillna(r.gsis_id.map(cross.set_index("gsis_id").sleeper_id))
    r["name"] = names(r.full_name)
    return (
        r[PK + ["name", "gsis_id"]]
        .dropna(subset=["id"])
        .merge(
            games[["season", "week", "team", "opp", "kick"]],
            on=["season", "week", "team"],
            validate="many_to_one",
        )
    )


def snapshots(games, index, asof):
    """Select the last strictly pregame commit for each kickoff window."""
    kicks = (
        games.loc[games.season == 2026, ["kick"]]
        .dropna()
        .drop_duplicates()
        .sort_values("kick")
    )
    index = index[index.captured_at <= asof].sort_values("captured_at")
    return pd.merge_asof(
        kicks,
        index,
        left_on="kick",
        right_on="captured_at",
        tolerance=pd.Timedelta(days=4),
        allow_exact_matches=False,
    ).dropna()


def hq_sample(path):
    # Exclude all grading columns from the source files by construction.
    with zipfile.ZipFile(path) as archive:
        (member,) = [
            n for n in archive.namelist() if "player_props" in n and n.endswith(".csv")
        ]
        fields = [
            "game_id",
            "player_id",
            "bookmaker",
            "market",
            "line",
            "over_odds",
            "under_odds",
            "captured_at",
        ]
        with archive.open(member) as handle:
            q = pd.read_csv(handle, usecols=fields)
    q[["away", "home"]] = q.game_id.str.split("_", expand=True)[[2, 3]]
    q["captured_at"] = q.captured_at.str.replace(r"[+]00$", "Z", regex=True)
    return q.rename(columns={"bookmaker": "sportsbook", "player_id": "gsis_id"})


def normalize(raw, players, asof, *, provider=None):
    q = raw.copy()
    q["market"] = q.market.map(MARKETS)
    q["book"] = q.sportsbook.str.lower().replace({"hardrockbet": "hardrock"})
    for field in ["line", "over_odds", "under_odds"]:
        q[field] = pd.to_numeric(q[field], errors="coerce")
    q = q[
        q.market.notna()
        & q.book.isin(BOOKS | {"espnbet"})
        & q.line.between(0, 600)
        & q.over_odds.abs().between(100, 10000)
        & q.under_odds.abs().between(100, 10000)
    ].copy()
    q["over_decimal"] = decimal(q.over_odds)
    q["under_decimal"] = decimal(q.under_odds)
    q["dist"] = (q.under_decimal / (q.over_decimal + q.under_decimal) - 0.5).abs()
    q = q[q.dist <= 0.15].copy()
    if provider:
        q["captured_at"] = pd.to_datetime(
            q.captured_at.where(q.captured_at.str.contains(r"(?:Z|[+-]\d\d:?\d\d)$")),
            utc=True,
            format="mixed",
            errors="coerce",
        )
        keys = ["season", "week", "gsis_id"]
        q["season"] = q.game_id.str[:4].astype(int)
        q["week"] = q.game_id.str.split("_").str[1].astype(int)
        q["source"] = provider
        q["timestamp_type"] = "captured"
        q["revision"] = pd.NA
    else:
        keys = ["kick", "name"]
        q["name"] = names(q.player)
        teams = q.game.str.extract(r"([^ ]+) @ .*?([^ ]+)$")
        q["away"] = teams[0].map(TEAMS)
        q["home"] = teams[1].map(TEAMS)
        q["source"] = REPO
        q["timestamp_type"] = "git_commit"
    q = q.dropna(subset=keys + ["away", "home"])
    q["row"] = range(len(q))
    q = q.merge(players, on=keys)
    both = ((q.home == q.team) & (q.away == q.opp)) | (
        (q.home == q.opp) & (q.away == q.team)
    )
    q = q[
        both
        & (q.captured_at < q.kick)
        & (q.captured_at <= asof)
        & (q.kick - q.captured_at <= pd.Timedelta(days=4))
    ].copy()
    q = q[~q.row.duplicated(False)].copy()
    q["phase"] = "snapshot"
    return q.sort_values(["dist", "line"]).drop_duplicates(
        PK + ["market", "captured_at", "book"]
    )[COLS]


def build(asof, online=False):
    if online:
        update()
    games = schedule()
    players = roster(games)
    index = pd.read_csv(INDEX, parse_dates=["captured_at"])
    selected = snapshots(games, index, asof)
    if online:
        CACHE.mkdir(exist_ok=True)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(download, selected.sha.unique()))
    frames = []
    for sha, group in selected.groupby("sha"):
        raw = pd.read_csv(CACHE / (sha + ".csv.gz"))
        raw = raw[raw.under_odds.notna()].copy()
        raw["revision"] = sha
        frames.append(raw.merge(group[["kick", "captured_at"]], how="cross"))
    sample = pd.read_csv(D / SAMPLE.split("/")[-1]).rename(
        columns={"bookmaker": "sportsbook"}
    )
    parts = [normalize(sample, players, asof, provider="EndzoneAPI")]
    hq = pd.concat([hq_sample(D / name) for name in PACKAGES], ignore_index=True)
    parts.append(normalize(hq, players, asof, provider="SportsDataHQ"))
    if frames:
        parts.append(normalize(pd.concat(frames, ignore_index=True), players, asof))
    orig = D / "market-props.csv"
    if orig.exists():
        old = pd.read_csv(orig, dtype={"id": str})
        if "source" not in old:
            old["source"] = "existing"
        if "timestamp_type" not in old:
            old["timestamp_type"] = "captured"
        old["captured_at"] = pd.to_datetime(old.captured_at, utc=True, format="mixed")
        parts.append(old[old.captured_at <= asof])
    return (
        pd.concat(parts, ignore_index=True)
        .drop_duplicates(PK + ["book", "market", "captured_at", "line"])
        .sort_values(PK + ["book", "market", "captured_at"])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    data = build(pd.Timestamp.now(tz="UTC"), online=args.fetch)
    print(data.groupby(["source", "season", "week"]).size())
    temp = D / "market-props-expanded.tmp"
    data.to_csv(temp, index=False)
    temp.replace(D / "market-props-expanded.csv")


def refresh_week(directory, year, week):
    """Refresh the private cloud snapshot only. Commit time is a proxy for quote time."""
    from io import BytesIO
    import re

    now = pd.Timestamp.now(tz="UTC")
    games = schedule()
    games = games[(games.season == year) & (games.week == week) & (games.kick > now)]
    if games.empty or games.kick.min() - now > pd.Timedelta(days=4):
        return 0
    resp = requests.get(
        f"https://api.github.com/repos/{REPO}/commits",
        params={"path": PATH, "per_page": 1},
        timeout=4,
    )
    resp.raise_for_status()
    commit = resp.json()[0]
    sha = commit["sha"]
    stamp = pd.Timestamp(commit["commit"]["committer"]["date"])
    if (
        not re.fullmatch("[a-f0-9]{40}", sha)
        or not now - pd.Timedelta(days=4) <= stamp <= now
    ):
        return 0
    path = D / "market-props-expanded.csv"
    old = (
        pd.read_csv(path, dtype={"id": str})
        if path.exists()
        else pd.DataFrame(columns=COLS)
    )
    if old.revision.eq(sha).any():
        return 0
    response = requests.get(
        f"https://raw.githubusercontent.com/{REPO}/{sha}/{PATH}", timeout=5
    )
    response.raise_for_status()
    raw = pd.read_csv(BytesIO(response.content))
    roster = pd.DataFrame(
        [
            (i, {"LAR": "LA", "WSH": "WAS", "JAC": "JAX"}.get(d[1], d[1]), d[3])
            for i, d in directory.items()
            if d[0] in {"QB", "RB", "TE", "WR"}
        ],
        columns=["id", "team", "name"],
    )
    roster["name"] = names(roster.name)
    players = roster.merge(games[["season", "week", "team", "opp", "kick"]], on="team")
    q = raw.assign(captured_at=stamp, revision=sha).merge(
        games[["kick"]].drop_duplicates(), how="cross"
    )
    new = normalize(q, players, now)
    if new.empty:
        return 0
    tmp = path.with_suffix(".pending")
    pd.concat([old, new], ignore_index=True).to_csv(tmp, index=False)
    tmp.replace(path)
    return len(new)
