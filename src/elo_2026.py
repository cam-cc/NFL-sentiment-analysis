"""Elo simulation for the 2026 season: 2025 results -> 2026 preseason -> 2026 weeks 1-2.

Data (both free, no API key):
  * nflverse via nflreadpy : 2025 full season (seed) and 2026 regular-season weeks 1-2 results
  * ESPN public scoreboard : 2026 preseason results (nflverse schedules don't carry preseason games)

Rating logic is reused from elo_sim.py (the notebook port):
  * 2025 season and the preseason both go through seed_teams (the milder transfer factors, because
    preseason scores are a weak signal),
  * weeks 1-2 go through play_season, which records each game's PRE-game Home_Elo / Away_Elo.
Unlike the notebook's 2025 run, no games are filtered out (the notebook dropped each team's first game
because it had no 'days off' value); here every week 1-2 game is simulated.

Run:  .venv/bin/python src/elo_2026.py [--out-dir data_elo]
"""
import argparse
import json
import urllib.request
from pathlib import Path

import nflreadpy as nfl
import polars as pl

from elo_sim import make_teams, play_season, seed_teams

ROOT = Path(__file__).resolve().parent.parent
SEASON = 2026
PRESEASON_WEEKS = (1, 2, 3, 4)
ESPN_URL = ("https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
            "?seasontype=1&week={week}&dates={year}")

# ESPN abbreviations that differ from the notebook's / nflverse's
ESPN_TO_ABBR = {"WSH": "WAS", "LAR": "LA"}


def games_frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={"Date": pl.String, "Home": pl.String, "Away": pl.String,
                                      "Home Score": pl.Int64, "Away Score": pl.Int64})


def fetch_preseason(year: int = SEASON) -> pl.DataFrame:
    rows = []
    for week in PRESEASON_WEEKS:
        req = urllib.request.Request(ESPN_URL.format(week=week, year=year),
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            events = json.load(r).get("events", [])
        for e in events:
            comp = e["competitions"][0]
            if e["status"]["type"]["name"] != "STATUS_FINAL":
                continue
            side = {c["homeAway"]: c for c in comp["competitors"]}
            abbr = lambda c: ESPN_TO_ABBR.get(c["team"]["abbreviation"], c["team"]["abbreviation"])
            rows.append({"Date": e["date"], "Home": abbr(side["home"]), "Away": abbr(side["away"]),
                         "Home Score": int(side["home"]["score"]), "Away Score": int(side["away"]["score"])})
        print(f"preseason week {week}: {len(events)} games")
    return games_frame(rows).sort("Date")


def nflverse_games(season: int, weeks: list[int] | None = None, final_only: bool = True) -> pl.DataFrame:
    s = nfl.load_schedules([season])
    if weeks is not None:
        s = s.filter(pl.col("game_type").eq("REG") & pl.col("week").is_in(weeks))
    if final_only:
        s = s.filter(pl.col("home_score").is_not_null())
    return (s.sort("gameday", "gametime")
             .select(pl.col("gameday").alias("Date"), pl.col("home_team").alias("Home"), pl.col("away_team").alias("Away"),
                     pl.col("home_score").cast(pl.Int64).alias("Home Score"),
                     pl.col("away_score").cast(pl.Int64).alias("Away Score"),
                     "week", "game_type"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data_elo")
    args = ap.parse_args()
    args.out_dir.mkdir(exist_ok=True)

    prior = nflverse_games(SEASON - 1)
    pre = fetch_preseason()
    reg = nflverse_games(SEASON, weeks=[1, 2])
    print(f"{SEASON - 1} season: {len(prior)} games | {SEASON} preseason: {len(pre)} games | {SEASON} weeks 1-2: {len(reg)} games")
    pre.write_csv(args.out_dir / f"preseason_{SEASON}.csv")
    reg.write_csv(args.out_dir / f"weeks12_{SEASON}.csv")

    teams = make_teams()
    seed_teams(prior, teams)
    after_prior = {t.name: t.elo for t in teams}
    seed_teams(pre, teams)
    after_pre = {t.name: t.elo for t in teams}
    games = play_season(reg, teams)
    games.write_csv(args.out_dir / f"elo_games_{SEASON}.csv")

    with pl.Config(tbl_rows=40, tbl_cols=-1, tbl_hide_dataframe_shape=True):
        print(games.select("week", "Home", "Away", "Home Score", "Away Score", "Home_Elo", "Away_Elo"))
    print(f"\n{'team':5s} {'after 2025':>11s} {'after pre':>10s} {'after wk2':>10s}")
    for t in sorted(teams, key=lambda t: -t.elo):
        print(f"{t.name:5s} {after_prior[t.name]:11.1f} {after_pre[t.name]:10.1f} {t.elo:10.1f}")
    print(f"average elo {sum(t.elo for t in teams) / len(teams):.2f}")
    pd_ = pl.DataFrame({"team": [t.name for t in teams], "elo": [t.elo for t in teams]})
    pd_.write_csv(args.out_dir / f"team_elo_{SEASON}.csv")
    print(f"wrote csvs to {args.out_dir}")


if __name__ == "__main__":
    main()
