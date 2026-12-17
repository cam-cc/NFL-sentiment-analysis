"""Elo simulation ported from nfl-statisical-2025-playoffs.ipynb (polars, Elo only).

Same procedure as the notebook:
  1. Every team starts at elo=100.
  2. seed_teams  : replay the whole 2024 season to seed the ratings.
  3. play_season : replay the filtered 2025 games (round > 5, no bye-week/first games, no round 18),
                   recording each game's PRE-game Home_Elo / Away_Elo, then updating the ratings.
The ratings are redistributed zero-sum-ish (the winner takes a share of the loser's elo), so the league
average stays at 100.

Schedule CSVs are the notebook's inputs; they are read from --data-dir (default ~/Downloads) and are not
copied into the repo.

Run:  .venv/bin/python src/elo_sim.py [--data-dir DIR] [--out elo_games.csv]
"""
import argparse
from pathlib import Path

import polars as pl

ABBR_TO_ID = {
    "ARI": 0, "ATL": 1, "BAL": 2, "BUF": 3, "CAR": 4, "CHI": 5,
    "CIN": 6, "CLE": 7, "DAL": 8, "DEN": 9, "DET": 10, "GB": 11,
    "HOU": 12, "IND": 13, "JAX": 14, "KC": 15, "LV": 16, "LAC": 17,
    "LA": 18, "MIA": 19, "MIN": 20, "NE": 21, "NO": 22, "NYG": 23,
    "NYJ": 24, "PHI": 25, "PIT": 26, "SF": 27, "SEA": 28, "TB": 29,
    "TEN": 30, "WAS": 31,
}

TEAM_TO_ABBR = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LA", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}

ROUND_NAMES = {"Wild Card Round": 19, "Divisional Round": 20, "Conference Champs": 21}


class team:
    def __init__(self, name, elo=100):
        self.name = name
        self.elo = elo

    def set_elo(self, new_elo):
        self.elo = new_elo


def make_teams(team_to_abbr=TEAM_TO_ABBR):
    return [team(abbr) for abbr in team_to_abbr.values()]


def smooth_season(season: pl.DataFrame) -> pl.DataFrame:
    """Parse date / score / team abbreviations (same columns as the notebook's smooth_season)."""
    return season.with_columns(
        pl.col("Date").str.to_datetime("%d/%m/%Y %H:%M")
    ).with_columns(
        pl.col("Result").str.extract(r"(\d+)\s*-\s*(\d+)", 1).cast(pl.Int64).alias("Home Score"),
        pl.col("Result").str.extract(r"(\d+)\s*-\s*(\d+)", 2).cast(pl.Int64).alias("Away Score"),
        pl.col("Date").dt.day().alias("Day"),
        pl.col("Date").dt.hour().alias("Hour"),
        # sklearn LabelEncoder == dense rank over the sorted unique values
        (pl.col("Location").rank("dense") - 1).cast(pl.Int64).alias("NumericLocation"),
        pl.col("Home Team").replace(TEAM_TO_ABBR).alias("Home"),
        pl.col("Away Team").replace(TEAM_TO_ABBR).alias("Away"),
    ).drop("Date", "Home Team", "Away Team", "Location")


def add_time_off(season: pl.DataFrame) -> pl.DataFrame:
    """Days-off between a team's consecutive games (as the notebook computes it, from the day-of-month)."""
    home_time = season.select("Home", "Day", "Match Number").rename({"Home": "Team"})
    away_time = season.select("Away", "Day", "Match Number").rename({"Away": "Team"})
    all_games = (
        pl.concat([home_time, away_time])
        .sort(["Team", "Match Number"])
        .with_columns((pl.col("Day") - pl.col("Day").shift(1).over("Team")).abs().alias("time_off"))
    )
    home_lookup = all_games.rename({"Team": "Home", "time_off": "home_time_off"}).select("Home", "Match Number", "home_time_off")
    away_lookup = all_games.rename({"Team": "Away", "time_off": "away_time_off"}).select("Away", "Match Number", "away_time_off")
    return (season
            .join(home_lookup, on=["Home", "Match Number"], how="left")
            .join(away_lookup, on=["Away", "Match Number"], how="left"))


def prepare_2025(season: pl.DataFrame) -> pl.DataFrame:
    """Playoff-name -> round number, drop unplayed games, round<=5, round 18, and first-game rows (null time off)."""
    season = season.with_columns(
        pl.col("Round Number").replace(ROUND_NAMES).alias("Round Number")
    )
    season = season.filter(pl.col("Result").is_not_null())
    season = season.with_columns(pl.col("Round Number").cast(pl.Int32)).drop("Result")
    season = season.filter(pl.col("Round Number") > 5)
    season = season.filter(pl.col("Round Number").ne(18))
    return season.filter(pl.col("home_time_off").is_not_null() & pl.col("away_time_off").is_not_null())


def seed_teams(season: pl.DataFrame, teams):
    """Replay the 2024 season to seed the ratings (smaller transfer factors than the 2025 sim)."""
    for g in season.iter_rows(named=True):
        home, away = teams[ABBR_TO_ID[g["Home"]]], teams[ABBR_TO_ID[g["Away"]]]
        hs, as_ = g["Home Score"], g["Away Score"]
        if hs > as_:
            if home.elo > away.elo:
                home.set_elo(home.elo + away.elo * 0.1)
                away.set_elo(away.elo * 0.9)
            else:
                home.set_elo(home.elo + away.elo * 0.15)
                away.set_elo(away.elo * 0.85)
        if as_ > hs:
            if home.elo > away.elo:
                away.set_elo(away.elo + home.elo * 0.2)
                home.set_elo(home.elo * 0.8)
            else:
                away.set_elo(away.elo + home.elo * 0.125)
                home.set_elo(home.elo * 0.875)
    return season


def play_season(season: pl.DataFrame, teams) -> pl.DataFrame:
    """Adds pre-game Home_Elo / Away_Elo to every game, then updates the ratings with the result."""
    home_elos, away_elos = [], []
    for g in season.iter_rows(named=True):
        home, away = teams[ABBR_TO_ID[g["Home"]]], teams[ABBR_TO_ID[g["Away"]]]
        home_elos.append(home.elo)
        away_elos.append(away.elo)
        hs, as_ = g["Home Score"], g["Away Score"]
        if hs > as_:
            if home.elo > away.elo:
                home.set_elo(home.elo + away.elo * 0.2)
                away.set_elo(away.elo * 0.8)
            else:
                home.set_elo(home.elo + away.elo * 0.30)   # upset
                away.set_elo(away.elo * 0.7)
        elif as_ > hs:
            if home.elo > away.elo:
                away.set_elo(away.elo + home.elo * 0.4)    # upset
                home.set_elo(home.elo * 0.6)
            else:
                away.set_elo(away.elo + home.elo * 0.25)
                home.set_elo(home.elo * 0.75)
    return season.with_columns(pl.Series("Home_Elo", home_elos), pl.Series("Away_Elo", away_elos))


def run(data_dir: Path):
    y24 = pl.read_csv(data_dir / "nfl-2024-UTC.csv", infer_schema_length=10000)
    y25 = pl.read_csv(data_dir / "nfl-2025-UTC (4).csv", infer_schema_length=10000)

    y24 = smooth_season(y24).drop("Result")
    y25 = prepare_2025(add_time_off(smooth_season(y25)))

    teams = make_teams()
    seed_teams(y24, teams)
    games = play_season(y25, teams)
    return games, teams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path.home() / "Downloads")
    ap.add_argument("--out", type=Path, default=None, help="optional csv for the per-game elos")
    args = ap.parse_args()

    games, teams = run(args.data_dir)
    print(games.select("Match Number", "Round Number", "Home", "Away", "Home Score", "Away Score", "Home_Elo", "Away_Elo"))
    for t in teams:
        print(f"{t.name} and elo {t.elo}")
    print(f"average elo {sum(t.elo for t in teams) / len(teams)}")
    if args.out:
        games.write_csv(args.out)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
