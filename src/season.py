#building a working model of a season from a fixed date

#An NFL season is modelled by weeks with thursday being the first day
#there are perturbations to this format, because the league aims to maximize viewership,
#so we will just download the season data

#we'er going to use nflreadpy (nflverse) as it is free


#!pip install nflreadpy
import datetime as dt

import nflreadpy as nfl
from nflreadpy.config import update_config
import polars as pl


update_config(
    cache_mode="memory",
    cache_dir='~/my_cache_dir',
    cache_duration=86400,
    verbose=False,
    timeout=30,
    user_agent='nflreadpy/v0.1.1'
)


def load_pl_f(season: int) -> pl.DataFrame:
    """Team stats for a season. Already a polars frame, so no numpy round trip
    (which would throw away the column names and dtypes)."""
    return nfl.load_team_stats([season])


def weekly_fixtures(season: int) -> dict[int, pl.DataFrame]:
    """One frame per week, one row per game, with the date window the scraper needs.

    Columns: week, home_team, away_team, gameday, start_date, end_date
    start_date/end_date are ISO strings (YYYY-MM-DD). end_date is exclusive,
    matching twitter's `until:` operator.
    """
    schedule = nfl.load_schedules([season]).filter(pl.col("game_type") == "REG")
    fixtures = schedule.select(
        "week",
        "home_team",
        "away_team",
        pl.col("gameday").str.to_date(),
    ).with_columns(
        start_date=pl.col("gameday").dt.strftime("%Y-%m-%d"),
        end_date=(pl.col("gameday") + dt.timedelta(days=1)).dt.strftime("%Y-%m-%d"),
    )
    return {
        week[0]: frame.sort("gameday")
        for week, frame in fixtures.partition_by("week", as_dict=True).items()
    }


def week_window(fixtures: pl.DataFrame) -> tuple[str, str]:
    """(start_date, end_date) covering every game in a week's fixtures."""
    start = fixtures["gameday"].min()
    end = fixtures["gameday"].max() + dt.timedelta(days=1)
    return start.isoformat(), end.isoformat()


def scrape_inputs(season: int, week: int) -> list[tuple[str, str, str]]:
    """(team, start_date, end_date) for every team playing in `week`.
    Matches get_unique_tweets(username, password, team, start_date, end_date)."""
    fixtures = weekly_fixtures(season)[week]
    start, end = week_window(fixtures)
    teams = pl.concat([fixtures["home_team"], fixtures["away_team"]]).unique().sort()
    return [(team, start, end) for team in teams]


if __name__ == '__main__':
    weeks = weekly_fixtures(2026)
    for wk, games in sorted(weeks.items()):
        print(f"Week {wk}: {games.height} games, window {week_window(games)}")
