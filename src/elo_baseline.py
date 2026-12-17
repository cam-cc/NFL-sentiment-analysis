"""Elo baseline on 2026 regular-season games (default weeks 3-13) to compare with the embedding rollouts.

Two versions, both predicting 'home team wins' when Home_Elo > Away_Elo:
  * frozen    : ratings as they stood after week 2, never updated -> same information the embedding rollouts had
  * walk-forward : ratings updated after every game (each game is predicted BEFORE its own result is used)
Also compares per-game against data_elo/rollout_2026[_cnn]_games.csv (same 160 games).

Run:  .venv/bin/python src/elo_baseline.py [--first 3 --last 13]
"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl

import elo_2026 as e
from elo_sim import ABBR_TO_ID, make_teams, play_season, seed_teams

ROOT = Path(__file__).resolve().parent.parent


def acc(pred_home, home_won):
    return float(np.mean(np.asarray(pred_home) == np.asarray(home_won)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=3)
    ap.add_argument("--last", type=int, default=13)
    args = ap.parse_args()

    teams = make_teams()
    seed_teams(e.nflverse_games(e.SEASON - 1), teams)
    seed_teams(e.fetch_preseason(), teams)
    play_season(e.nflverse_games(e.SEASON, weeks=[1, 2]), teams)
    frozen = {i: t.elo for i, t in enumerate(teams)}                  # ratings after week 2

    games = e.nflverse_games(e.SEASON, weeks=list(range(args.first, args.last + 1)))
    games = games.filter(pl.col("Home Score") != pl.col("Away Score"))        # no winner in a tie
    # NB: play_season would mis-handle ties anyway; they are removed from the update stream too
    walk = play_season(games, teams)                                  # adds pre-game Home_Elo / Away_Elo

    home_won = (walk["Home Score"] > walk["Away Score"]).to_numpy()
    h = np.array([ABBR_TO_ID[x] for x in walk["Home"]])
    a = np.array([ABBR_TO_ID[x] for x in walk["Away"]])
    pred_frozen = np.array([frozen[i] for i in h]) > np.array([frozen[i] for i in a])
    pred_walk = (walk["Home_Elo"] > walk["Away_Elo"]).to_numpy()

    print(f"\n{len(walk)} games, weeks {args.first}-{args.last}")
    print(f"always home team            {home_won.mean():.3f}")
    print(f"Elo frozen after week 2     {acc(pred_frozen, home_won):.3f}")
    print(f"Elo walk-forward            {acc(pred_walk, home_won):.3f}")

    # same 160 games for the embedding rollouts, matched on week + teams
    key = walk.select("week", "Home", "Away").with_columns(
        pl.Series("won", home_won), pl.Series("frozen", pred_frozen), pl.Series("walk", pred_walk))
    for name, f in (("CBOW rollout", "rollout_2026_games.csv"), ("CNN rollout", "rollout_2026_cnn_games.csv"), ("sentiment rollout", "rollout_2026_sentiment_games.csv")):
        r = pl.read_csv(ROOT / "data_elo" / f).select("week", "Home", "Away", pl.col("p_home").gt(0.5).alias("emb"))
        m = key.join(r, on=["week", "Home", "Away"])
        print(f"{name:27s} {acc(m['emb'], m['won']):.3f}  ({len(m)} matched) | agrees with frozen Elo "
              f"{acc(m['emb'], m['frozen']):.0%}, walk-forward Elo {acc(m['emb'], m['walk']):.0%}")

    print("\nper-week accuracy  week: frozen / walk-forward")
    for wk in sorted(set(walk["week"])):
        msk = (walk["week"] == wk).to_numpy()
        print(f"  {wk:2d}: {acc(pred_frozen[msk], home_won[msk]):.2f} / {acc(pred_walk[msk], home_won[msk]):.2f}  (n={msk.sum()})")


if __name__ == "__main__":
    main()
