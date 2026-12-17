"""Predict 2026 week 1-2 NFL winners from CBOW embeddings (adapted from the pasted script).

Differences from the paste, forced by what data exists:
  * embeddings come from model/windows/emb_<window>.csv (X + Bluesky combined, one CBOW model per window,
    made by src/w2v_windows.py) instead of emb/week_{w}.kv
  * week w games use the PREVIOUS window's embeddings: week 1 -> 'preseason', week 2 -> 'week1'
    (the week1 window's tweets are dated after the week 1 games, the preseason window's before them)
  * games come from data_elo/weeks12_2026.csv; team1 = home team. Teams are matched by nickname token.
There are only 32 games, so two folds are run: train wk1 / test wk2, and train wk2 / test wk1.
An Elo baseline (data_elo/elo_games_2026.csv, pre-game ratings) is shown for comparison.

Run:  .venv/bin/python src/predict_winners.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
EMB_DIR = ROOT / "model" / "windows"
PREV_WINDOW = {1: "preseason", 2: "week1"}

NICKNAME = {
    "ARI": "cardinals", "ATL": "falcons", "BAL": "ravens", "BUF": "bills", "CAR": "panthers", "CHI": "bears",
    "CIN": "bengals", "CLE": "browns", "DAL": "cowboys", "DEN": "broncos", "DET": "lions", "GB": "packers",
    "HOU": "texans", "IND": "colts", "JAX": "jaguars", "KC": "chiefs", "LV": "raiders", "LAC": "chargers",
    "LA": "rams", "MIA": "dolphins", "MIN": "vikings", "NE": "patriots", "NO": "saints", "NYG": "giants",
    "NYJ": "jets", "PHI": "eagles", "PIT": "steelers", "SF": "49ers", "SEA": "seahawks", "TB": "buccaneers",
    "TEN": "titans", "WAS": "commanders",
}

WIN_WORDS = ["win", "won", "victory", "dominant", "clutch", "undefeated"]
LOSS_WORDS = ["loss", "lost", "choke", "embarrassing", "blowout", "fired"]


class KV(dict):
    """Minimal stand-in for gensim KeyedVectors: word -> vector."""


_cache = {}


def load_window(window) -> KV:
    if window not in _cache:
        df = pd.read_csv(EMB_DIR / f"emb_{window}.csv")
        _cache[window] = KV(zip(df["word"].astype(str), df.drop(columns="word").to_numpy()))
    return _cache[window]


def unit(v):
    return v / np.linalg.norm(v)


def win_axis(kv):
    """Direction in this window's space that points from 'losing' talk to 'winning' talk."""
    win = np.mean([kv[w] for w in WIN_WORDS if w in kv], axis=0)
    loss = np.mean([kv[w] for w in LOSS_WORDS if w in kv], axis=0)
    return unit(win - loss)


def features(kv, t1, t2):
    """Antisymmetric features: swapping t1 and t2 flips the sign."""
    a, b = unit(kv[t1]), unit(kv[t2])
    axis = win_axis(kv)
    strength_gap = a @ axis - b @ axis
    return np.concatenate([[strength_gap], a - b])


def load_games():
    g = pd.read_csv(ROOT / "data_elo" / "weeks12_2026.csv")
    elo = pd.read_csv(ROOT / "data_elo" / "elo_games_2026.csv")[["Home", "Away", "week", "Home_Elo", "Away_Elo"]]
    g = g.merge(elo, on=["Home", "Away", "week"])
    g = g[g["Home Score"] != g["Away Score"]].copy()     # ties have no winner
    g["team1"], g["team2"] = g["Home"].map(NICKNAME), g["Away"].map(NICKNAME)
    g["team1_won"] = (g["Home Score"] > g["Away Score"]).astype(int)
    return g.reset_index(drop=True)


def build(games):
    X, y = [], []
    for _, g in games.iterrows():
        x = features(load_window(PREV_WINDOW[g.week]), g.team1, g.team2)
        X += [x, -x]                                     # add the swapped game too
        y += [g.team1_won, 1 - g.team1_won]
    return np.array(X), np.array(y)


def run_fold(games, train_week, test_week, C=0.1):
    train, test = games[games.week == train_week], games[games.week == test_week].copy()
    model = LogisticRegression(C=C, fit_intercept=False, max_iter=1000).fit(*build(train))
    kv = load_window(PREV_WINDOW[test_week])
    feats = [features(kv, g.team1, g.team2) for _, g in test.iterrows()]
    test["p_axis"] = [f[0] for f in feats]
    test["p_lr"] = [model.predict_proba([f])[0, 1] for f in feats]
    return test


if __name__ == "__main__":
    games = load_games()
    missing = {t for t in set(games.team1) | set(games.team2) for w in PREV_WINDOW.values() if t not in load_window(w)}
    print(f"{len(games)} games with a winner | team tokens missing from an embedding vocab: {sorted(missing) or 'none'}")

    out = pd.concat([run_fold(games, 1, 2), run_fold(games, 2, 1)]).sort_values(["week", "Date"])
    y = out.team1_won
    scores = {
        "always home team": np.ones(len(out)),
        "Elo (pre-game rating)": (out.Home_Elo > out.Away_Elo).astype(float),
        "win-axis only (no training)": (out.p_axis > 0).astype(float),
        "logistic regression on a-b": (out.p_lr > 0.5).astype(float),
    }
    print(f"\n{'method':32s} {'wk1':>6s} {'wk2':>6s} {'all':>6s}")
    for name, pred in scores.items():
        hit = pd.Series(pred.values if hasattr(pred, "values") else pred, index=out.index) == y
        print(f"{name:32s} {hit[out.week == 1].mean():6.2f} {hit[out.week == 2].mean():6.2f} {hit.mean():6.2f}")

    print("\nWeek 2 (trained on week 1 games, week-1 embeddings):")
    for _, g in out[out.week == 2].iterrows():
        mark = "ok " if (g.p_lr > 0.5) == bool(g.team1_won) else "MISS"
        print(f"  {mark} {g.team1:11s} vs {g.team2:11s}  P({g.team1} wins) = {g.p_lr:.2f}  "
              f"(home won: {bool(g.team1_won)})")
