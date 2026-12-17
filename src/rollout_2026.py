"""Rollout of the 2026 regular season after week 2, using the embedding math from predict_winners.py.

  * Train: the 32 week 1-2 games (week 1 games use the 'preseason' embeddings, week 2 games the 'week1' ones,
    exactly as in predict_winners.py), no-intercept logistic regression on [win-axis gap, a - b].
  * Rollout: every remaining regular-season game (weeks 3+) is scored with the newest embeddings we have,
    the 'week2' window (tweets written after the week 2 games). There are no tweets for later weeks, so the
    team vectors stay frozen -- the same matchup always gets the same probability.
  * Season Monte Carlo: sample every remaining game from those probabilities N times -> expected wins.
  * Where the nflverse schedule already has a final score, the rollout's picks are checked against it
    (predictions never see those scores).

--embeddings cnn swaps the CBOW window vectors for the fine-tuned embedding layer of the CNN+attention
model (model/cbow_cnn_attn.pt). That is ONE static matrix, so every game (training and rollout) uses it.
Caveat: it was initialised from a CBOW trained on all windows, so its vectors have seen the week 1-2 post-game
tweets; the in-sample fit on the 32 training games is therefore optimistic. The check against real weeks 3+
results is still out-of-sample.

Run:  .venv/bin/python src/rollout_2026.py [--embeddings cbow|cnn] [--sims 5000] [--C 0.1]
"""
import argparse
from pathlib import Path

import nflreadpy as nfl
import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import LogisticRegression

import predict_winners as pw

ROOT = Path(__file__).resolve().parent.parent
SEASON = 2026
ROLLOUT_WINDOW = "week2"          # latest embeddings: built from posts written after week 2


def remaining_schedule() -> pd.DataFrame:
    s = pd.DataFrame(nfl.load_schedules([SEASON])
                     .filter(pl.col("game_type").eq("REG") & (pl.col("week") > 2))
                     .select("week", "gameday", "home_team", "away_team", "home_score", "away_score")
                     .sort("week", "gameday")
                     .to_dicts())          # no pyarrow in this venv, so skip polars' to_pandas()
    s = s.rename(columns={"home_team": "Home", "away_team": "Away"})
    s["team1"], s["team2"] = s["Home"].map(pw.NICKNAME), s["Away"].map(pw.NICKNAME)
    return s


def load_cnn_embeddings() -> pw.KV:
    """word -> vector from the CNN's fine-tuned embedding layer (needs torch, i.e. the main .venv)."""
    import torch
    ckpt = torch.load(ROOT / "model" / "cbow_cnn_attn.pt", map_location="cpu", weights_only=True)
    weight = ckpt["state_dict"]["emb.weight"].numpy()
    return pw.KV({w: weight[i] for w, i in ckpt["vocab"].items() if w not in ("<pad>", "<unk>")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", choices=("cbow", "cnn"), default="cbow")
    ap.add_argument("--sims", type=int, default=5000)
    ap.add_argument("--C", type=float, default=0.1)
    args = ap.parse_args()

    train = pw.load_games()                                   # weeks 1-2, ties removed
    if args.embeddings == "cnn":
        cnn = load_cnn_embeddings()
        missing = [t for t in pw.NICKNAME.values() if t not in cnn]
        print(f"CNN embeddings: {len(cnn)} words | team tokens missing: {missing or 'none'}")
        pw.load_window = lambda window: cnn                   # same static matrix for every window
        tag = "_cnn"
    else:
        tag = ""
    X, y = pw.build(train)
    model = LogisticRegression(C=args.C, fit_intercept=False, max_iter=1000).fit(X, y)
    print(f"trained on {len(train)} games (weeks 1-2), C={args.C} | in-sample accuracy {model.score(X, y):.3f}")

    kv = pw.load_window(ROLLOUT_WINDOW)
    sched = remaining_schedule()
    sched["p_home"] = [model.predict_proba([pw.features(kv, g.team1, g.team2)])[0, 1] for g in sched.itertuples()]
    sched["pick"] = np.where(sched.p_home > 0.5, sched.Home, sched.Away)
    print(f"{len(sched)} remaining regular-season games (weeks {sched.week.min()}-{sched.week.max()}) | "
          f"P(home) range {sched.p_home.min():.3f}-{sched.p_home.max():.3f}, "
          f"std {sched.p_home.std():.3f}, picks home {np.mean(sched.p_home > 0.5):.0%}")

    # ---- check against real results already in the schedule (never used for prediction) ----
    done = sched.dropna(subset=["home_score", "away_score"])
    done = done[done.home_score != done.away_score]
    if len(done):
        home_won = done.home_score > done.away_score
        hit = (done.p_home > 0.5) == home_won
        print(f"\nPicks vs actual results so far: {hit.sum()}/{len(done)} = {hit.mean():.3f} "
              f"(always-home baseline {home_won.mean():.3f}) over weeks {done.week.min()}-{done.week.max()}")
        print(hit.groupby(done.week).mean().round(2).to_dict())

    # ---- season Monte Carlo: current record after week 2 + sampled remainder ----
    rng = np.random.default_rng(42)
    wins0 = {t: 0 for t in pw.NICKNAME}
    for g in train.itertuples():
        wins0[g.Home if g.team1_won else g.Away] += 1
    idx = {t: i for i, t in enumerate(pw.NICKNAME)}
    h = sched.Home.map(idx).to_numpy()
    a = sched.Away.map(idx).to_numpy()
    home_wins = rng.random((args.sims, len(sched))) < sched.p_home.to_numpy()
    wins = np.tile(np.array([wins0[t] for t in pw.NICKNAME]), (args.sims, 1))
    for j in range(len(sched)):
        wins[:, h[j]] += home_wins[:, j]
        wins[:, a[j]] += ~home_wins[:, j]
    table = pd.DataFrame({"team": list(pw.NICKNAME), "wins_after_wk2": [wins0[t] for t in pw.NICKNAME],
                          "exp_wins": wins.mean(0), "sd": wins.std(0),
                          "p10": np.percentile(wins, 10, axis=0), "p90": np.percentile(wins, 90, axis=0)})
    table = table.sort_values("exp_wins", ascending=False).reset_index(drop=True)
    print(f"\nProjected final regular-season wins ({args.sims} simulated rollouts):")
    print(table.round(2).to_string(index=False))

    out = ROOT / "data_elo"
    out.mkdir(exist_ok=True)
    sched.to_csv(out / f"rollout_2026{tag}_games.csv", index=False)
    table.to_csv(out / f"rollout_2026{tag}_standings.csv", index=False)
    print(f"\nwrote rollout csvs to {out}")


if __name__ == "__main__":
    main()
