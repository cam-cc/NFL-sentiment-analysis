"""Sentiment-count rollout: rate each team by the share of good / neutral / bad posts written about it.

  1. Classify every post with OUR classifier (the hand-feature logistic regression, model/manual_feature.py;
     weights in model/manual_feature_weights.npz). RoBERTa's own labels are also scored as a reference.
  2. Per team and window (preseason / week1 / week2) count good, neutral, bad posts (the `team` column = the team
     the post was scraped for) and build a ratio:  score = (good + 0.5*neutral + prior) / (total + 2*prior)
     (neutral gets half credit; `prior` shrinks small samples toward 0.5).
  3. Matchup: team with the higher score wins. P(home wins) = sigmoid(k * (score_home - score_away)), k fit on the
     week 1-2 games (no intercept, so no home-field edge, antisymmetric like the embedding model).
     Week 1 games use the 'preseason' window, week 2 games 'week1' (posts written before each game, as before);
     the rollout of weeks 3+ uses the newest window 'week2'.  Scores stay frozen, as in the embedding rollouts.
  4. Compare with the real results already in the schedule (weeks 3-13) and Monte Carlo the season.

Run:  .venv/bin/python src/rollout_sentiment.py [--prior 5] [--sims 5000]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
import manual_feature as mf                       # noqa: E402  (the hand-feature classifier)

import predict_winners as pw                      # noqa: E402
from elo_sim import TEAM_TO_ABBR                  # noqa: E402
from rollout_2026 import remaining_schedule       # noqa: E402

PREV_WINDOW = pw.PREV_WINDOW                      # {1: 'preseason', 2: 'week1'}
ROLLOUT_WINDOW = "week2"


def load_posts(source: str = "bluesky") -> pd.DataFrame:
    """bluesky: every team's own raw Bluesky search results (25 posts/team/window, same sampling for all 32 teams;
    a post is only de-duplicated within its own team/window, so a game post counts for both teams it names).
    all: the cross-team-deduped X + Bluesky files in data_clean/."""
    if source == "bluesky":
        frames = [pd.read_csv(f, usecols=["text", "team", "sentiment", "window"])
                  for f in sorted((ROOT / "data").glob("*_bluesky.csv"))]
        df = pd.concat(frames, ignore_index=True).dropna(subset=["text", "team"])
        df["_k"] = df.text.str.lower().str.split().str.join(" ")
        df = df.drop_duplicates(["team", "window", "_k"]).drop(columns="_k").reset_index(drop=True)
    else:
        df = pd.concat([pd.read_csv(ROOT / "data_clean" / f"{p}_dedup.csv", usecols=["text", "team", "sentiment", "window"])
                        for p in ("tweets", "bluesky")], ignore_index=True).dropna(subset=["text", "team"])
    df["abbr"] = df["team"].map(TEAM_TO_ABBR)
    clf = mf.LogisticRegression()
    clf.load()
    X = np.array([mf.featurize(t) for t in df["text"]])
    df["ours"] = [mf.CLASS_NAMES[i] for i in clf.predict(X)]      # negative / neutral / positive
    print(f"{len(df)} posts classified | our classifier vs RoBERTa label agreement: {(df.ours == df.sentiment).mean():.3f}")
    return df


def team_scores(df, label_col, window, prior):
    """score per team abbr for one window. Returns (scores dict, counts DataFrame)."""
    w = df[df.window == window]
    counts = pd.crosstab(w.abbr, w[label_col]).reindex(columns=["positive", "neutral", "negative"], fill_value=0)
    counts = counts.reindex(list(TEAM_TO_ABBR.values()), fill_value=0)
    total = counts.sum(axis=1)
    score = (counts.positive + 0.5 * counts.neutral + prior) / (total + 2 * prior)
    score[total == 0] = np.nan                    # never scraped -> unrated (NOT a default 0.5)
    return score.to_dict(), counts


def games_diff(games, scores_for_week):
    return np.array([scores_for_week(g.week)[g.Home] - scores_for_week(g.week)[g.Away] for g in games.itertuples()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", type=float, default=5.0)
    ap.add_argument("--sims", type=int, default=5000)
    ap.add_argument("--source", choices=("bluesky", "all"), default="bluesky")
    args = ap.parse_args()

    df = load_posts(args.source)
    print(f"source={args.source}: posts per window {df.groupby('window').size().to_dict()}, teams {df.abbr.nunique()}")
    sched = remaining_schedule()
    done = sched.dropna(subset=["home_score", "away_score"])
    done = done[done.home_score != done.away_score].copy()
    done["home_won"] = done.home_score > done.away_score
    train = pw.load_games()

    results = {}
    for label_col, name in (("ours", "our classifier"), ("sentiment", "RoBERTa labels (reference)")):
        sc = {w: team_scores(df, label_col, w, args.prior)[0] for w in ("preseason", "week1", "week2")}
        d_all = games_diff(train, lambda wk: sc[PREV_WINDOW[wk]])
        ok = ~np.isnan(d_all)                                     # only games where BOTH teams have posts
        d_train, y_train = d_all[ok], train.team1_won.to_numpy()[ok]
        k_scale = d_train.std()
        X = np.concatenate([d_train, -d_train])[:, None] / k_scale
        y = np.concatenate([y_train, 1 - y_train])
        lr = LogisticRegression(C=1.0, fit_intercept=False).fit(X, y)
        d_roll = games_diff(sched, lambda wk: sc[ROLLOUT_WINDOW])
        p_home = np.where(np.isnan(d_roll), 0.5, lr.predict_proba((np.nan_to_num(d_roll) / k_scale)[:, None])[:, 1])
        in_sample = np.mean((d_train > 0) == y_train.astype(bool))
        d_done = games_diff(done, lambda wk: sc[ROLLOUT_WINDOW])
        rated = ~np.isnan(d_done)
        acc = np.mean((d_done[rated] > 0) == done.home_won.to_numpy()[rated])
        base = done.home_won.to_numpy()[rated].mean()
        results[label_col] = dict(name=name, sc=sc, p_home=p_home, acc=acc, in_sample=in_sample, n=int(rated.sum()))
        print(f"\n[{name}] games where both teams have posts: weeks 1-2 {ok.sum()}/32 (fit {in_sample:.3f}) | "
              f"rollout rated {int(np.sum(~np.isnan(d_roll)))}/{len(sched)} | weeks 3-13 out-of-sample "
              f"{acc:.3f} on {int(rated.sum())}/{len(done)} games (always-home on those: {base:.3f})")

    # ---- main run = our classifier ----
    main_r = results["ours"]
    score_now, counts = team_scores(df, "ours", ROLLOUT_WINDOW, args.prior)
    tab = counts.assign(total=counts.sum(axis=1), score=pd.Series(score_now)).sort_values("score", ascending=False)
    tab = tab[tab.total > 0]                                      # unscraped teams are unrated
    print(f"\nTeam sentiment ratings from the week2 window (our classifier, prior={args.prior}):")
    print(tab.rename(columns={"positive": "good", "negative": "bad"}).round(3).to_string())

    print("\nsensitivity (weeks 3-13 accuracy, not tuned): prior", end=" ")
    def rated_acc(scores):
        d = games_diff(done, lambda wk: scores)
        r = ~np.isnan(d)
        return np.mean((d[r] > 0) == done.home_won.to_numpy()[r])
    for pr in (0, 2, 5, 10, 20):
        print(f"{pr}: {rated_acc(team_scores(df, 'ours', ROLLOUT_WINDOW, pr)[0]):.3f}", end="  ")
    pc = df.groupby(["abbr", "ours"]).size().unstack(fill_value=0).reindex(columns=["positive", "neutral", "negative"], fill_value=0)
    ps = ((pc.positive + 0.5 * pc.neutral + args.prior) / (pc.sum(axis=1) + 2 * args.prior)).reindex(list(TEAM_TO_ABBR.values())).to_dict()
    print(f"\nall three windows pooled: {rated_acc(ps):.3f}")
    print("reference: always-home %.3f | CBOW rollout 0.537 | CNN rollout 0.600 | Elo 0.656" % done.home_won.mean())

    # ---- season Monte Carlo ----
    rng = np.random.default_rng(42)
    idx = {t: i for i, t in enumerate(TEAM_TO_ABBR.values())}
    wins0 = np.zeros(32, int)
    for g in train.itertuples():
        wins0[idx[g.Home if g.team1_won else g.Away]] += 1
    h, a = sched.Home.map(idx).to_numpy(), sched.Away.map(idx).to_numpy()
    home_wins = rng.random((args.sims, len(sched))) < main_r["p_home"]
    wins = np.tile(wins0, (args.sims, 1))
    for j in range(len(sched)):
        wins[:, h[j]] += home_wins[:, j]
        wins[:, a[j]] += ~home_wins[:, j]
    table = pd.DataFrame({"team": list(idx), "wins_after_wk2": wins0, "exp_wins": wins.mean(0), "sd": wins.std(0),
                          "p10": np.percentile(wins, 10, axis=0), "p90": np.percentile(wins, 90, axis=0)})
    table = table.sort_values("exp_wins", ascending=False).reset_index(drop=True)
    print(f"\nProjected final wins ({args.sims} simulated rollouts):")
    print(table.round(2).to_string(index=False))

    out = ROOT / "data_elo"
    out.mkdir(exist_ok=True)
    sched.assign(p_home=main_r["p_home"]).to_csv(out / "rollout_2026_sentiment_games.csv", index=False)
    table.to_csv(out / "rollout_2026_sentiment_standings.csv", index=False)
    tab.to_csv(out / "team_sentiment_ratings_2026.csv")
    print(f"\nwrote csvs to {out}")


if __name__ == "__main__":
    main()
