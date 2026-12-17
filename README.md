# 🏈 Reading the Room: NFL Team Strength from Social-Media Word Vectors

**NLP 542 Final Project** · <b>Benjamin Haddad</b>

Can the way fans talk about a team predict whether it wins? We train word embeddings on NFL posts from X and Bluesky, treat each team's name as a vector, and ask whether those vectors, learned only from text, can pick game winners. We compare against an Elo baseline and test whether fine-tuning the embeddings with a CNN improves them.

> Built on the data-collection pipeline from [cam-cc/NFL-sentiment-analysis](https://github.com/cam-cc/NFL-sentiment-analysis) (MIT). The embedding, prediction and rollout work is new.

## 🔎 What we did with the vectors

**1. Train time-sliced CBOW embeddings.** Posts are deduplicated and split into three windows: `preseason`, `week1` and `week2` (posts written after that stretch of games). Each window gets its own 64-dimensional gensim CBOW model (`window=5`, `min_count=1`, `epochs=60`, negative sampling). Every window therefore has its own vector for each team token, which lets us ask what fans said about a team *before* a game. (`src/w2v_windows.py`)

**2. Build a "win axis".** In each window's space we average the vectors of winning words and of losing words (`loss`, `lost`, `choke`, `embarrassing`, `blowout`, `fired`, ...). The unit vector of their difference is a direction running from losing talk to winning talk. Projecting a team vector onto it measures how winning-like the conversation about that team is. (`src/predict_winners.py`)

**3. Turn two team vectors into a matchup feature.** For teams A and B with unit-normalized vectors `a` and `b`, the features are:

```
x = [ a·axis − b·axis ,  a − b ]
```

The features are antisymmetric, so swapping the teams flips the sign of `x`. We add every game in both orientations and fit with no intercept. This keeps the model from learning a home-team or ordering bias that isn't in the text.

**4. Predict with the previous window's vectors only.** Week 1 games use the `preseason` embeddings and week 2 games use `week1`, so the model never sees post-game talk about the game it predicts. A logistic regression (L2, `C=0.1`, no intercept) is trained on the 32 week 1–2 games.

**5. Roll out the season.** There are no posts for later weeks, so team vectors stay frozen at the `week2` window. Every remaining game is scored with them, and 5,000 Monte Carlo season simulations give expected wins per team. Rollout picks are checked against real results as they appear in the nflverse schedule. (`src/rollout_2026.py`)

**6. Fine-tune the vectors with a CNN + attention classifier.** We seed an embedding layer with CBOW vectors trained on all windows combined, then fine-tune it end to end inside a CNN + multi-head-attention sentiment classifier (negative / neutral / positive, trained on week-2 posts, embedding learning rate 5e-4 vs 2e-3 for the rest of the network). The classifier is discarded afterwards. Only the adjusted embedding matrix is kept and dropped into the same logistic regression as step 4 (`--embeddings cnn`). The vectors are therefore nudged toward separating sentiment while keeping their CBOW geometry. (`model/cbow_attention_cnn.py`)

**7. Add sentiment-rating and Elo comparisons.** `src/rollout_sentiment.py` rates teams from classified post sentiment instead of vectors. `src/elo_baseline.py` and `src/elo_sim.py` give a non-text benchmark.

## 📊 Results

Rollout picks vs. real weeks 3+ results (out-of-sample):

| Method | Pick accuracy (160 games, weeks 3–13) |
|---|---|
| Always pick home | 0.525 |
| Sentiment-rating rollout | 0.456 |
| CBOW win-axis rollout | 0.613 |
| Elo baseline | 0.656 |
| CNN fine-tuned embeddings | 0.662 |

Takeaways:
- Fine-tuning the vectors with the CNN improved on plain CBOW (0.613 → 0.662) and landed level with Elo, which uses no text. The gap to Elo is one game out of 160, so we can't claim it is better.
- The CNN rollout agrees with frozen Elo on 81% of games vs. 62% for CBOW, so fine-tuning pulls the text vectors toward the same team-strength signal Elo captures.
- The sample is small (32 training games, 160 test games), so differences of a few points are within noise.
- **Leakage caveat:** the CNN's CBOW seed was trained on all windows, so its vectors have seen week 1–2 post-game text. The fit on the 32 training games is therefore optimistic. The check against weeks 3+ is still out-of-sample.

## 🗂️ Repository layout

| Path | Purpose |
|---|---|
| `src/x_api.py`, `src/blue_sky.api.py`, `src/twitter_scrape.py` | Collect posts from X and Bluesky |
| `src/dedupe.py` | Deduplicate posts and assign time windows |
| `src/w2v_windows.py`, `src/w2v_combined.py` | Train per-window and combined CBOW embeddings |
| `src/predict_winners.py` | Win axis, matchup features, logistic regression |
| `src/rollout_2026.py` | Season rollout + Monte Carlo (`--embeddings cbow\|cnn`) |
| `src/rollout_sentiment.py` | Sentiment-rating rollout |
| `src/elo_*.py` | Elo baseline and simulation |
| `model/cbow_attention_cnn.py` | CNN + attention classifier that fine-tunes embeddings |
| `model/windows/`, `model/*.model` | Trained embeddings |
| `data_elo/` | Rollout and Elo outputs |

## 🚀 Running it

```bash
git clone https://github.com/b3nhaddad/NFL-NLP.git
cd NFL-NLP
pip install -r requirements.txt

python src/w2v_windows.py                              # per-window CBOW
python src/rollout_2026.py --embeddings cbow           # CBOW rollout
python model/cbow_attention_cnn.py                     # fine-tune embeddings (needs torch)
python src/rollout_2026.py --embeddings cnn            # CNN-embedding rollout
```

Scraping needs a `.env` (not committed) with your X and Bluesky credentials. The scraped post data is not in the repo, so regenerate it with the scrapers.

## ⚠️ Limitations

- Only 32 labeled games for training, with a short time horizon.
- Team vectors are frozen after week 2, so the rollout can't react to later news.
- Social-media sentiment reflects who is posting (fan bases skew toward their own teams).

## 📝 License

MIT, see [LICENSE](LICENSE).
