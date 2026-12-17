# 🏈 Reading the Room: NFL Team Strength from Social-Media Word Vectors

**CS 542 (Fall 2026) Final Project** · <b>Benjamin Haddad</b> · full write-up: `Haddad_Final_Report.pdf` (submitted separately)

Can the way fans talk about a team predict whether it wins? We scrape NFL posts from X and Bluesky, train word embeddings on them, treat each team's name as a vector, and ask whether those vectors, learned only from text, can pick game winners several weeks past the data they were trained on. Because none of the proposed text models use non-textual data, the experiment includes two controls (a home-team baseline and a Bayesian Elo simulation), and every method is scored the same way on the same games.

## 🧪 Experiment design

Five methods are compared in a **rollout**: train on data from preseason to week 3 of the 2026 season, then predict every later game and score the picks against real results.

| Method | Uses text? | What it does |
|---|---|---|
| Always pick home | no | Naive control |
| Bayesian Elo | no | Closed-system Elo (total fixed at 3,200, every team starts at 100) with asymmetric home/away loss rules, seeded from preseason games. Frozen and walk-forward variants. |
| Sentiment rollout | yes | Manual-feature logistic regression control: the team with the larger share of positive posts that week wins |
| CBOW rollout | yes | Per-week CBOW team vectors → win-axis features → logistic regression |
| CNN rollout | yes | Same as CBOW, but the vectors are first fine-tuned with a CNN + attention sentiment classifier |

**Corpus.** Posts for all 32 teams from X and Bluesky, Aug 29 – Sep 23 (preseason through week 3), with at least 100 posts per team per weekly window and a vocabulary of about 3,200 words. We also trained embeddings on the X-only and Bluesky-only subsets to compare sources.

## 🔎 What we did with the vectors

**1. Train time-sliced CBOW embeddings.** Posts are deduplicated and split into weekly windows (`preseason`, `week1`, `week2`). Each window gets its own 64-dimensional gensim CBOW model (`window=5`, `min_count=1`, negative sampling). Every window therefore has its own vector for each team token, which lets us ask what fans said about a team *before* a game. (`src/w2v_windows.py`)

**2. Build a "win axis".** In each window's space we average the vectors of winning words and of losing words (`loss`, `lost`, `choke`, `embarrassing`, `blowout`, `fired`, ...). The unit vector of their difference is a direction running from losing talk to winning talk. Projecting a team vector onto it gives a team-strength score `s`. (`src/predict_winners.py`)

**3. Turn two team vectors into a matchup feature.** For teams 1 and 2 with unit-normalized vectors `T₁` and `T₂` from the previous window:

```
x = [ s₁ − s₂ ,  T₁ − T₂ ]        P(team 1 wins) = σ(βᵀx)   (no intercept)
```

The features are antisymmetric, so swapping the teams flips the sign of `x`. We add every game in both orientations. This keeps the model from learning a home-team or ordering bias that isn't in the text. The pick is whichever side has the larger probability.

**4. Predict with the previous window's vectors only.** Week 1 games use the `preseason` embeddings and week 2 games use `week1`, so the model never sees post-game talk about the game it predicts. The logistic regression (L2, `C=0.1`) is trained on the 32 week 1–2 games. (`src/predict_winners.py`)

**5. Roll out the season.** There are no posts for later weeks, so team vectors stay frozen at the latest window. Every remaining game is scored with them, and 5,000 Monte Carlo season simulations give expected wins per team. (`src/rollout_2026.py`)

**6. Fine-tune the vectors with a CNN + attention classifier.** We seed an embedding layer with CBOW vectors trained on all windows combined, then fine-tune it end to end inside a CNN + multi-head-attention classifier (negative / neutral / positive). Post labels come from the RoBERTa sentiment model in the upstream scraping repo. Embeddings train at a gentler learning rate (5e-4) than the rest of the network (2e-3). The classifier is then discarded, and only the adjusted embedding matrix is kept and dropped into the same logistic regression (`--embeddings cnn`). The vectors are nudged toward separating sentiment while keeping their CBOW geometry. The sentiment task is a proxy: nothing in this step sees game outcomes. (`model/cbow_attention_cnn.py`)

## 📊 Results

Rollout picks vs. real results after the training window (out-of-sample):

| Method | Accuracy |
|---|---|
| Always pick home | 52.5% |
| Sentiment rollout (control) | 51.9% |
| CBOW rollout | 61.3% |
| Elo (frozen or updated) | 65.6% |
| **CNN rollout** | **66.2%** |

Findings:
- **Text carries signal.** Both embedding methods clearly beat the home-team baseline, and the CNN-tuned vectors beat plain CBOW by 8 games under the identical objective.
- **CNN rollout edges out Elo**, even though its vectors only saw preseason–week 3 data. The margin is about one game, so we don't claim it is significantly better. Elo's accuracy was nearly the same whether it was frozen at week 3 or updated weekly.
- **The manual-feature logistic control fails.** It reaches about 75% on its own corpus but falls to the home-team baseline on unseen games, a sign of overfitting plus features too coarse to capture textual nuance. Because the embedding methods train on the same corpus and do much better, the failure belongs to the model, not the amount of data.
- **More data helped.** The week 3 rollout was the most accurate for the embedding methods.
- **Interpretability.** An Elo rating is one readable number per team. A 64-dimensional embedding is much harder to interpret, which is why we tune it toward an objective we can measure.

**Caveats**
- The CNN's CBOW seed was trained on all windows, so its vectors have seen week 1–2 post-game text and the fit on the 32 training games is optimistic. The check on later weeks is still out-of-sample.
- Embeddings are frozen after training, so later-week predictions use stale vectors. Updating them each week would be more accurate but defeats the purpose of a long-horizon test.
- Small samples: 32 training games and about 150 test games, so differences of a few points are within noise.

## 🗂️ Repository layout

| Path | Purpose |
|---|---|
| `src/x_api.py`, `src/blue_sky.api.py`, `src/twitter_scrape.py` | Collect posts from X and Bluesky |
| `src/dedupe.py` | Deduplicate posts and assign time windows |
| `src/w2v_windows.py`, `src/w2v_combined.py` | Train per-window and combined CBOW embeddings |
| `src/predict_winners.py` | Win axis, matchup features, logistic regression |
| `src/rollout_2026.py` | Season rollout + Monte Carlo (`--embeddings cbow\|cnn`) |
| `src/rollout_sentiment.py` | Sentiment-rating (manual-feature) rollout control |
| `src/elo_*.py` | Elo baseline and simulation |
| `model/cbow_attention_cnn.py` | CNN + attention classifier that fine-tunes embeddings |
| `model/manual_feature.py` | Hand-built feature logistic regression |
| `model/windows/`, `model/*.model` | Trained embeddings |
| `data_elo/` | Rollout and Elo outputs |

## 🚀 Running it

```bash
git clone https://github.com/b3nhaddad/NFL-NLP.git
cd NFL-NLP
pip install -r requirements.txt

python src/w2v_windows.py                              # per-window CBOW
python src/elo_baseline.py                             # Elo + side-by-side accuracy table
python src/rollout_2026.py --embeddings cbow           # CBOW rollout
python model/cbow_attention_cnn.py                     # fine-tune embeddings (needs torch)
python src/rollout_2026.py --embeddings cnn            # CNN-embedding rollout
```

Scraping needs a `.env` (not committed) with your X and Bluesky credentials. The scraped post data is not in the repo, so regenerate it with the scrapers.

## 🤖 AI disclosure and credits

- Built on the scraping pipeline from [cam-cc/NFL-sentiment-analysis](https://github.com/cam-cc/NFL-sentiment-analysis) (MIT), which this repo forks, including its RoBERTa sentiment model.
- The Elo simulation builds on code I wrote without AI in February 2026 ([NFL Predictions Wild Card Round](https://github.com/b3nhaddad/NFL_Predictions_Wild_Card_Round)).
- Six Claude sessions (Sonnet 5.5, with an X MCP connection) were used to write the Python code, adapt my Elo notebook, scrape X and Bluesky, and oversee building the word vectors. The session logs are submitted with the report as `logs.zip`.

## 📝 License

MIT, see [LICENSE](LICENSE).
