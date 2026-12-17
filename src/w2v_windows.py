"""Train one CBOW model per time window (preseason / week1 / week2) on X + Bluesky posts combined.

Your pasted script needs 'embeddings trained on that week's tweets', so the single all-windows model
(w2v_combined.py) can't be used for prediction: it has seen the post-game tweets. These are exported as csvs
(word,d0..d63) to model/windows/emb_<window>.csv so the predictor doesn't need gensim.

Needs gensim:  .venv-w2v/bin/python src/w2v_windows.py
"""
import os
import re

import pandas as pd
from gensim.models import Word2Vec

from w2v import CLEAN_DIR, ROOT, VECTOR_SIZE, export_embeddings

OUT_DIR = os.path.join(ROOT, "model", "windows")
URL_RE = re.compile(r"https?://\S+")
TOKEN_RE = re.compile(r"\w+(?:'\w+)?")      # '#bears' and 'bears' become the same token so team names line up


def tokenize(text):
    return TOKEN_RE.findall(URL_RE.sub(" ", str(text).lower()))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.concat([pd.read_csv(os.path.join(CLEAN_DIR, f"{p}_dedup.csv"), usecols=["text", "window"])
                    for p in ("tweets", "bluesky")], ignore_index=True)
    for window in ("preseason", "week1", "week2"):
        sents = [t for t in (tokenize(x) for x in df.loc[df.window == window, "text"]) if t]
        model = Word2Vec(sentences=sents, vector_size=VECTOR_SIZE, window=5, min_count=1, sg=0,
                         workers=1, epochs=60, seed=42)
        print(f"{window}: {len(sents)} posts, vocab {len(model.wv)}")
        export_embeddings(model, os.path.join(OUT_DIR, f"emb_{window}.csv"))


if __name__ == "__main__":
    main()
