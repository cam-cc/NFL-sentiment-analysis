"""Step 1: coalesce the X and Bluesky text into ONE CBOW embedding space.

Separately trained word2vec runs live in unrelated coordinate systems, so averaging the two existing
embedding csvs would be meaningless. Instead we train a single CBOW model on both corpora together
(same hyperparameters as w2v.py). The existing cbow_64*.model / w2v_embeddings*.csv files are NOT touched.

Needs gensim (.venv-w2v):  .venv-w2v/bin/python src/w2v_combined.py
Outputs: model/cbow_64_combined.model, model/w2v_embeddings_combined.csv
"""
import os

from gensim.models import Word2Vec

from w2v import CLEAN_DIR, ROOT, VECTOR_SIZE, export_embeddings, load_sentences

MODEL_PATH = os.path.join(ROOT, "model", "cbow_64_combined.model")
CSV_PATH = os.path.join(ROOT, "model", "w2v_embeddings_combined.csv")


def main():
    sentences = []
    for platform in ("tweets", "bluesky"):
        s = load_sentences(os.path.join(CLEAN_DIR, f"{platform}_dedup.csv"))
        print(f"{platform}: {len(s)} posts")
        sentences += s
    model = Word2Vec(sentences=sentences, vector_size=VECTOR_SIZE, window=5, min_count=2,
                     sg=0, workers=4, epochs=40, seed=42)   # more epochs: the combined corpus is still tiny
    model.save(MODEL_PATH)
    print(f"Combined vocab: {len(model.wv)} words -> {MODEL_PATH}")
    export_embeddings(model, CSV_PATH)


if __name__ == "__main__":
    main()
