from gensim.models import Word2Vec
import csv
import os
import re
import sys #these are needed to read files into the code

import nltk
from nltk.tokenize import sent_tokenize #tokenize to sentences for CBOW

#we use CBOW to train the vector embeddings from the twitter data we've scraped

def build_csv() -> None:
    for root, dirs, files in os.walk("/Users/couchroomkid/PycharmProjects/NFL-NLP/data/"):
        for filename in files:
            if filename.endswith(".txt"):
                filepath = os.path.join(root, filename)
                with open(filepath) as f:
                    text = f.read()
                    sentences = sent_tokenize(text)
                    os.write(filepath.replace(".txt","") + ".csv", sentences)
        print("Sucessfully created csv files", len(files))

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "cbow_64.model")
VECTOR_SIZE = 64

def load_sentences(data_dir: str = DATA_DIR) -> list[list[str]]:
    """Read every .csv under data_dir -> list of tokenized sentences (lists of lowercase tokens).
    Uses the 'text' column if there is one, otherwise the first column."""
    sentences = []
    if os.path.isfile(data_dir):
        walk = [(os.path.dirname(data_dir), [], [os.path.basename(data_dir)])]
    else:
        walk = os.walk(data_dir)
    for root, _, files in walk:
        for filename in files:
            if not filename.endswith(".csv"):
                continue
            with open(os.path.join(root, filename), newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            if not rows:
                continue
            col = rows[0].index("text") if "text" in rows[0] else 0
            start = 1 if "text" in rows[0] else 0  # skip header only if we recognised it
            for row in rows[start:]:
                if len(row) > col:
                    tokens = re.findall(r"[#@]?\w+(?:'\w+)?", row[col].lower())
                    if tokens:
                        sentences.append(tokens)
    return sentences

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_DIR = os.path.join(ROOT, "data_clean")

def paths(platform: str) -> tuple[str, str]:
    """(model path, embeddings csv) for 'tweets' or 'bluesky'. Tweets keep the original filenames."""
    suffix = "" if platform == "tweets" else f"_{platform}"
    return (os.path.join(ROOT, "model", f"cbow_64{suffix}.model"),
            os.path.join(ROOT, "model", f"w2v_embeddings{suffix}.csv"))

def cbow(platform: str = "tweets") -> Word2Vec:
    print(f"Building CBOW model ({platform})")
    sentences = load_sentences(os.path.join(CLEAN_DIR, f"{platform}_dedup.csv"))
    print(f"Loaded {len(sentences)} sentences")
    if not sentences:
        raise SystemExit(f"No sentences found for {platform}; run src/dedupe.py first.")

    model = Word2Vec(
        sentences=sentences,
        vector_size=VECTOR_SIZE,  # 64-dim embeddings
        window=5,                 # context words on each side
        min_count=2,              # drop words seen only once
        sg=0,                     # 0 = CBOW (1 would be skip-gram)
        workers=4,
        epochs=20,
        seed=42,
    )
    model_path, _ = paths(platform)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)
    print(f"Vocab size: {len(model.wv)} | saved to {model_path}")
    return model

def export_embeddings(model: Word2Vec, path: str) -> None:
    """One row per word: word,d0,d1,...,d63. Row order = model.wv.index_to_key (most frequent first),
    so rows[:, 1:] is a (vocab, 64) float matrix ready for torch.tensor(...)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["word"] + [f"d{i}" for i in range(model.vector_size)])
        for word in model.wv.index_to_key:
            w.writerow([word] + [f"{x:.6f}" for x in model.wv[word]])
    print(f"Wrote {len(model.wv)} x {model.vector_size} embeddings to {path}")

def main():
    for platform in ("tweets", "bluesky"):
        export_embeddings(cbow(platform), paths(platform)[1])

if __name__ == "__main__":
    main()
