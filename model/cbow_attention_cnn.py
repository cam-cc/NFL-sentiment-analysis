"""Step 2: CNN + self-attention network on the combined CBOW embeddings, trained on week-2 posts.

Embeddings: model/w2v_embeddings_combined.csv (made by src/w2v_combined.py). They only seed the embedding
layer; the layer is trainable so the vectors keep updating while the classifier trains. The csv is never modified,
the updated embeddings are saved separately to model/cbow_cnn_attn.pt.

Run (torch env):  .venv/bin/python model/cbow_attention_cnn.py
"""
import copy
import os
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMB_CSV = os.path.join(ROOT, "model", "w2v_embeddings_combined.csv")
DATA_FILES = [os.path.join(ROOT, "data_clean", f"{p}_dedup.csv") for p in ("tweets", "bluesky")]
OUT_PATH = os.path.join(ROOT, "model", "cbow_cnn_attn.pt")

SEED = 42
WINDOW = "week2"
CLASS_DICT = {"negative": 0, "neutral": 1, "positive": 2}
MAX_LEN = 48
PAD, UNK = 0, 1

URL_RE = re.compile(r"https?://\S+")
TOKEN_RE = re.compile(r"[#@]?\w+(?:'\w+)?")   # same tokenizer family as w2v.py so vocab lines up


def tokenize(text):
    return TOKEN_RE.findall(URL_RE.sub(" ", str(text).lower()))


def load_embeddings(path=EMB_CSV):
    df = pd.read_csv(path)
    words = df["word"].astype(str).tolist()
    vecs = df.drop(columns="word").to_numpy(dtype=np.float32)
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for w in words:
        vocab[w] = len(vocab)
    # pad = zeros, unk = mean vector
    matrix = np.vstack([np.zeros((1, vecs.shape[1]), np.float32), vecs.mean(0, keepdims=True), vecs])
    return vocab, torch.tensor(matrix)


def load_week(window=WINDOW):
    frames = []
    for p in DATA_FILES:
        d = pd.read_csv(p, usecols=["text", "sentiment", "window"])
        frames.append(d[d["window"] == window])
    d = pd.concat(frames, ignore_index=True).dropna()
    return d["text"].tolist(), d["sentiment"].map(CLASS_DICT).to_numpy()


def encode(texts, vocab):
    ids = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
    for i, t in enumerate(texts):
        toks = [vocab.get(w, UNK) for w in tokenize(t)][:MAX_LEN] or [UNK]   # all-pad rows break max-pool / attention
        ids[i, :len(toks)] = toks
    return torch.tensor(ids)


def stratified_split(y, frac, seed):
    rng = np.random.default_rng(seed)
    held = []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        held += list(idx[:int(round(len(idx) * frac))])
    mask = np.zeros(len(y), bool)
    mask[held] = True
    return np.where(~mask)[0], np.where(mask)[0]


class ConvBlock(nn.Module):
    """Residual 1-D convolution over the token axis."""

    def __init__(self, dim, k, dropout):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, k, padding=k // 2)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                       # x: (B, T, D)
        h = F.gelu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        return self.norm(x + self.drop(h))


class CNNAttention(nn.Module):
    def __init__(self, emb_matrix, n_classes=3, hidden=96, heads=4, dropout=0.4, emb_dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(emb_matrix.clone(), freeze=False, padding_idx=PAD)  # fine-tuned
        d = emb_matrix.shape[1]
        self.emb_drop = nn.Dropout(emb_dropout)
        self.proj = nn.Linear(d, hidden)
        self.pos = nn.Parameter(torch.zeros(1, MAX_LEN, hidden))          # learned positions
        # parallel n-gram detectors (unigram / trigram / 5-gram) on top of a deeper residual conv stack
        self.branches = nn.ModuleList([ConvBlock(hidden, k, dropout) for k in (1, 3, 5)])
        self.merge = nn.Linear(hidden * 3, hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden)
        self.pool_score = nn.Linear(hidden, 1)                             # additive attention pooling
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 2, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, ids):
        pad = ids.eq(PAD)                                                  # (B, T)
        x = self.proj(self.emb_drop(self.emb(ids))) + self.pos[:, :ids.size(1)]
        x = self.merge(torch.cat([b(x) for b in self.branches], dim=-1))
        a, _ = self.attn(x, x, x, key_padding_mask=pad, need_weights=False)
        x = self.attn_norm(x + a)
        scores = self.pool_score(x).squeeze(-1).masked_fill(pad, -1e9)
        w = scores.softmax(-1).unsqueeze(-1)
        attn_pool = (w * x).sum(1)
        max_pool = x.masked_fill(pad.unsqueeze(-1), -1e9).max(1).values
        return self.head(torch.cat([attn_pool, max_pool], dim=-1))


def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(-1)
    return (pred == y).float().mean().item(), pred


def train_model(emb, Xtr, ytr, Xdev, ydev, epochs=60, lr=2e-3, emb_lr=5e-4, batch=32, seed=SEED, verbose=True):
    torch.manual_seed(seed)
    model = CNNAttention(emb)
    opt = torch.optim.AdamW([
        {"params": model.emb.parameters(), "lr": emb_lr},                  # embeddings move more gently
        {"params": [p for n, p in model.named_parameters() if not n.startswith("emb.")], "lr": lr},
    ], weight_decay=1e-2)
    counts = torch.bincount(ytr, minlength=3).float()
    cw = (len(ytr) / (3 * counts)).sqrt()
    best, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr))
        tot = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(model(Xtr[idx]), ytr[idx], weight=cw, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        tr_acc, _ = evaluate(model, Xtr, ytr)
        dv_acc, _ = evaluate(model, Xdev, ydev)
        if dv_acc > best:                                                   # early stopping on DEV, never test
            best, best_state = dv_acc, copy.deepcopy(model.state_dict())
        if verbose and (ep % 5 == 0 or ep == 1):
            print(f"epoch {ep:3d}  loss {tot / len(ytr):.4f}  train acc {tr_acc:.3f}  dev acc {dv_acc:.3f}")
    model.load_state_dict(best_state)
    return model, best


def main():
    torch.manual_seed(SEED)
    vocab, emb = load_embeddings()
    texts, y = load_week()
    X, y = encode(texts, vocab), torch.tensor(y)
    cov = (X > UNK).sum().item() / max((X > 0).sum().item(), 1)
    print(f"{len(y)} {WINDOW} posts | vocab {len(vocab)} | embedding coverage of tokens {cov:.1%}")

    tr, te = stratified_split(y.numpy(), 0.2, SEED)                         # train / test
    sub, dev = stratified_split(y[tr].numpy(), 0.15, SEED + 1)              # dev carved from train for early stopping
    Xtr, ytr = X[tr][sub], y[tr][sub]
    Xdev, ydev = X[tr][dev], y[tr][dev]

    before = emb.clone()
    model, best_dev = train_model(emb, Xtr, ytr, Xdev, ydev)
    tr_acc, _ = evaluate(model, Xtr, ytr)
    te_acc, pred = evaluate(model, X[te], y[te])
    drift = (model.emb.weight.detach() - before).norm(dim=1).mean().item()
    print(f"\ntrain acc {tr_acc:.3f} | dev acc {best_dev:.3f} | TEST acc {te_acc:.3f} "
          f"(majority baseline {np.bincount(y[te].numpy()).max() / len(te):.3f})")
    print(f"mean embedding drift from CBOW init: {drift:.3f}")
    for name, c in CLASS_DICT.items():
        m = y[te] == c
        print(f"  {name:8s} recall {(pred[m] == c).float().mean():.3f}  (n={int(m.sum())})")

    torch.save({"state_dict": model.state_dict(), "vocab": vocab}, OUT_PATH)
    print(f"saved model + updated embeddings to {OUT_PATH}")


if __name__ == "__main__":
    main()
