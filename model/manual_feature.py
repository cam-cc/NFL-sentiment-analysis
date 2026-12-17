"""Hand-built feature logistic regression for NFL tweet / Bluesky sentiment.

Labels are the RoBERTa sentiment (negative / neutral / positive) stored in
data_clean/{tweets,bluesky}_dedup.csv.  Features are hand-picked words and
phrases that showed up in those posts, fed to a multinomial (softmax) logistic
regression written in numpy.

Run:  python model/manual_feature.py
"""
import os
import re
from collections import defaultdict
from math import ceil

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILES = [
    os.path.join(ROOT, "data_clean", "tweets_dedup.csv"),
    os.path.join(ROOT, "data_clean", "bluesky_dedup.csv"),
]
WEIGHTS_PATH = os.path.join(ROOT, "model", "manual_feature_weights.npz")

SEED = 42
CLASS_DICT = {"negative": 0, "neutral": 1, "positive": 2}
CLASS_NAMES = {v: k for k, v in CLASS_DICT.items()}

# --------------------------------------------------------------------------
# Hand-picked lexicons (words / phrases pulled from the tweets and bluesky posts)
# --------------------------------------------------------------------------

# fans reacting happily
pos_words = [
    'great', 'good', 'love', 'loved', 'best', 'happy', 'strong', 'fun', 'excited', 'excitement',
    'historic', 'ready', 'win', 'wins', 'won', 'winning', 'champions', 'champion', 'mvp',
    'incredible', 'fantastic', 'amazing', 'awesome', 'perfect', 'dominant', 'dominate', 'elite',
    'impressive', 'beautiful', 'proud', 'thank', 'thanks', 'welcome', 'blessed', 'huge', 'clutch',
    'legend', 'goat', 'better', 'improved', 'bounce', 'finally', 'wow', 'lfg', 'goated', 'electric',
    'special', 'breakout', 'unstoppable', 'underrated', 'hype', 'praise', 'congrats', 'victory',
]

# complaints, anger, injuries (injury news reads negative to RoBERTa)
neg_words = [
    'hate', 'worst', 'terrible', 'awful', 'trash', 'garbage', 'horrible', 'bad', 'sucks', 'suck',
    'fuck', 'fucking', 'shit', 'ass', 'damn', 'pathetic', 'embarrassing', 'embarrassed', 'disaster',
    'lost', 'lose', 'loss', 'losing', 'losses', 'blowout', 'struggle', 'struggles', 'struggling',
    'disappointing', 'disappointed', 'overrated', 'boring', 'bored', 'sad', 'angry', 'mad', 'tired',
    'fire', 'fired', 'bust', 'clown', 'clowns', 'joke', 'wtf', 'ugh', 'yikes', 'miss', 'missed',
    'missing', 'dropped', 'fumble', 'fumbled', 'interception', 'penalty', 'penalties', 'vandalized',
    'cut', 'benched', 'worse', 'sorry', 'mistake', 'mistakes', 'wrong', 'crazy', 'insane', 'toxic',
]

injury_words = [
    'injury', 'injured', 'injuries', 'ankle', 'hamstring', 'knee', 'surgery', 'ruled', 'out',
    'concussion', 'acl', 'torn', 'questionable', 'doubtful', 'ir', 'sidelined', 'hurt', 'shoulder',
]

# betting / schedule / stat-line / news-wire language -> almost always neutral
neutral_words = [
    'picks', 'pick', 'predictions', 'prediction', 'odds', 'parlay', 'betting', 'bet', 'bets',
    'spread', 'ml', 'moneyline', 'dk', 'mgm', 'sportsbetting', 'sportsbook', 'props', 'prop',
    'preview', 'recap', 'highlights', 'stream', 'watch', 'live', 'vs', 'versus', 'kickoff',
    'schedule', 'lineup', 'lineups', 'inactives', 'depth', 'chart', 'roster', 'fantasy',
    'yards', 'yds', 'tds', 'touchdowns', 'rushing', 'receiving', 'passing', 'targets', 'tackles',
    'sacks', 'carries', 'snaps', 'cbs', 'espn', 'nfl', 'sept', 'pm', 'est', 'et', 'tonight',
    'rankings', 'ranked', 'power', 'week', 'standings', 'update', 'report', 'reports', 'per',
    'according', 'sources', 'expected', 'announced', 'signed', 'signs', 'trade', 'traded',
    'waiver', 'waivers', 'start', 'sit', 'projection', 'projections', 'dfs', 'draftkings',
    'fanduel', 'cover', 'over', 'under', 'ats',
]

# sequences encode short phrases (order matters)
pos_word_sequences = [
    ['let', "'s", 'go'], ["let's", 'go'], ['lets', 'go'], ['so', 'good'], ['looking', 'good'],
    ['looks', 'good'], ['looking', 'great'], ['love', 'this'], ['love', 'to', 'see'],
    ['great', 'job'], ['great', 'game'], ['good', 'luck'], ['happy', 'birthday'], ['go', 'bears'],
    ['go', 'cowboys'], ['go', 'niners'], ['go', 'birds'], ['keep', 'pounding'], ['keeppounding'],
    ['best', 'in'], ['bounce', 'back'], ['no', '1'], ['number', 'one'], ['hall', 'of', 'fame'],
    ['super', 'bowl'], ['big', 'win'], ['big', 'time'], ['cant', 'wait'], ["can't", 'wait'],
    ['so', 'excited'], ['i', 'love'], ['we', 'win'], ['we', 'won'], ['w'],
]
neg_word_sequences = [
    ['this', 'team', 'sucks'], ['so', 'bad'], ['fuck', 'this'], ['fuck', 'the'], ['the', 'worst'],
    ['hate', 'this'], ['i', 'hate'], ['out', 'for', 'the', 'season'], ['season', 'ending'],
    ['ruled', 'out'], ['will', 'miss'], ['to', 'miss'], ['go', 'to', 'hell'], ['what', 'a', 'joke'],
    ['are', 'you', 'kidding'], ['cant', 'believe'], ["can't", 'believe'], ['did', 'not'],
    ["didn't"], ["don't"], ["can't"], ["won't"], ['not', 'good'], ['not', 'great'],
    ['no', 'one', 'cares'], ['fire', 'the'], ['should', 'be', 'fired'], ['so', 'tired'],
    ['injury', 'update'], ['placed', 'on', 'ir'], ['on', 'injured', 'reserve'],
]
neutral_word_sequences = [
    ['vs'], ['vs.'], ['week', '1'], ['week', '2'], ['week', '3'], ['game', 'preview'],
    ['best', 'bets'], ['player', 'props'], ['how', 'to', 'watch'], ['prediction', 'and', 'odds'],
    ['depth', 'chart'], ['starting', 'lineup'], ['on', 'sunday'], ['on', 'monday'], ['at', 'pm'],
    ['according', 'to'], ['per', 'source'], ['stats', 'and'], ['final', 'score'], ['game', 'thread'],
    ['injury', 'report'], ['game', 'day'], ['gameday'], ['kickoff', 'time'], ['tv', 'channel'],
]

NEGATORS = {'not', 'no', "n't", 'never', "don't", "can't", "won't", "didn't", "isn't", "wasn't", 'cant', 'dont'}

POS_EMOJI = set('🔥💪👏🙌😍🥳🎉😁😄😊🤩❤💙💛🏆👑🤘😎🙏💯✅👍🐻🦅')
NEG_EMOJI = set('😡🤬😭😢😤🤮💀🤡👎😩😫😞😒🙄🤦💔🤕🚑')

URL_RE = re.compile(r'https?://\S+|\b\w+\.(?:com|co|net|org|io)\S*')
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?]|[^\w\s]")

# --------------------------------------------------------------------------
# Feature helpers (same idea as the original assignment)
# --------------------------------------------------------------------------


def co_occurrence(content: list, sequences: list) -> int:
    """Counts how many times each hand-picked word sequence appears (order matters)."""
    count = 0
    for sequence in sequences:
        n = len(sequence)
        for i in range(len(content) - n + 1):
            if content[i:i + n] == sequence:
                count += 1
    return count


def count_emotion(content: list, words) -> int:
    """Counts tokens in `content` that belong to the lexicon `words`."""
    words = set(words)
    return sum(1 for w in content if w in words)


def binary_feature(content: list, word: str) -> int:
    return 1 if word in content else 0


def negated_count(content: list, words, window: int = 3) -> int:
    """Counts lexicon words that follow a negator within `window` tokens ('not good')."""
    words = set(words)
    hits = 0
    for i, w in enumerate(content):
        if w in words and any(t in NEGATORS for t in content[max(0, i - window):i]):
            hits += 1
    return hits


def tokenize(text: str) -> list:
    text = URL_RE.sub(' ', str(text).lower())
    text = text.replace('’', "'")
    return TOKEN_RE.findall(text)


def count_chars(text: str, chars) -> int:
    return sum(1 for ch in str(text) if ch in chars)


# individual word indicators: each lexicon word gets its own weight
INDICATOR_WORDS = sorted(set(pos_words + neg_words + injury_words + neutral_words))


def featurize(text: str) -> np.ndarray:
    """Turns one post into a feature vector (the bias is added by the model)."""
    raw = str(text)
    tokens = tokenize(raw)
    token_set = set(tokens)
    n = max(len(tokens), 1)

    pos_n = count_emotion(tokens, pos_words)
    neg_n = count_emotion(tokens, neg_words)
    inj_n = count_emotion(tokens, injury_words)
    neu_n = count_emotion(tokens, neutral_words)
    neg_pos = negated_count(tokens, pos_words)
    neg_neg = negated_count(tokens, neg_words)
    letters = [c for c in raw if c.isalpha()]
    caps = sum(c.isupper() for c in letters) / max(len(letters), 1)

    dense = [
        np.log1p(len(tokens)),
        pos_n, neg_n, inj_n, neu_n,
        pos_n - neg_n,                                   # net polarity
        pos_n - neg_pos + neg_neg,                       # polarity after negation flips
        neg_n - neg_neg + neg_pos,
        pos_n / n, neg_n / n, neu_n / n,
        co_occurrence(tokens, pos_word_sequences),
        co_occurrence(tokens, neg_word_sequences),
        co_occurrence(tokens, neutral_word_sequences),
        raw.count('!'), raw.count('?'),
        binary_feature(tokens, '!'),
        binary_feature(tokens, '?'),
        caps,
        sum(ch.isdigit() for ch in raw) / max(len(raw), 1),   # stat lines are number heavy
        raw.count('#'), raw.count('@'),
        binary_feature(tokens, 'vs'),
        count_chars(raw, POS_EMOJI), count_chars(raw, NEG_EMOJI),
        1 if (pos_n == 0 and neg_n == 0 and inj_n == 0) else 0,   # nothing emotional at all
        1 if pos_n > neg_n else 0,
        1 if neg_n + inj_n > pos_n else 0,
        1 if re.search(r'\b\d+\s*-\s*\d+\b', raw) else 0,         # scores like 59-37
    ]
    indicators = [1.0 if w in token_set else 0.0 for w in INDICATOR_WORDS]
    return np.array(dense + indicators, dtype=np.float64)


N_FEATURES = len(featurize("placeholder"))

# --------------------------------------------------------------------------
# Multinomial logistic regression
# --------------------------------------------------------------------------


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)  # stability instead of clipping
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class LogisticRegression():

    def __init__(self, n_features=N_FEATURES, n_classes=len(CLASS_DICT)):
        self.class_dict = CLASS_DICT
        self.n_features = n_features
        self.n_classes = n_classes
        self.theta = np.zeros((n_features + 1, n_classes))   # weights (+ bias row)
        self.mean = np.zeros(n_features)
        self.std = np.ones(n_features)

    def load_data(self, csv_paths=DATA_FILES):
        """Reads the cleaned twitter + bluesky csvs. Returns texts, labels, platform."""
        frames = []
        for path in csv_paths:
            df = pd.read_csv(path, usecols=['text', 'sentiment'])
            df['platform'] = 'bluesky' if 'bluesky' in os.path.basename(path) else 'twitter'
            frames.append(df)
        df = pd.concat(frames, ignore_index=True).dropna(subset=['text', 'sentiment'])
        df = df[df['sentiment'].isin(self.class_dict)]
        y = df['sentiment'].map(self.class_dict).to_numpy()
        return df['text'].tolist(), y, df['platform'].to_numpy()

    def featurize(self, text):
        return featurize(text)

    def _design(self, X, fit_scaler=False):
        if fit_scaler:
            self.mean = X.mean(axis=0)
            self.std = X.std(axis=0)
            self.std[self.std < 1e-8] = 1.0
        Xs = (X - self.mean) / self.std
        return np.hstack([Xs, np.ones((len(Xs), 1))])      # dummy bias feature

    def train(self, X, y, batch_size=64, n_epochs=300, eta=0.05, l2=1e-2, class_weight=True, verbose=True):
        X = self._design(np.asarray(X, dtype=np.float64), fit_scaler=True)
        Y = np.eye(self.n_classes)[y]
        counts = np.bincount(y, minlength=self.n_classes)
        # reweight rare classes (positive is only ~16% of posts)
        cw = (len(y) / (self.n_classes * np.maximum(counts, 1))) if class_weight else np.ones(self.n_classes)
        cw = cw ** 0.5   # soften, full balancing hurts overall accuracy
        rng = np.random.default_rng(SEED)
        n_minibatches = ceil(len(y) / batch_size)
        for epoch in range(n_epochs):
            order = rng.permutation(len(y))
            loss = 0.0
            for i in range(n_minibatches):
                idx = order[i * batch_size:(i + 1) * batch_size]
                xb, yb = X[idx], Y[idx]
                w = cw[y[idx]][:, None]
                y_hat = np.clip(softmax(xb @ self.theta), 1e-10, 1.0)
                loss += -(w[:, 0] * (yb * np.log(y_hat)).sum(axis=1)).sum()
                gradient = xb.T @ (w * (y_hat - yb)) / len(idx)
                reg = l2 * self.theta
                reg[-1] = 0                                  # don't regularize the bias
                self.theta -= eta * (gradient + reg)
            if verbose and ((epoch + 1) % 50 == 0 or epoch == 0):
                print(f"Epoch {epoch + 1}/{n_epochs}  avg train loss: {loss / len(y):.4f}")

    def predict_proba(self, X):
        return softmax(self._design(np.asarray(X, dtype=np.float64)) @ self.theta)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def test(self, X, y):
        """Returns {i: {'correct': label, 'predicted': label}} like the original assignment."""
        preds = self.predict(X)
        results = defaultdict(dict)
        for i, (c, p) in enumerate(zip(y, preds)):
            results[i]['correct'] = int(c)
            results[i]['predicted'] = int(p)
        return results

    def evaluate(self, results):
        """Precision / recall / F1 for each class."""
        for name, val in self.class_dict.items():
            TP = FP = FN = 0
            for r in results.values():
                correct, predicted = r['correct'], r['predicted']
                if correct == val and predicted == val:
                    TP += 1
                elif correct != val and predicted == val:
                    FP += 1
                elif correct == val and predicted != val:
                    FN += 1
            precision = TP / (TP + FP) if TP + FP else 0.0
            recall = TP / (TP + FN) if TP + FN else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            print(f"\n For class : {name} \n Precision: {precision:.3f} \n Recall: {recall:.3f} \n F1: {f1:.3f}")

    def accuracy(self, results) -> float:
        if not results:
            return 0.0
        return sum(r['correct'] == r['predicted'] for r in results.values()) / len(results)

    def save(self, path=WEIGHTS_PATH):
        np.savez(path, theta=self.theta, mean=self.mean, std=self.std,
                 classes=np.array([CLASS_NAMES[i] for i in range(self.n_classes)]),
                 indicator_words=np.array(INDICATOR_WORDS))
        print(f"Saved weights to {path}")

    def load(self, path=WEIGHTS_PATH):
        d = np.load(path)
        self.theta, self.mean, self.std = d['theta'], d['mean'], d['std']


def split_indices(y, test_size=0.2, seed=SEED):
    """Stratified train/test split (keeps class ratios the same in both sets)."""
    rng = np.random.default_rng(seed)
    test_idx = []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        test_idx.extend(idx[:int(round(len(idx) * test_size))])
    test_mask = np.zeros(len(y), dtype=bool)
    test_mask[test_idx] = True
    return np.where(~test_mask)[0], np.where(test_mask)[0]


def experiment_suite(X_train, y_train, X_dev, y_dev) -> dict:
    """Small grid search over hyperparameters on a dev split (never the test set)."""
    best = {'acc': -1.0}
    for eta in (0.01, 0.05, 0.1):
        for l2 in (1e-3, 1e-2, 5e-2, 1e-1):
            for batch in (32, 128):
                lr = LogisticRegression()
                lr.train(X_train, y_train, batch_size=batch, n_epochs=150, eta=eta, l2=l2, verbose=False)
                acc = lr.accuracy(lr.test(X_dev, y_dev))
                if acc > best['acc']:
                    best = {'acc': acc, 'eta': eta, 'l2': l2, 'batch_size': batch}
                    print(f"Best so far: {best}")
    return best


if __name__ == "__main__":
    regressor = LogisticRegression()
    # load the twitter + bluesky tweets
    texts, y, platform = regressor.load_data()
    X = np.array([regressor.featurize(t) for t in texts])
    print(f"{len(texts)} posts, {X.shape[1]} features, class balance: "
          f"{ {CLASS_NAMES[c]: round(float((y == c).mean()), 3) for c in range(3)} }")

    # train / test split (stratified); carve a dev set out of train for tuning
    train_idx, test_idx = split_indices(y, test_size=0.2)
    sub_train, dev = split_indices(y[train_idx], test_size=0.2, seed=SEED + 1)
    best = experiment_suite(X[train_idx][sub_train], y[train_idx][sub_train],
                            X[train_idx][dev], y[train_idx][dev])

    # then train the regressor on the full train split with the best hyperparameters
    regressor = LogisticRegression()
    regressor.train(X[train_idx], y[train_idx], batch_size=best['batch_size'], n_epochs=300,
                    eta=best['eta'], l2=best['l2'])

    results = regressor.test(X[test_idx], y[test_idx])
    regressor.evaluate(results)
    majority = np.bincount(y[test_idx]).max() / len(test_idx)
    print(f"\nTest accuracy: {regressor.accuracy(results):.3f}  (majority-class baseline: {majority:.3f})")
    for p in ('twitter', 'bluesky'):
        m = platform[test_idx] == p
        r = regressor.test(X[test_idx][m], y[test_idx][m])
        print(f"  {p}: {regressor.accuracy(r):.3f} on {m.sum()} posts")

    # and finally save the model weights
    regressor.save()
