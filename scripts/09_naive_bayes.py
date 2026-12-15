"""09_naive_bayes.py

Validation layer, step 1: Naive Bayes baseline.

Question: can a simple word-based classifier tell an original
January-July 2021 arXiv abstract (label 0) from its LLM rewrite
(label 1), when it has never seen that abstract before?

Design (locked before looking at test results):
  - Input: data/validation/validation_pairs.csv from
    04_parse_rewrites.py (300 pairs: original_text, rewrite_text).
  - Split by PAIR, seed 42: 200 pairs for training, 100 pairs
    for testing. The original and rewrite of the same abstract
    are always on the same side, so the classifier cannot
    memorise an abstract's topic in training and recognise it
    in testing.
  - Bernoulli Naive Bayes on binary word occurrence (a word
    counts once per abstract, as in the excess-vocabulary
    layer). Lowercase a-z words of at least 2 letters; numbers
    and formulas are excluded, as in 05_corpus_counts.py.
    Stopwords are KEPT: style words are exactly the signal.
    Vocabulary is built from the training texts only, words
    occurring in at least 2 training texts.
  - Laplace smoothing alpha = 1.
  - A length-only baseline is reported next to it: predict
    "rewrite" when the text is longer than a threshold chosen
    on the training pairs. Because the final rewrites were
    length-matched (median ratio 1.01), this should be near
    chance; if Naive Bayes only matched it, length would be
    the whole story.
  - Metrics on the 200 test texts: accuracy, precision,
    recall, F1, false-positive rate and the confusion matrix.
    Accuracy also gets a 95% bootstrap interval that resamples
    test PAIRS (not single texts), seed 42, 2000 resamples.
  - The words with the largest log-odds difference between
    classes are saved, so the report can show WHAT the
    classifier uses (style words vs content words).

Only numpy and pandas are used, so no new package is needed.

Outputs:
  results/tables/naive_bayes_metrics.csv
  results/tables/naive_bayes_predictions.csv
  results/tables/naive_bayes_top_words.csv

Run from the project root:
    python scripts/09_naive_bayes.py
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

PAIRS = Path("data/validation/validation_pairs.csv")
OUT_DIR = Path("results/tables")
SEED = 42
N_TRAIN_PAIRS = 200
ALPHA = 1.0
MIN_DF = 2
TOKEN = re.compile(r"[a-z]{2,}")


def tokenise(text):
    return set(TOKEN.findall(str(text).lower()))


def build_matrix(texts, vocab_index):
    """Binary occurrence matrix: 1 if the word is in the abstract."""
    X = np.zeros((len(texts), len(vocab_index)), dtype=np.float64)
    for i, text in enumerate(texts):
        for word in tokenise(text):
            j = vocab_index.get(word)
            if j is not None:
                X[i, j] = 1.0
    return X


def fit_bernoulli_nb(X, y, alpha=ALPHA):
    """Return log P(word present | class) and log P(absent | class)."""
    log_p_present, log_p_absent, log_prior = [], [], []
    for cls in (0, 1):
        X_cls = X[y == cls]
        p = (X_cls.sum(axis=0) + alpha) / (len(X_cls) + 2 * alpha)
        log_p_present.append(np.log(p))
        log_p_absent.append(np.log(1 - p))
        log_prior.append(np.log(len(X_cls) / len(X)))
    return (np.array(log_p_present), np.array(log_p_absent),
            np.array(log_prior))


def predict_bernoulli_nb(X, log_p_present, log_p_absent, log_prior):
    scores = (X @ log_p_present.T + (1 - X) @ log_p_absent.T
              + log_prior)
    return scores.argmax(axis=1)


def metrics(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def main():
    pairs = pd.read_csv(PAIRS)
    assert len(pairs) == 300, f"Expected 300 pairs, got {len(pairs)}"
    assert pairs[["original_text", "rewrite_text"]].notna().all().all()

    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(pairs))
    train_pairs = pairs.iloc[order[:N_TRAIN_PAIRS]].reset_index(drop=True)
    test_pairs = pairs.iloc[order[N_TRAIN_PAIRS:]].reset_index(drop=True)
    assert not set(train_pairs["id"]) & set(test_pairs["id"])

    def long_form(df):
        texts = list(df["original_text"]) + list(df["rewrite_text"])
        y = np.array([0] * len(df) + [1] * len(df))
        ids = list(df["id"]) + list(df["id"])
        return texts, y, ids

    train_texts, y_train, _ = long_form(train_pairs)
    test_texts, y_test, test_ids = long_form(test_pairs)

    # Vocabulary from training texts only.
    doc_freq = {}
    for text in train_texts:
        for word in tokenise(text):
            doc_freq[word] = doc_freq.get(word, 0) + 1
    vocab = sorted(w for w, c in doc_freq.items() if c >= MIN_DF)
    vocab_index = {w: i for i, w in enumerate(vocab)}
    print(f"Training pairs: {len(train_pairs)} ({len(train_texts)} texts)")
    print(f"Test pairs:     {len(test_pairs)} ({len(test_texts)} texts)")
    print(f"Vocabulary (train only, min {MIN_DF} texts): {len(vocab)} words")

    X_train = build_matrix(train_texts, vocab_index)
    X_test = build_matrix(test_texts, vocab_index)

    log_present, log_absent, log_prior = fit_bernoulli_nb(X_train, y_train)
    y_pred = predict_bernoulli_nb(X_test, log_present, log_absent, log_prior)
    nb = metrics(y_test, y_pred)

    # Bootstrap accuracy over test pairs: each resample draws
    # 100 pairs with replacement and scores both their texts.
    correct = (y_pred == y_test).reshape(2, len(test_pairs)).T  # pair x 2
    boot = []
    for _ in range(2000):
        idx = rng.integers(0, len(test_pairs), len(test_pairs))
        boot.append(correct[idx].mean())
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

    # Length-only baseline: threshold chosen on training texts.
    train_lengths = np.array([len(str(t).split()) for t in train_texts])
    test_lengths = np.array([len(str(t).split()) for t in test_texts])
    candidates = np.unique(train_lengths)
    best_threshold, best_acc = None, -1
    for threshold in candidates:
        acc = ((train_lengths > threshold).astype(int) == y_train).mean()
        if acc > best_acc:
            best_threshold, best_acc = threshold, acc
    length_pred = (test_lengths > best_threshold).astype(int)
    length_m = metrics(y_test, length_pred)

    print("\nNaive Bayes on the 200 test texts")
    print(f"  accuracy   {nb['accuracy']:.3f}  "
          f"(95% bootstrap CI {ci_low:.3f}-{ci_high:.3f}, by pair)")
    print(f"  precision  {nb['precision']:.3f}   recall {nb['recall']:.3f}"
          f"   F1 {nb['f1']:.3f}")
    print(f"  false-positive rate {nb['false_positive_rate']:.3f} "
          f"({nb['fp']} of {nb['fp'] + nb['tn']} originals called rewrites)")
    print(f"  confusion: TP={nb['tp']} FP={nb['fp']} "
          f"TN={nb['tn']} FN={nb['fn']}")
    print(f"\nLength-only baseline (threshold {best_threshold} words, "
          f"chosen on training data)")
    print(f"  accuracy   {length_m['accuracy']:.3f}")

    # Words the classifier leans on most, each direction.
    log_odds = ((log_present[1] - log_absent[1])
                - (log_present[0] - log_absent[0]))
    top = pd.DataFrame({"word": vocab, "log_odds_rewrite_vs_original": log_odds})
    top_words = pd.concat([
        top.nlargest(25, "log_odds_rewrite_vs_original")
           .assign(direction="rewrite"),
        top.nsmallest(25, "log_odds_rewrite_vs_original")
           .assign(direction="original"),
    ])
    print("\nStrongest rewrite words:",
          ", ".join(top.nlargest(10, "log_odds_rewrite_vs_original")["word"]))
    print("Strongest original words:",
          ", ".join(top.nsmallest(10, "log_odds_rewrite_vs_original")["word"]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"model": "bernoulli_naive_bayes", **nb,
         "accuracy_ci_low": ci_low, "accuracy_ci_high": ci_high,
         "n_test_texts": len(y_test), "vocab_size": len(vocab)},
        {"model": "length_only", **length_m,
         "accuracy_ci_low": np.nan, "accuracy_ci_high": np.nan,
         "n_test_texts": len(y_test), "vocab_size": np.nan},
    ]).to_csv(OUT_DIR / "naive_bayes_metrics.csv", index=False)
    pd.DataFrame({
        "id": test_ids, "y_true": y_test, "y_pred": y_pred,
        "n_words": test_lengths,
    }).to_csv(OUT_DIR / "naive_bayes_predictions.csv", index=False)
    top_words.to_csv(OUT_DIR / "naive_bayes_top_words.csv", index=False)
    print(f"\nSaved tables to {OUT_DIR}/naive_bayes_*.csv")


if __name__ == "__main__":
    main()
