"""15_distilbert.py

Optional supervised transformer comparison for the DS821 project.

Question: can fine-tuned DistilBERT distinguish an original
January-July 2021 arXiv abstract (label 0) from its LLM rewrite
(label 1) better than Naive Bayes and zero-shot embeddings?

Course link: fine-tuning distilbert/distilbert-base-uncased with
AutoTokenizer, AutoModelForSequenceClassification and AdamW
(lr=3e-5, 2 epochs) follows Coding Challenge 3 in Lecture 3.
The maximum sequence length is raised from the course example's
64 tokens to 256 because abstracts are longer than review
sentences. Batch size is 8 to be safer on a laptop CPU.

Design, locked before running:
  - Input: data/validation/validation_pairs.csv (300 pairs).
  - Same split by pair and seed as Naive Bayes and zero-shot:
    200 training pairs (400 texts), 100 test pairs (200 texts).
  - Both texts from a pair always stay in the same split.
  - Model: distilbert/distilbert-base-uncased, num_labels=2.
  - AdamW, learning rate 3e-5, 2 epochs, batch size 8,
    max_length=256, seed 42.
  - No tuning on the test set. If the result is poor, report it;
    do not change epochs/learning rate to chase a better score.

Metrics: accuracy with 95% pair-bootstrap interval, precision,
recall, F1, false-positive rate, confusion matrix, and a paired
check of whether each rewrite receives a higher predicted rewrite
probability than its own original.

Outputs:
  results/tables/distilbert_metrics.csv
  results/tables/distilbert_predictions.csv

Install once if needed:
    pip install torch transformers

Run from the project root:
    python scripts/15_distilbert.py

The first run downloads the model. Training may take several
minutes on CPU and is much faster on GPU if one is available.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PAIRS = Path("data/validation/validation_pairs.csv")
TABLES = Path("results/tables")
MODEL_NAME = "distilbert/distilbert-base-uncased"
SEED = 42
N_TRAIN_PAIRS = 200
EPOCHS = 2
BATCH_SIZE = 8
MAX_LENGTH = 256
LEARNING_RATE = 3e-5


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
        "accuracy": float((y_true == y_pred).mean()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    TABLES.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(PAIRS)
    assert pairs[["original_text", "rewrite_text"]].notna().all().all()
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(pairs))
    train_pairs = pairs.iloc[order[:N_TRAIN_PAIRS]].reset_index(drop=True)
    test_pairs = pairs.iloc[order[N_TRAIN_PAIRS:]].reset_index(drop=True)
    print(f"Training pairs: {len(train_pairs)} "
          f"({2 * len(train_pairs)} texts)")
    print(f"Test pairs: {len(test_pairs)} "
          f"({2 * len(test_pairs)} texts, same as Naive Bayes/zero-shot)")

    train_texts = (list(train_pairs["original_text"])
                   + list(train_pairs["rewrite_text"]))
    train_labels = np.array([0] * len(train_pairs)
                            + [1] * len(train_pairs))
    test_texts = (list(test_pairs["original_text"])
                  + list(test_pairs["rewrite_text"]))
    y_test = np.array([0] * len(test_pairs) + [1] * len(test_pairs))
    test_ids = list(test_pairs["id"]) + list(test_pairs["id"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Loading {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    labels = torch.tensor(train_labels)

    for epoch in range(EPOCHS):
        model.train()
        permutation = torch.randperm(len(labels))
        total_loss = 0.0
        n_batches = 0
        for start in range(0, len(permutation), BATCH_SIZE):
            batch_idx = permutation[start:start + BATCH_SIZE].tolist()
            batch = tokenizer(
                [train_texts[j] for j in batch_idx],
                padding=True, truncation=True, max_length=MAX_LENGTH,
                return_tensors="pt").to(device)
            loss = model(
                **batch, labels=labels[batch_idx].to(device)).loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            n_batches += 1
        print(f"Epoch {epoch + 1}/{EPOCHS}: "
              f"mean training loss {total_loss / n_batches:.4f}")

    @torch.no_grad()
    def predict_probabilities(texts):
        model.eval()
        probabilities = []
        for start in range(0, len(texts), 16):
            batch = tokenizer(
                texts[start:start + 16], padding=True, truncation=True,
                max_length=MAX_LENGTH, return_tensors="pt").to(device)
            logits = model(**batch).logits
            probabilities.append(
                torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        return np.concatenate(probabilities)

    rewrite_probability = predict_probabilities(test_texts)
    y_pred = (rewrite_probability >= 0.5).astype(int)
    result = metrics(y_test, y_pred)

    correct = (y_pred == y_test).reshape(2, len(test_pairs)).T
    boot_rng = np.random.default_rng(SEED)
    boot_accuracy = []
    for _ in range(2000):
        idx = boot_rng.integers(0, len(test_pairs), len(test_pairs))
        boot_accuracy.append(correct[idx].mean())
    ci_low, ci_high = np.percentile(boot_accuracy, [2.5, 97.5])

    probability_original = rewrite_probability[:len(test_pairs)]
    probability_rewrite = rewrite_probability[len(test_pairs):]
    paired_share = float(
        (probability_rewrite > probability_original).mean())

    print("\nFine-tuned DistilBERT, test set:")
    print(f"  accuracy {result['accuracy']:.3f} "
          f"(95% pair-bootstrap CI {ci_low:.3f}-{ci_high:.3f})")
    print(f"  precision {result['precision']:.3f}, "
          f"recall {result['recall']:.3f}, F1 {result['f1']:.3f}")
    print(f"  false-positive rate "
          f"{result['false_positive_rate']:.3f} "
          f"({result['fp']} of {result['fp'] + result['tn']} originals "
          "called rewrites)")
    print(f"  confusion: TP={result['tp']} FP={result['fp']} "
          f"TN={result['tn']} FN={result['fn']}")
    print(f"  paired check: rewrite probability higher than its own "
          f"original in {paired_share:.1%} of pairs")
    print("\nCompare on the same test set:")
    print("  Naive Bayes accuracy 0.505, FPR 0.420")
    print("  Zero-shot accuracy 0.495, FPR 0.760")

    metrics_row = {
        "model": "distilbert_fine_tuned",
        "base_model": MODEL_NAME,
        "n_train_pairs": len(train_pairs),
        "n_test_pairs": len(test_pairs),
        "n_test_texts": len(y_test),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        **result,
        "accuracy_ci_low": float(ci_low),
        "accuracy_ci_high": float(ci_high),
        "paired_rewrite_probability_higher_share": paired_share,
    }
    pd.DataFrame([metrics_row]).to_csv(
        TABLES / "distilbert_metrics.csv", index=False)
    pd.DataFrame({
        "id": test_ids,
        "y_true": y_test,
        "y_pred": y_pred,
        "rewrite_probability": rewrite_probability,
        "correct": y_pred == y_test,
    }).to_csv(TABLES / "distilbert_predictions.csv", index=False)
    print(f"\nSaved {TABLES / 'distilbert_metrics.csv'} and "
          f"{TABLES / 'distilbert_predictions.csv'}")


if __name__ == "__main__":
    main()
