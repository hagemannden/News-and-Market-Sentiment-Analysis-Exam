"""
11_zero_shot.py

Evaluate zero-shot MiniLM embeddings on the same held-out pairs as the Naive
Bayes baseline. Report main and variant prompt results.

Requires sentence-transformers. Run from the project root:
python scripts/11_zero_shot.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

PAIRS = Path("data/validation/validation_pairs.csv")
OUT_DIR = Path("results/tables")
SEED = 42
N_TRAIN_PAIRS = 200  # same split as 09_naive_bayes.py
MODEL = "sentence-transformers/all-MiniLM-L6-v2"

PROMPTS = {
    "main": [
        "This scientific abstract was written by a human "
        "researcher without help from an AI language model.",
        "This scientific abstract was rewritten or polished by "
        "an AI language model.",
    ],
    "variant": [
        "An original scientific abstract written by its authors.",
        "A scientific abstract rewritten by a large language model.",
    ],
}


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
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise SystemExit(
            "sentence-transformers is not installed. Run:\n"
            "    pip install sentence-transformers\n"
            "then run this script again.")

    pairs = pd.read_csv(PAIRS)
    assert len(pairs) == 300, f"Expected 300 pairs, got {len(pairs)}"
    assert pairs[["original_text", "rewrite_text"]].notna().all().all()

    # Identical split to 09_naive_bayes.py: same seed, same order.
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(pairs))
    test_pairs = pairs.iloc[order[N_TRAIN_PAIRS:]].reset_index(drop=True)
    print(f"Test pairs: {len(test_pairs)} "
          f"({2 * len(test_pairs)} texts, same as Naive Bayes)")

    texts = (list(test_pairs["original_text"])
             + list(test_pairs["rewrite_text"]))
    y_test = np.array([0] * len(test_pairs) + [1] * len(test_pairs))
    test_ids = list(test_pairs["id"]) + list(test_pairs["id"])

    print(f"Loading {MODEL} (first run downloads the model) ...")
    embedder = SentenceTransformer(MODEL)
    text_emb = embedder.encode(texts, normalize_embeddings=True,
                               show_progress_bar=False)

    rows = []
    predictions = {"id": test_ids, "y_true": y_test}
    for name, prompts in PROMPTS.items():
        prompt_emb = embedder.encode(prompts, normalize_embeddings=True,
                                     show_progress_bar=False)
        sims = text_emb @ prompt_emb.T  # cosine similarities
        y_pred = sims.argmax(axis=1)
        m = metrics(y_test, y_pred)

        # Bootstrap accuracy over test pairs (both texts of a pair
        # are resampled together), as in 09_naive_bayes.py.
        correct = (y_pred == y_test).reshape(2, len(test_pairs)).T
        boot = []
        for _ in range(2000):
            idx = rng.integers(0, len(test_pairs), len(test_pairs))
            boot.append(correct[idx].mean())
        ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

        # Paired check: rewrite margin vs. its own original's margin.
        margin = sims[:, 1] - sims[:, 0]
        margin_original = margin[:len(test_pairs)]
        margin_rewrite = margin[len(test_pairs):]
        paired_share = float((margin_rewrite > margin_original).mean())

        print(f"\nZero-shot, {name} prompts")
        print(f"  0: {prompts[0]}")
        print(f"  1: {prompts[1]}")
        print(f"  accuracy   {m['accuracy']:.3f}  "
              f"(95% bootstrap CI {ci_low:.3f}-{ci_high:.3f}, by pair)")
        print(f"  precision  {m['precision']:.3f}   "
              f"recall {m['recall']:.3f}   F1 {m['f1']:.3f}")
        print(f"  false-positive rate {m['false_positive_rate']:.3f} "
              f"({m['fp']} of {m['fp'] + m['tn']} originals "
              f"called rewrites)")
        print(f"  confusion: TP={m['tp']} FP={m['fp']} "
              f"TN={m['tn']} FN={m['fn']}")
        print(f"  paired check: rewrite margin higher than its own "
              f"original in {paired_share:.1%} of pairs")

        rows.append({
            "model": f"zero_shot_{name}", **m,
            "accuracy_ci_low": ci_low, "accuracy_ci_high": ci_high,
            "paired_margin_share": paired_share,
            "n_test_texts": len(y_test),
            "prompt_original": prompts[0],
            "prompt_rewrite": prompts[1],
        })
        predictions[f"y_pred_{name}"] = y_pred
        predictions[f"margin_{name}"] = margin

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "zero_shot_metrics.csv",
                              index=False)
    pd.DataFrame(predictions).to_csv(
        OUT_DIR / "zero_shot_predictions.csv", index=False)
    print(f"\nSaved tables to {OUT_DIR}/zero_shot_*.csv")
    print("Reminder: 'main' is the headline result. Report the "
          "variant as a robustness check, whichever scores higher.")


if __name__ == "__main__":
    main()
