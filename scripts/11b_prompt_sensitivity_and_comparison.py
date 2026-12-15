"""11b_prompt_sensitivity_and_comparison.py

Validation layer, step 3: prompt sensitivity and error comparison.

This script completes two planned checks after 09_naive_bayes.py and
11_zero_shot.py:

1. Prompt sensitivity: script 11 already tested the locked MAIN
   prompts and one VARIANT. This script adds two further label-prompt
   formulations, SHORT and STYLE, on exactly the same 100 test pairs.
   The main prompts remain the headline zero-shot result. Because the
   main and variant results have already been seen, SHORT and STYLE
   are reported as additional sensitivity checks, not as candidates
   to replace the main result if they score higher.

2. Naive Bayes vs. zero-shot: using the saved predictions from
   scripts 09 and 11, report where the two methods agree/disagree,
   where each is correct, and whether errors differ for originals vs.
   rewrites and by abstract length.

Inputs:
  data/validation/validation_pairs.csv
  results/tables/naive_bayes_predictions.csv
  results/tables/zero_shot_predictions.csv
  results/tables/zero_shot_metrics.csv

Outputs:
  results/tables/prompt_sensitivity.csv
  results/tables/nb_zero_shot_comparison.csv
  results/tables/nb_zero_shot_errors_by_length.csv
  results/tables/nb_zero_shot_merged_predictions.csv

Run from the project root:
    python scripts/11b_prompt_sensitivity_and_comparison.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

PAIRS = Path("data/validation/validation_pairs.csv")
TABLES = Path("results/tables")
SEED = 42
N_TRAIN_PAIRS = 200
MODEL = "sentence-transformers/all-MiniLM-L6-v2"

EXTRA_PROMPTS = {
    "short": [
        "Human-written scientific abstract.",
        "AI-rewritten scientific abstract.",
    ],
    "style": [
        "This abstract has the natural writing style of a human "
        "researcher.",
        "This abstract has the polished writing style of an AI "
        "language model.",
    ],
}


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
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


def paired_share(margin, n_pairs):
    return float((margin[n_pairs:] > margin[:n_pairs]).mean())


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

    # Exactly the same test pairs and order as scripts 09 and 11.
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(pairs))
    test_pairs = pairs.iloc[order[N_TRAIN_PAIRS:]].reset_index(drop=True)
    n_pairs = len(test_pairs)
    texts = (list(test_pairs["original_text"])
             + list(test_pairs["rewrite_text"]))
    y_true = np.array([0] * n_pairs + [1] * n_pairs)
    ids = list(test_pairs["id"]) + list(test_pairs["id"])

    nb = pd.read_csv(TABLES / "naive_bayes_predictions.csv")
    zs = pd.read_csv(TABLES / "zero_shot_predictions.csv")
    zs_metrics = pd.read_csv(TABLES / "zero_shot_metrics.csv")
    assert len(nb) == len(zs) == 2 * n_pairs
    assert list(nb["id"].astype(str)) == [str(x) for x in ids]
    assert list(zs["id"].astype(str)) == [str(x) for x in ids]
    assert (nb["y_true"].to_numpy() == y_true).all()
    assert (zs["y_true"].to_numpy() == y_true).all()

    print(f"Test pairs: {n_pairs} ({2 * n_pairs} texts)")

    # ---- 1. Two additional prompt formulations ----
    print(f"Loading {MODEL} ...")
    embedder = SentenceTransformer(MODEL)
    text_emb = embedder.encode(texts, normalize_embeddings=True,
                               show_progress_bar=False)

    sensitivity_rows = []
    extra_predictions = {}
    for _, row in zs_metrics.iterrows():
        name = str(row["model"]).replace("zero_shot_", "")
        sensitivity_rows.append({
            "prompt_set": name,
            "accuracy": row["accuracy"],
            "precision": row["precision"],
            "recall": row["recall"],
            "f1": row["f1"],
            "false_positive_rate": row["false_positive_rate"],
            "tp": int(row["tp"]), "fp": int(row["fp"]),
            "tn": int(row["tn"]), "fn": int(row["fn"]),
            "paired_margin_share": row["paired_margin_share"],
            "prompt_original": row["prompt_original"],
            "prompt_rewrite": row["prompt_rewrite"],
            "role": "headline" if name == "main" else "sensitivity",
        })

    for name, prompts in EXTRA_PROMPTS.items():
        prompt_emb = embedder.encode(prompts, normalize_embeddings=True,
                                     show_progress_bar=False)
        sims = text_emb @ prompt_emb.T
        y_pred = sims.argmax(axis=1)
        margin = sims[:, 1] - sims[:, 0]
        m = metrics(y_true, y_pred)
        extra_predictions[name] = y_pred
        sensitivity_rows.append({
            "prompt_set": name,
            **m,
            "paired_margin_share": paired_share(margin, n_pairs),
            "prompt_original": prompts[0],
            "prompt_rewrite": prompts[1],
            "role": "sensitivity",
        })

    sensitivity = pd.DataFrame(sensitivity_rows)
    order_map = {"main": 0, "variant": 1, "short": 2, "style": 3}
    sensitivity["sort"] = sensitivity["prompt_set"].map(order_map)
    sensitivity = sensitivity.sort_values("sort").drop(columns="sort")

    print("\nPrompt sensitivity (main remains the headline result):")
    for _, row in sensitivity.iterrows():
        print(f"  {row['prompt_set']:8s} accuracy {row['accuracy']:.3f}  "
              f"FPR {row['false_positive_rate']:.3f}  "
              f"recall {row['recall']:.3f}  "
              f"paired {row['paired_margin_share']:.1%}")
    print("  Accuracy range across prompt sets: "
          f"{sensitivity['accuracy'].min():.3f}-"
          f"{sensitivity['accuracy'].max():.3f}")
    print("  False-positive-rate range: "
          f"{sensitivity['false_positive_rate'].min():.3f}-"
          f"{sensitivity['false_positive_rate'].max():.3f}")

    # ---- 2. Naive Bayes vs. zero-shot main prompts ----
    nb_pred = nb["y_pred"].to_numpy()
    zs_pred = zs["y_pred_main"].to_numpy()
    nb_correct = nb_pred == y_true
    zs_correct = zs_pred == y_true

    comparison = pd.DataFrame([
        {"category": "both_correct",
         "n_texts": int((nb_correct & zs_correct).sum())},
        {"category": "naive_bayes_only_correct",
         "n_texts": int((nb_correct & ~zs_correct).sum())},
        {"category": "zero_shot_only_correct",
         "n_texts": int((~nb_correct & zs_correct).sum())},
        {"category": "both_wrong",
         "n_texts": int((~nb_correct & ~zs_correct).sum())},
        {"category": "same_prediction",
         "n_texts": int((nb_pred == zs_pred).sum())},
        {"category": "different_prediction",
         "n_texts": int((nb_pred != zs_pred).sum())},
    ])
    comparison["share"] = comparison["n_texts"] / len(y_true)

    # Cohen's kappa for agreement between the two classifiers.
    p_observed = float((nb_pred == zs_pred).mean())
    p_nb_1 = float(nb_pred.mean())
    p_zs_1 = float(zs_pred.mean())
    p_expected = p_nb_1 * p_zs_1 + (1 - p_nb_1) * (1 - p_zs_1)
    kappa = ((p_observed - p_expected) / (1 - p_expected)
             if p_expected < 1 else np.nan)

    print("\nNaive Bayes vs. zero-shot (main prompts):")
    for _, row in comparison.iterrows():
        print(f"  {row['category']:28s} {int(row['n_texts']):3d} "
              f"({row['share']:.1%})")
    print(f"  Cohen's kappa for agreement: {kappa:.3f}")

    for label, mask in [("originals", y_true == 0),
                        ("rewrites", y_true == 1)]:
        print(f"  {label}: NB correct {nb_correct[mask].mean():.1%}, "
              f"zero-shot correct {zs_correct[mask].mean():.1%}, "
              f"same prediction "
              f"{(nb_pred[mask] == zs_pred[mask]).mean():.1%}")

    word_counts = np.array([len(str(t).split()) for t in texts])
    merged = pd.DataFrame({
        "id": ids,
        "y_true": y_true,
        "text_type": np.where(y_true == 0, "original", "rewrite"),
        "word_count": word_counts,
        "naive_bayes_pred": nb_pred,
        "zero_shot_main_pred": zs_pred,
        "zero_shot_variant_pred": zs["y_pred_variant"].to_numpy(),
        "zero_shot_short_pred": extra_predictions["short"],
        "zero_shot_style_pred": extra_predictions["style"],
        "naive_bayes_correct": nb_correct,
        "zero_shot_main_correct": zs_correct,
    })
    merged["length_bin"] = pd.cut(
        merged["word_count"], bins=[0, 150, 200, np.inf],
        labels=["<=150 words", "151-200 words", ">200 words"])

    by_length = (merged.groupby(["length_bin", "text_type"], observed=True)
                 .agg(n_texts=("id", "size"),
                      naive_bayes_accuracy=(
                          "naive_bayes_correct", "mean"),
                      zero_shot_accuracy=(
                          "zero_shot_main_correct", "mean"))
                 .reset_index())

    print("\nAccuracy by text type and length:")
    for _, row in by_length.iterrows():
        print(f"  {row['text_type']:8s} {row['length_bin']:14s} "
              f"n={int(row['n_texts']):3d}  "
              f"NB {row['naive_bayes_accuracy']:.3f}  "
              f"zero-shot {row['zero_shot_accuracy']:.3f}")

    disagree = merged.loc[merged["naive_bayes_pred"]
                          != merged["zero_shot_main_pred"]]
    print("\nFirst disagreement examples (id, true label, NB, zero-shot):")
    for _, row in disagree.head(10).iterrows():
        print(f"  {row['id']}  {row['text_type']:8s}  "
              f"NB={int(row['naive_bayes_pred'])}  "
              f"zero-shot={int(row['zero_shot_main_pred'])}")

    TABLES.mkdir(parents=True, exist_ok=True)
    sensitivity.to_csv(TABLES / "prompt_sensitivity.csv", index=False)
    comparison.to_csv(TABLES / "nb_zero_shot_comparison.csv", index=False)
    by_length.to_csv(TABLES / "nb_zero_shot_errors_by_length.csv",
                     index=False)
    merged.to_csv(TABLES / "nb_zero_shot_merged_predictions.csv",
                  index=False)
    print(f"\nSaved tables to {TABLES}/prompt_sensitivity.csv and "
          f"{TABLES}/nb_zero_shot_*.csv")


if __name__ == "__main__":
    main()
