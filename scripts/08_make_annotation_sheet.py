"""
08_make_annotation_sheet.py

Build a BLIND style/content annotation sheet from the excess-vocabulary
tables produced by 07_zipf_excess.py.

Why blind and pooled across years?
- Kobak et al. annotated excess words blind to year.
- If only the 2024 words are labelled, knowing the year can push
  borderline words towards "style". Pooling 2019-2024, shuffling, and
  hiding year/delta makes the placebo comparison fair: the same rules
  are applied to every year, and a word that appears in several years
  gets one consistent label.

Input (from script 07):
    results/tables/excess_2019.csv ... excess_2024.csv
    columns: word, p, q, delta, r, excess

Output:
    results/tables/annotation_blind.csv   <- fill in label/uncertain/note
    results/tables/annotation_key.csv     <- do NOT open until labelling is done

Labels to type in annotation_blind.csv:
    style     = way of writing/framing; could occur in almost any topic
    content   = names a topic, method, object, model, dataset, event
    uncertain = genuinely borderline; excluded from the marker set,
                but kept so the share of uncertain words can be reported

Run from the repository root:
    python scripts/08_make_annotation_sheet.py
"""

from pathlib import Path

import pandas as pd

YEARS = range(2019, 2025)
TOP_N_PER_YEAR = 40          # excess words per year, ranked by delta
SEED = 42

TABLES = Path("results/tables")


def main() -> None:
    frames = []
    for year in YEARS:
        path = TABLES / f"excess_{year}.csv"
        # keep_default_na=False: "nan" is a real token in the abstracts,
        # not a missing value (the bug that stopped script 07).
        df = pd.read_csv(path, keep_default_na=False)
        df["excess"] = df["excess"].astype(str).str.lower().isin(["true", "1"])
        top = (
            df[df["excess"]]
            .sort_values("delta", ascending=False)
            .head(TOP_N_PER_YEAR)
            .copy()
        )
        top["year"] = year
        frames.append(top)
        print(f"{year}: {len(top)} excess words in pool")

    pool = pd.concat(frames, ignore_index=True)

    # Key: one row per word-year, kept hidden until labelling is finished.
    key = pool[["word", "year", "p", "q", "delta", "r"]].sort_values(
        ["year", "delta"], ascending=[True, False]
    )
    key.to_csv(TABLES / "annotation_key.csv", index=False)

    # Blind sheet: each unique word once, shuffled, no year or delta shown.
    words = pool[["word"]].drop_duplicates()
    words = words.sample(frac=1, random_state=SEED).reset_index(drop=True)
    words["label"] = ""       # style / content / uncertain
    words["uncertain"] = ""   # optional: x if you hesitated
    words["note"] = ""        # optional: one short reason for borderline words
    words.to_csv(TABLES / "annotation_blind.csv", index=False)

    print(f"\nUnique words to label: {len(words)}")
    print(f"Blind sheet: {TABLES / 'annotation_blind.csv'}")
    print(f"Key (open only afterwards): {TABLES / 'annotation_key.csv'}")


if __name__ == "__main__":
    main()
