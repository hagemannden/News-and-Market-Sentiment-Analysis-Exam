"""
08_make_annotation_sheet.py

Create a blinded annotation sheet by pooling and shuffling excess words from
2019-2024. Save the sheet and its year key under results/tables/; keep the key
closed until labelling is complete. Stop if either output already exists.

Run from the project root: python scripts/08_make_annotation_sheet.py
"""

from pathlib import Path

import pandas as pd

YEARS = range(2019, 2025)
TOP_N_PER_YEAR = 40          # excess words per year, ranked by delta
SEED = 42

TABLES = Path("results/tables")


def main() -> None:
    for output in (
        TABLES / "annotation_blind.csv",
        TABLES / "annotation_key.csv",
    ):
        if output.exists():
            raise SystemExit(f"{output} already exists. Refusing to overwrite.")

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
