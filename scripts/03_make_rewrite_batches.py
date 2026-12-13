"""03_make_rewrite_batches.py

Split data/validation/validation_originals.csv into 15 batch files of 20
abstracts each, ready to paste into Gemini one batch at a time.

Each batch file contains a fixed instruction frame plus Sara's locked
rewrite prompt, followed by the abstracts, each preceded by its ID.
Paste the whole file content into Gemini, then save Gemini's raw reply,
unedited, as data/validation/rewrites_raw/batch_XX.txt with the same
number.

Run from the project root, after 02_sample_validation.py:
    python scripts/03_make_rewrite_batches.py
"""

import csv
from pathlib import Path

IN = Path("data/validation/validation_originals.csv")
OUT_DIR = Path("data/validation/batches")
BATCH_SIZE = 20

FRAME = """You will rewrite {n} scientific abstracts, one by one. For each abstract, apply this instruction: Rewrite the following scientific abstract in clear academic English. Keep all technical content, results, numbers and technical terms. Make sure to keep about the same length. Do not add new claims or references. Return only the rewritten abstract.

Return the rewrites in the same order, each preceded by its ID on its own line in the format ### ID: <id>. Do not add any other text.
"""


def main():
    with IN.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"Read {len(rows)} originals from {IN}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_batches = 0
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        n_batches += 1
        path = OUT_DIR / f"batch_{n_batches:02d}.txt"
        if path.exists():
            raise SystemExit(f"{path} already exists. Refusing to overwrite.")
        parts = [FRAME.format(n=len(batch))]
        for row in batch:
            parts.append(f"\n### ID: {row['id']}\n{row['text'].strip()}\n")
        path.write_text("\n".join(parts), encoding="utf-8")
        print(f"Wrote {path} ({len(batch)} abstracts)")

    print(f"\n{n_batches} batch files in {OUT_DIR}")
    print("Paste each file into Gemini and save the raw reply as "
          "data/validation/rewrites_raw/batch_XX.txt")


if __name__ == "__main__":
    main()
