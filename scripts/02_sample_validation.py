"""02_sample_validation.py

Draw the validation originals: a random sample of 300 abstracts submitted
January-July 2021 (before ChatGPT, so certainly human-written), restricted
to 100-300 words so they resemble typical abstracts.

Uses reservoir sampling over a streamed pass through the dataset, so every
eligible abstract has the same chance of being selected and the full
dataset is never stored locally. Fixed seed (42) makes the sample
reproducible.

Saves id, created, n_words and text to
data/validation/validation_originals.csv. This file is raw data for the
validation layer: do not edit it by hand.

Run from the project root:
    python scripts/02_sample_validation.py
"""

import csv
import random
import statistics
from datetime import date, datetime
from pathlib import Path

from datasets import load_dataset

DATASET = "common-pile/arxiv_abstracts_filtered"
N = 300
SEED = 42
YEAR = 2021
MAX_MONTH = 7
MIN_WORDS = 100
MAX_WORDS = 300
OUT = Path("data/validation/validation_originals.csv")


def as_date(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value).date()
        except ValueError:
            return None
    return None


def main():
    if OUT.exists():
        raise SystemExit(
            f"{OUT} already exists. Refusing to overwrite the raw sample. "
            "Move it aside first if you really want to redraw."
        )

    random.seed(SEED)
    ds = load_dataset(DATASET, split="train", streaming=True)

    reservoir = []
    seen = 0
    streamed = 0

    for row in ds:
        streamed += 1
        if streamed % 250_000 == 0:
            print(f"  ... {streamed:,} rows streamed")
        created = as_date(row.get("created"))
        if created is None or created.year != YEAR or created.month > MAX_MONTH:
            continue
        text = (row.get("text") or "").strip()
        n_words = len(text.split())
        if not (MIN_WORDS <= n_words <= MAX_WORDS):
            continue

        seen += 1
        item = {
            "id": row.get("id"),
            "created": str(created),
            "n_words": n_words,
            "text": text,
        }
        if len(reservoir) < N:
            reservoir.append(item)
        else:
            j = random.randint(0, seen - 1)
            if j < N:
                reservoir[j] = item

    print(f"Eligible abstracts (Jan-Jul {YEAR}, {MIN_WORDS}-{MAX_WORDS} words): {seen:,}")
    print(f"Sample drawn: {len(reservoir)} (seed={SEED})")

    lengths = [item["n_words"] for item in reservoir]
    print(
        f"Word count in sample: min={min(lengths)}, "
        f"median={statistics.median(lengths):.0f}, "
        f"mean={statistics.mean(lengths):.0f}, max={max(lengths)}"
    )
    months = sorted({item["created"][:7] for item in reservoir})
    print(f"Months represented: {months}")
    print("\nFirst sampled abstract:")
    print(f"  id={reservoir[0]['id']} created={reservoir[0]['created']} "
          f"n_words={reservoir[0]['n_words']}")
    print(f"  {reservoir[0]['text'][:300]}...")

    try:
        OUT.parent.mkdir(parents=True, exist_ok=True)
    except FileExistsError:
        if not OUT.parent.is_dir():
            raise
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "created", "n_words", "text"])
        writer.writeheader()
        writer.writerows(reservoir)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()