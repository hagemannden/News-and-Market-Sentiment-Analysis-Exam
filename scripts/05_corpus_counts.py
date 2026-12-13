"""05_corpus_counts.py

Stream the arXiv abstracts dataset ONCE and do two jobs:

1. Corpus layer: count words for January-July of each year
   2016-2024 (main analysis 2019-2024; 2016-2018 only for
   placebo calibration). Same seven months every year because
   the dataset ends 8 August 2024.
   Per word and year we store:
     doc_count   = abstracts containing the word at least once
                   (binary occurrence, as in Kobak et al.)
     total_count = total occurrences (for the Zipf check)
   Tokenisation: lowercase, letter sequences a-z only, so
   numbers and formulas are excluded.

2. Field layer: draw the field sample in the same pass —
   reservoir sample of 10,000 abstracts per year, January-July
   2021-2024, seed 42. Categories are fetched afterwards by
   06_fetch_categories.py.

Outputs:
  results/tables/corpus_summary.csv
  results/tables/word_counts.csv.gz
  data/field/field_sample.csv   (id, created, text)

Run from the project root:
    python scripts/05_corpus_counts.py
"""

import csv
import gzip
import random
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from datasets import load_dataset

YEARS = range(2016, 2025)
FIELD_YEARS = range(2021, 2025)
FIELD_N = 10_000
MONTHS = range(1, 8)  # January-July
TOKEN = re.compile(r"[a-z]+")

SUMMARY_OUT = Path("results/tables/corpus_summary.csv")
COUNTS_OUT = Path("results/tables/word_counts.csv.gz")
FIELD_OUT = Path("data/field/field_sample.csv")


def parse_created(value):
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def main():
    if FIELD_OUT.exists():
        raise SystemExit(f"{FIELD_OUT} already exists; "
                         "move it aside before rerunning.")
    random.seed(42)
    doc_counts = {y: Counter() for y in YEARS}
    total_counts = {y: Counter() for y in YEARS}
    n_abstracts = Counter()
    n_tokens = Counter()
    reservoirs = {y: [] for y in FIELD_YEARS}
    field_seen = Counter()

    ds = load_dataset("common-pile/arxiv_abstracts_filtered",
                      split="train", streaming=True)

    seen = 0
    for row in ds:
        seen += 1
        if seen % 250_000 == 0:
            print(f"... {seen:,} rows streamed "
                  f"({seen / 2_504_679:.0%} of dataset)", flush=True)
        created = parse_created(row["created"])
        year, month = created.year, created.month
        if year not in doc_counts or month not in MONTHS:
            continue
        tokens = TOKEN.findall(row["text"].lower())
        n_abstracts[year] += 1
        n_tokens[year] += len(tokens)
        total_counts[year].update(tokens)
        doc_counts[year].update(set(tokens))

        if year in reservoirs:
            field_seen[year] += 1
            item = (row["id"], created.date().isoformat(), row["text"])
            reservoir = reservoirs[year]
            if len(reservoir) < FIELD_N:
                reservoir.append(item)
            else:
                j = random.randint(0, field_seen[year] - 1)
                if j < FIELD_N:
                    reservoir[j] = item

    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["year", "n_abstracts", "n_tokens", "n_types"])
        for year in YEARS:
            writer.writerow([year, n_abstracts[year], n_tokens[year],
                             len(total_counts[year])])
            print(f"{year}: {n_abstracts[year]:,} abstracts, "
                  f"{n_tokens[year]:,} tokens, "
                  f"{len(total_counts[year]):,} types")

    with gzip.open(COUNTS_OUT, "wt", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["year", "word", "doc_count", "total_count"])
        for year in YEARS:
            for word, doc_count in doc_counts[year].items():
                writer.writerow([year, word, doc_count,
                                 total_counts[year][word]])

    FIELD_OUT.parent.mkdir(parents=True, exist_ok=True)
    with FIELD_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "created", "text"])
        for year in FIELD_YEARS:
            for item in reservoirs[year]:
                writer.writerow(item)
            print(f"Field sample {year}: {len(reservoirs[year]):,} "
                  f"of {field_seen[year]:,} eligible")

    print(f"\nSaved {SUMMARY_OUT}, {COUNTS_OUT} and {FIELD_OUT}")


if __name__ == "__main__":
    main()
