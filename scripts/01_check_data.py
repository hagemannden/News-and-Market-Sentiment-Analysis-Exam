"""01_check_data.py

First check of common-pile/arxiv_abstracts_filtered.

Streams the full dataset once (nothing is downloaded to disk as raw data)
and reports:
  - the fields in each row, with one example row
  - total number of abstracts
  - min/max of the `created` field
  - number of abstracts per year-month
  - rows with missing or implausible dates (before 2007 or after 2024)

Saves the monthly counts to results/tables/monthly_counts.csv so the
numbers can be reused in the paper's Data section.

Run from the project root:
    python scripts/01_check_data.py
"""

import csv
from collections import Counter
from datetime import date, datetime
from pathlib import Path

from datasets import load_dataset

DATASET = "common-pile/arxiv_abstracts_filtered"
OUT = Path("results/tables/monthly_counts.csv")


def as_date(value):
    """Return a datetime.date from a datetime, date or ISO string, else None."""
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
    ds = load_dataset(DATASET, split="train", streaming=True)

    counts = Counter()          # (year, month) -> n abstracts
    n_total = 0
    n_missing_date = 0
    n_implausible = 0           # created before 2007 or after 2024
    implausible_examples = []
    min_date = None
    max_date = None
    first_row = None

    for row in ds:
        if first_row is None:
            first_row = row
        n_total += 1
        if n_total % 250_000 == 0:
            print(f"  ... {n_total:,} rows streamed")

        created = as_date(row.get("created"))
        if created is None:
            n_missing_date += 1
            continue
        if created.year < 2007 or created.year > 2024:
            n_implausible += 1
            if len(implausible_examples) < 5:
                implausible_examples.append((row.get("id"), str(created)))

        counts[(created.year, created.month)] += 1
        if min_date is None or created < min_date:
            min_date = created
        if max_date is None or created > max_date:
            max_date = created

    print("\n=== Fields in one row ===")
    for key, value in first_row.items():
        preview = str(value).replace("\n", " ")[:120]
        print(f"{key}: {preview}")

    print("\n=== Summary ===")
    print(f"Total abstracts streamed : {n_total:,}")
    print(f"Missing/unparseable date : {n_missing_date:,}")
    print(f"Implausible dates        : {n_implausible:,} "
          f"(before 2007 or after 2024)")
    for ex in implausible_examples:
        print(f"    example: id={ex[0]} created={ex[1]}")
    print(f"Min created              : {min_date}")
    print(f"Max created              : {max_date}")

    print("\n=== Abstracts per month, 2019 onwards ===")
    for (year, month) in sorted(counts):
        if year >= 2019:
            print(f"{year}-{month:02d}: {counts[(year, month)]:,}")

    print("\n=== Check: does 2024 end in August? ===")
    months_2024 = sorted(m for (y, m) in counts if y == 2024)
    print(f"Months present in 2024: {months_2024}")
    print(f"Last created date overall: {max_date}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["year", "month", "n_abstracts"])
        for (year, month) in sorted(counts):
            writer.writerow([year, month, counts[(year, month)]])
    print(f"\nMonthly counts saved to {OUT}")


if __name__ == "__main__":
    main()
