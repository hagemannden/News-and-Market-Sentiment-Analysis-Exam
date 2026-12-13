"""06b_check_categories.py

Check the fetched categories: how many ids got a category, how
many are missing, and how the field sample splits into field
groups per year. This decides whether smaller fields such as
biology (q-bio) have enough abstracts per year to compare.

Run from the project root:
    python scripts/06b_check_categories.py
"""

import csv
from collections import Counter
from pathlib import Path

SAMPLE = Path("data/field/field_sample.csv")
CATEGORIES = Path("data/field/categories.csv")

PHYSICS_PREFIXES = ("physics.", "astro-ph", "cond-mat", "hep-",
                    "quant-ph", "gr-qc", "nucl-")


def field_group(category):
    if category.startswith("cs."):
        return "computer science"
    if category.startswith("math."):
        return "mathematics"
    if category.startswith(PHYSICS_PREFIXES):
        return "physics"
    if category.startswith("q-bio."):
        return "biology (q-bio)"
    if category.startswith("stat."):
        return "statistics"
    if category.startswith("econ."):
        return "economics"
    if category.startswith("eess."):
        return "electrical engineering"
    return "other"


def main():
    with SAMPLE.open(newline="", encoding="utf-8") as f:
        sample = {row["id"]: row["created"][:4]
                  for row in csv.DictReader(f)}
    with CATEGORIES.open(newline="", encoding="utf-8") as f:
        categories = {row["id"]: row["primary_category"]
                      for row in csv.DictReader(f)}

    missing = [i for i in sample if not categories.get(i)]
    print(f"Sample ids: {len(sample):,}")
    print(f"With category: {len(sample) - len(missing):,}")
    print(f"Missing category: {len(missing):,}")
    if missing:
        print("First missing:", ", ".join(missing[:10]))

    counts = Counter()
    for arxiv_id, year in sample.items():
        category = categories.get(arxiv_id, "")
        if category:
            counts[(year, field_group(category))] += 1

    years = sorted({y for y, _ in counts})
    groups = ["computer science", "mathematics", "physics",
              "biology (q-bio)", "statistics", "economics",
              "electrical engineering", "other"]
    print("\nAbstracts per field group and year:")
    print(f"{'group':<26}" + "".join(f"{y:>8}" for y in years))
    for group in groups:
        row = "".join(f"{counts[(y, group)]:>8,}" for y in years)
        print(f"{group:<26}{row}")


if __name__ == "__main__":
    main()
