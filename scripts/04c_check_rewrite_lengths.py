"""04b_check_rewrite_lengths.py

Quick length check for one raw rewrite file, e.g. the v2 test batch.
Parses "ID: <arxiv-id>" markers wherever they occur, matches to the
originals, and prints the length ratio per abstract plus summary.

Usage from the project root:
    python scripts/04b_check_rewrite_lengths.py data/validation/rewrites_raw_v2/batch_01.txt
"""

import csv
import re
import statistics
import sys
from pathlib import Path

ORIGINALS = Path("data/validation/validation_originals.csv")
ID_PATTERN = re.compile(r"ID:\s*(\d{4}\.\d{4,5})")


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    path = Path(sys.argv[1])

    with ORIGINALS.open(newline="", encoding="utf-8") as f:
        originals = {row["id"]: row["text"] for row in csv.DictReader(f)}

    text = path.read_text(encoding="utf-8")
    parts = ID_PATTERN.split(text)
    ratios = []
    for i in range(1, len(parts), 2):
        arxiv_id = parts[i]
        rewrite = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if arxiv_id not in originals:
            print(f"{arxiv_id}: UNKNOWN ID")
            continue
        n_orig = len(originals[arxiv_id].split())
        n_rew = len(rewrite.split())
        ratio = n_rew / n_orig
        ratios.append(ratio)
        flag = "" if 0.9 <= ratio <= 1.1 else "  <-- outside 90-110%"
        print(f"{arxiv_id}: original {n_orig} words, "
              f"rewrite {n_rew} words, ratio {ratio:.2f}{flag}")

    if ratios:
        inside = sum(1 for r in ratios if 0.9 <= r <= 1.1)
        print(f"\n{len(ratios)} rewrites, median ratio "
              f"{statistics.median(ratios):.2f}, mean {statistics.mean(ratios):.2f}")
        print(f"Inside 90-110% of original length: {inside} of {len(ratios)}")


if __name__ == "__main__":
    main()
