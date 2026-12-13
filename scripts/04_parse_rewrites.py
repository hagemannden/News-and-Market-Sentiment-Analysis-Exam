"""04_parse_rewrites.py

Parse Gemini's raw replies in data/validation/rewrites_raw/batch_XX.txt
and match them to data/validation/validation_originals.csv by arXiv ID.

Gemini wrote "ID: <id>" without the requested "###" prefix and without
line breaks around IDs, so parsing splits on the pattern
    ID: <arxiv-id>
wherever it occurs in the text.

Checks performed:
  - exactly 300 rewrites found, no duplicate IDs
  - every rewrite ID matches an original, and vice versa
  - word-count comparison original vs rewrite (length ratio)

Saves data/validation/validation_pairs.csv with columns:
id, created, original_text, rewrite_text, n_words_original, n_words_rewrite

The raw files are never modified.

Run from the project root:
    python scripts/04_parse_rewrites.py
"""

import argparse
import csv
import re
import statistics
from pathlib import Path

ORIGINALS = Path("data/validation/validation_originals.csv")

ID_PATTERN = re.compile(r"ID:\s*(\d{4}\.\d{4,5})")


def parse_raw_file(path):
    text = path.read_text(encoding="utf-8")
    parts = ID_PATTERN.split(text)
    # parts = [preamble, id1, text1, id2, text2, ...]
    preamble = parts[0].strip()
    pairs = []
    for i in range(1, len(parts), 2):
        arxiv_id = parts[i]
        rewrite = parts[i + 1].strip() if i + 1 < len(parts) else ""
        pairs.append((arxiv_id, rewrite))
    return preamble, pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/validation/rewrites_raw_muse")
    parser.add_argument("--out", default="data/validation/validation_pairs.csv")
    args = parser.parse_args()
    raw_dir = Path(args.raw_dir)
    out = Path(args.out)
    with ORIGINALS.open(newline="", encoding="utf-8") as f:
        originals = {row["id"]: row for row in csv.DictReader(f)}
    print(f"Originals: {len(originals)}")

    rewrites = {}
    duplicates = []
    for path in sorted(raw_dir.glob("batch_*.txt")):
        preamble, pairs = parse_raw_file(path)
        print(f"{path.name}: {len(pairs)} rewrites"
              + (f"  (preamble: {preamble[:60]!r})" if preamble else ""))
        for arxiv_id, rewrite in pairs:
            if arxiv_id in rewrites:
                duplicates.append(arxiv_id)
            rewrites[arxiv_id] = rewrite

    print(f"\nTotal rewrites parsed: {len(rewrites)}")
    if duplicates:
        print(f"DUPLICATE IDs: {duplicates}")

    missing_rewrite = sorted(set(originals) - set(rewrites))
    unknown_rewrite = sorted(set(rewrites) - set(originals))
    if missing_rewrite:
        print(f"Originals WITHOUT rewrite ({len(missing_rewrite)}): {missing_rewrite}")
    if unknown_rewrite:
        print(f"Rewrites with UNKNOWN id ({len(unknown_rewrite)}): {unknown_rewrite}")
    if not missing_rewrite and not unknown_rewrite and not duplicates:
        print("All 300 IDs match between originals and rewrites.")

    rows = []
    ratios = []
    for arxiv_id, orig in originals.items():
        rewrite = rewrites.get(arxiv_id, "")
        n_orig = len(orig["text"].split())
        n_rew = len(rewrite.split())
        if n_orig:
            ratios.append(n_rew / n_orig)
        rows.append({
            "id": arxiv_id,
            "created": orig["created"],
            "original_text": orig["text"],
            "rewrite_text": rewrite,
            "n_words_original": n_orig,
            "n_words_rewrite": n_rew,
        })

    if ratios:
        print(f"\nLength ratio rewrite/original: "
              f"median={statistics.median(ratios):.2f}, "
              f"mean={statistics.mean(ratios):.2f}, "
              f"min={min(ratios):.2f}, max={max(ratios):.2f}")
        short = sum(1 for r in ratios if r < 0.7)
        print(f"Rewrites shorter than 70% of original: {short} of {len(ratios)}")

    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} pairs to {out}")


if __name__ == "__main__":
    main()
