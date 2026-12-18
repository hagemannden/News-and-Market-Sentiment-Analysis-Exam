"""
03b_make_rewrite_batches_v2.py

Create length-controlled Gemini rewrite batches from the validation originals.
Each rewrite must stay within 90-110% of its original length. Existing batches
are not overwritten; files are saved under data/validation/batches_v2/.

Run from the project root: python scripts/03b_make_rewrite_batches_v2.py
"""

import csv
import math
from pathlib import Path

ORIGINALS = Path("data/validation/validation_originals.csv")
OUT_DIR = Path("data/validation/batches_v2")
BATCH_SIZE = 20

PROMPT = (
    "Rewrite the following scientific abstract in clear academic English. "
    "Keep all technical content, results, numbers and technical terms. "
    "Make sure to keep about the same length. "
    "Do not add new claims or references. "
    "Return only the rewritten abstract."
)

FRAME = """You will rewrite {n} scientific abstracts, one by one.
For each abstract, apply this instruction:

"{prompt}"

IMPORTANT LENGTH REQUIREMENT:
This is a rewrite, NOT a summary. Do not shorten, condense or omit
information. Each abstract header states the original word count and
the allowed word-count range for your rewrite (90-110% of the
original). Your rewrite MUST fall inside that range. If your first
draft is too short, expand the phrasing - explain the same content in
fuller sentences - without adding new claims, results or references.
Keep every number, result and technical term from the original.

Return the {n} rewrites in the same order, each preceded by its ID
line exactly as given, and no other text.
"""


def main():
    with ORIGINALS.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"Originals: {len(rows)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_batches = math.ceil(len(rows) / BATCH_SIZE)
    for b in range(n_batches):
        batch = rows[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
        out = OUT_DIR / f"batch_{b + 1:02d}.txt"
        if out.exists():
            raise SystemExit(f"{out} already exists - refusing to overwrite.")
        lines = [FRAME.format(n=len(batch), prompt=PROMPT), ""]
        for row in batch:
            n_words = len(row["text"].split())
            low = math.floor(0.9 * n_words)
            high = math.ceil(1.1 * n_words)
            lines.append(
                f"### ID: {row['id']} "
                f"(original: {n_words} words; "
                f"your rewrite must be {low}-{high} words)"
            )
            lines.append(row["text"])
            lines.append("")
        out.write_text("\n".join(lines), encoding="utf-8")
        print(f"Wrote {out} ({len(batch)} abstracts)")


if __name__ == "__main__":
    main()
