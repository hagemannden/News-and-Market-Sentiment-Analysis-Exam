"""06_fetch_categories.py

Fetch the primary arXiv category for every abstract in the field
sample (data/field/field_sample.csv, made by 05_corpus_counts.py)
from the arXiv API, in batches of 100 ids with a 3-second pause
between calls, as the API terms request.

Results are appended batch by batch to data/field/categories.csv
(id, primary_category), so the script can be interrupted and
rerun: ids already in the file are skipped.

Run from the project root, ideally in a separate terminal:
    python scripts/06_fetch_categories.py
40,000 ids = 400 calls = about 20 minutes of pauses.
"""

import csv
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

SAMPLE = Path("data/field/field_sample.csv")
OUT = Path("data/field/categories.csv")
BATCH = 100
PAUSE_SECONDS = 3
NS = {"atom": "http://www.w3.org/2005/Atom",
      "arxiv": "http://arxiv.org/schemas/atom"}


def fetch_batch(ids):
    query = urllib.parse.urlencode(
        {"id_list": ",".join(ids), "max_results": len(ids)})
    url = f"https://export.arxiv.org/api/query?{query}"
    request = urllib.request.Request(
        url, headers={"User-Agent": "DS821-exam-project (student)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        root = ET.fromstring(response.read())
    found = {}
    for entry in root.findall("atom:entry", NS):
        entry_id = entry.findtext("atom:id", default="", namespaces=NS)
        arxiv_id = entry_id.rsplit("/abs/", 1)[-1]
        # Strip version suffix, e.g. 2102.12262v1 -> 2102.12262
        if "v" in arxiv_id:
            head, _, tail = arxiv_id.rpartition("v")
            if tail.isdigit():
                arxiv_id = head
        primary = entry.find("arxiv:primary_category", NS)
        if primary is not None:
            found[arxiv_id] = primary.get("term", "")
    return found


def main():
    with SAMPLE.open(newline="", encoding="utf-8") as f:
        ids = [row["id"] for row in csv.DictReader(f)]
    done = set()
    if OUT.exists():
        with OUT.open(newline="", encoding="utf-8") as f:
            done = {row["id"] for row in csv.DictReader(f)}
    todo = [i for i in ids if i not in done]
    print(f"{len(ids):,} ids in sample, {len(done):,} already done, "
          f"{len(todo):,} to fetch")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    new_file = not OUT.exists()
    with OUT.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["id", "primary_category"])
        for start in range(0, len(todo), BATCH):
            batch = todo[start:start + BATCH]
            found = fetch_batch(batch)
            for arxiv_id in batch:
                writer.writerow([arxiv_id, found.get(arxiv_id, "")])
            f.flush()
            print(f"{min(start + BATCH, len(todo)):,}/{len(todo):,} "
                  f"fetched ({len(found)} categories in last batch)",
                  flush=True)
            if start + BATCH < len(todo):
                time.sleep(PAUSE_SECONDS)
    print(f"Done. Categories in {OUT}")


if __name__ == "__main__":
    main()
