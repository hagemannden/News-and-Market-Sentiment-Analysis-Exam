"""07_zipf_excess.py

Corpus layer, step 2: Zipf slopes and excess vocabulary,
computed from the counts made by 05_corpus_counts.py.

Zipf check: for each year, regress log10(total_count) on
log10(rank). Reported for all word types and for the 10,000
most frequent types, since the slope is sensitive to the tail.

Excess vocabulary (Kobak et al. 2025), for each year
Y = 2019..2024 (2019-2023 are placebo years, 2024 is the
main year):
  - words of at least 4 letters with p > 1e-4 in Y and Y-1,
    where p = (doc_count + 1) / (n_abstracts + 1)
  - counterfactual q = p(Y-2) + 2 * max(p(Y-2) - p(Y-3), 0)
    (Y-1 is deliberately not used: it may already be affected)
  - delta = p - q, r = p / q
  - excess word if delta > 0.01 or
        log10(r) > -(log10(2) / 4) * log10(p)
    the frequency-dependent ratio threshold from Kobak Fig. 2,
    verified against the authors' analysis code
    (github.com/berenslab/llm-excess-vocab).

Outputs:
  results/tables/zipf_slopes.csv
  results/tables/excess_summary.csv
  results/tables/excess_YYYY.csv   all candidate words per year

Run from the project root:
    python scripts/07_zipf_excess.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

COUNTS = Path("results/tables/word_counts.csv.gz")
SUMMARY = Path("results/tables/corpus_summary.csv")
OUT_DIR = Path("results/tables")
EXCESS_YEARS = range(2019, 2025)


def zipf_slope(total_counts, max_rank=None):
    counts = np.sort(total_counts)[::-1]
    if max_rank is not None:
        counts = counts[:max_rank]
    ranks = np.arange(1, len(counts) + 1)
    slope, intercept = np.polyfit(np.log10(ranks), np.log10(counts), 1)
    return slope


def main():
    summary = pd.read_csv(SUMMARY).set_index("year")
    # keep_default_na=False: the word "nan" is a real token here,
    # not a missing value; otherwise it becomes NaN in every year
    # and the pivot below fails on duplicate index entries.
    counts = pd.read_csv(COUNTS, keep_default_na=False)
    print(f"Loaded {len(counts):,} word-year rows")

    # --- Zipf slopes ---
    rows = []
    for year, group in counts.groupby("year"):
        rows.append({
            "year": year,
            "zipf_slope_all": zipf_slope(group["total_count"].values),
            "zipf_slope_top10000": zipf_slope(
                group["total_count"].values, max_rank=10_000),
        })
    zipf = pd.DataFrame(rows)
    zipf.to_csv(OUT_DIR / "zipf_slopes.csv", index=False)
    print("\nZipf slopes:")
    print(zipf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # --- Excess vocabulary ---
    doc = counts.pivot(index="word", columns="year",
                       values="doc_count").fillna(0)
    doc = doc[[len(w) >= 4 for w in doc.index]]
    freq = (doc + 1) / (summary["n_abstracts"] + 1)

    summary_rows = []
    for year in EXCESS_YEARS:
        p = freq[year]
        candidates = (p > 1e-4) & (freq[year - 1] > 1e-4)
        p = p[candidates]
        p_m2 = freq.loc[candidates, year - 2]
        p_m3 = freq.loc[candidates, year - 3]
        q = p_m2 + 2 * np.maximum(p_m2 - p_m3, 0)
        delta = p - q
        r = p / q
        r_threshold = -(np.log10(2) / 4) * np.log10(p)
        excess = (delta > 0.01) | (np.log10(r) > r_threshold)

        table = pd.DataFrame({
            "word": p.index, "p": p.values, "q": q.values,
            "delta": delta.values, "r": r.values,
            "excess": excess.values,
        }).sort_values("delta", ascending=False)
        table.to_csv(OUT_DIR / f"excess_{year}.csv", index=False)

        n_excess = int(excess.sum())
        summary_rows.append({
            "year": year, "n_candidates": int(candidates.sum()),
            "n_excess": n_excess,
            "max_delta": float(delta.max()),
            "max_r": float(r.max()),
        })
        print(f"\n{year}: {int(candidates.sum()):,} candidate words, "
              f"{n_excess} excess words")
        print("Top 15 by delta:")
        print(table.head(15).to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))
        print("Top 15 by r:")
        print(table.sort_values("r", ascending=False).head(15)
              .to_string(index=False,
                         float_format=lambda v: f"{v:.4f}"))

    pd.DataFrame(summary_rows).to_csv(
        OUT_DIR / "excess_summary.csv", index=False)
    print(f"\nSaved zipf_slopes.csv, excess_summary.csv and "
          f"excess_YYYY.csv in {OUT_DIR}")


if __name__ == "__main__":
    main()
