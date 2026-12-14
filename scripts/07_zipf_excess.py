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
  results/figures/zipf_slopes.png
  results/figures/excess_2024.png
  results/figures/excess_placebo_comparison.png
  results/tables/excess_summary.csv
  results/tables/excess_YYYY.csv   all candidate words per year

Run from the project root:
    python scripts/07_zipf_excess.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

COUNTS = Path("results/tables/word_counts.csv.gz")
SUMMARY = Path("results/tables/corpus_summary.csv")
OUT_DIR = Path("results/tables")
FIG_DIR = Path("results/figures")
EXCESS_YEARS = range(2019, 2025)


def zipf_slope(total_counts, max_rank=None):
    counts = np.sort(total_counts)[::-1]
    if max_rank is not None:
        counts = counts[:max_rank]
    ranks = np.arange(1, len(counts) + 1)
    slope, intercept = np.polyfit(np.log10(ranks), np.log10(counts), 1)
    return slope


def plot_zipf(zipf):
    """Save a two-panel figure of the Zipf slopes by year."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    panels = [
        (axes[0], "zipf_slope_top10000", "Top 10,000 words", "#2563eb"),
        (axes[1], "zipf_slope_all", "All word types", "#64748b"),
    ]

    for ax, column, title, colour in panels:
        ax.plot(zipf["year"], zipf[column], marker="o",
                linewidth=2.2, color=colour)
        # January-July 2023 is the first period after ChatGPT's
        # release in November 2022.
        ax.axvline(2022.5, color="#dc2626", linestyle="--", linewidth=1.4)
        ax.set_title(title)
        ax.set_xlabel("January-July period")
        ax.set_xticks(zipf["year"])
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Zipf slope")
    axes[0].annotate(
        "ChatGPT\nNov 2022",
        xy=(2022.5,
            zipf.loc[zipf["year"] == 2023,
                     "zipf_slope_top10000"].iloc[0]),
        xytext=(2020.2, zipf["zipf_slope_top10000"].max() + 0.004),
        arrowprops={"arrowstyle": "->", "color": "#dc2626"},
        color="#dc2626",
        fontsize=9,
    )

    for _, row in zipf.iterrows():
        axes[0].annotate(
            f"{row['zipf_slope_top10000']:.3f}",
            (row["year"], row["zipf_slope_top10000"]),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
        )

    fig.suptitle(
        "Zipf slopes by year: no visible break after ChatGPT",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    out = FIG_DIR / "zipf_slopes.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_excess_2024(table):
    """Plot 2024 candidate words against Kobak's r threshold."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ordinary = table[~table["excess"]]
    excess = table[table["excess"]]

    ax.scatter(ordinary["p"], ordinary["r"], s=8, alpha=0.35,
               color="#94a3b8", label="Not excess")
    ax.scatter(excess["p"], excess["r"], s=14, alpha=0.65,
               color="#dc2626", label="Excess word")

    # Kobak's frequency-dependent ratio threshold:
    # log10(r) > -(log10(2)/4) * log10(p)
    p_line = np.logspace(-4, -0.3, 200)
    r_line = 10 ** (-(np.log10(2) / 4) * np.log10(p_line))
    ax.plot(p_line, r_line, color="#111827", linewidth=1.8,
            label="Kobak r threshold")
    ax.axhline(1, color="#64748b", linestyle="--", linewidth=1)

    for word in ["language", "llms", "across", "significant",
                 "demonstrate", "underscores"]:
        match = table.loc[table["word"] == word]
        if not match.empty:
            row = match.iloc[0]
            ax.annotate(word, (row["p"], row["r"]),
                        textcoords="offset points", xytext=(5, 5),
                        fontsize=9)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("p: share of January-July 2024 abstracts containing the word")
    ax.set_ylabel("r = p / q: times more common than expected")
    ax.set_title("Excess vocabulary in 2024")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()

    out = FIG_DIR / "excess_2024.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_excess_summary(summary):
    """Compare placebo years 2019-2023 with the main year 2024."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    colours = ["#dc2626" if year == 2024 else "#64748b"
               for year in summary["year"]]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)

    axes[0].bar(summary["year"], summary["n_excess"], color=colours)
    axes[0].set_title("Number of excess words")
    axes[0].set_ylabel("Excess words")

    axes[1].bar(summary["year"], summary["max_delta"] * 100,
                color=colours)
    axes[1].axhline(2, color="#111827", linestyle="--", linewidth=1.2)
    axes[1].set_title("Largest frequency gap")
    axes[1].set_ylabel("Maximum δ (percentage points)")

    for ax in axes:
        ax.set_xlabel("January-July period")
        ax.set_xticks(summary["year"])
        ax.grid(axis="y", alpha=0.25)

    for _, row in summary.iterrows():
        axes[0].annotate(f"{int(row['n_excess']):,}",
                         (row["year"], row["n_excess"]),
                         textcoords="offset points", xytext=(0, 4),
                         ha="center", fontsize=8)
        axes[1].annotate(f"{row['max_delta'] * 100:.1f}",
                         (row["year"], row["max_delta"] * 100),
                         textcoords="offset points", xytext=(0, 4),
                         ha="center", fontsize=8)

    fig.suptitle("Placebo years 2019-2023 compared with 2024",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "excess_placebo_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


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
    plot_zipf(zipf)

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
        if year == 2024:
            plot_excess_2024(table)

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

    excess_summary = pd.DataFrame(summary_rows)
    excess_summary.to_csv(OUT_DIR / "excess_summary.csv", index=False)
    plot_excess_summary(excess_summary)
    print(f"\nSaved zipf_slopes.csv, excess_summary.csv and "
          f"excess_YYYY.csv in {OUT_DIR}")


if __name__ == "__main__":
    main()
