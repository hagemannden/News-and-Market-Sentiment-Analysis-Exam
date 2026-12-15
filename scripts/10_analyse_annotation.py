"""
10_analyse_annotation.py

Analyse the finished blind style/content annotation from script 08.

Run this ONLY after every word in annotation_blind.csv has a label.
The script checks that first and stops without opening the key file
if any label is missing or invalid, so running it too early cannot
spoil the blindness.

What it does:
1. Reads results/tables/annotation_blind.csv (your labels).
2. Only then reads results/tables/annotation_key.csv (year, p, q, delta, r).
3. Merges them: a word that was in the top 40 in several years keeps
   the same label in each of those years.
4. Summarises per year 2019-2024:
   - how many of the year's top-40 excess words are style / content /
     uncertain
   - style share among style+content words (uncertain excluded)
   - style share among all 40 words
   - sum of delta for style words vs. all words, and the style share
     of that sum

Important interpretation note:
The sum of delta over style words is NOT the marker-set lower bound
for LLM use. Words co-occur in the same abstracts, so adding their
individual gaps double-counts. The lower bound needs the share of
abstracts containing at least one style marker, which is a separate
calculation on the corpus itself.

Input:
    results/tables/annotation_blind.csv   word, label, uncertain, note
    results/tables/annotation_key.csv     word, year, p, q, delta, r

Output:
    results/tables/annotation_merged.csv
    results/tables/annotation_summary_by_year.csv
    results/figures/annotation_style_share_by_year.png

Run from the repository root:
    python scripts/10_analyse_annotation.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TABLES = Path("results/tables")
FIGURES = Path("results/figures")
VALID_LABELS = {"style", "content", "uncertain"}


def read_csv_flexible(path: Path) -> pd.DataFrame:
    """Read a CSV that may have been re-saved by Excel.

    Danish Excel often saves with semicolons instead of commas, so let
    pandas sniff the delimiter. keep_default_na=False because "nan" is
    a real token in the abstracts, not a missing value.
    """
    return pd.read_csv(
        path,
        sep=None,
        engine="python",
        encoding="utf-8-sig",
        keep_default_na=False,
    )


def main() -> None:
    # --- Step 1: read and check the blind sheet BEFORE touching the key ---
    blind = read_csv_flexible(TABLES / "annotation_blind.csv")
    blind.columns = [c.strip().lower() for c in blind.columns]
    blind["word"] = blind["word"].astype(str).str.strip()
    blind["label"] = blind["label"].astype(str).str.strip().str.lower()

    duplicated = blind.loc[blind["word"].duplicated(), "word"].tolist()
    if duplicated:
        raise SystemExit(f"Duplicate words in annotation_blind.csv: {duplicated}")

    missing = blind.loc[blind["label"] == "", "word"].tolist()
    if missing:
        raise SystemExit(
            f"{len(missing)} words still have no label, e.g. {missing[:5]}. "
            "Finish annotating first; the key file has not been opened."
        )

    invalid = sorted(set(blind["label"]) - VALID_LABELS)
    if invalid:
        raise SystemExit(
            f"Invalid labels {invalid}. Use exactly: style, content, uncertain."
        )

    print(f"Labels complete: {len(blind)} unique words")
    print(blind["label"].value_counts().to_string())

    # --- Step 2: now it is safe to open the key and merge ---
    key = read_csv_flexible(TABLES / "annotation_key.csv")
    key.columns = [c.strip().lower() for c in key.columns]
    key["word"] = key["word"].astype(str).str.strip()
    for col in ["year", "p", "q", "delta", "r"]:
        key[col] = pd.to_numeric(key[col])

    merged = key.merge(blind, on="word", how="left", validate="many_to_one")
    if merged["label"].isna().any() or (merged["label"] == "").any():
        raise SystemExit("Some key words have no label; check the two files match.")

    merged = merged.sort_values(["year", "delta"], ascending=[True, False])
    merged.to_csv(TABLES / "annotation_merged.csv", index=False)

    # --- Step 3: summarise per year ---
    rows = []
    for year, group in merged.groupby("year"):
        counts = group["label"].value_counts()
        n_style = int(counts.get("style", 0))
        n_content = int(counts.get("content", 0))
        n_uncertain = int(counts.get("uncertain", 0))
        delta_style = group.loc[group["label"] == "style", "delta"].sum()
        delta_all = group["delta"].sum()
        rows.append(
            {
                "year": int(year),
                "n_words": len(group),
                "n_style": n_style,
                "n_content": n_content,
                "n_uncertain": n_uncertain,
                "style_share_of_style_content": (
                    n_style / (n_style + n_content) if n_style + n_content else float("nan")
                ),
                "style_share_of_all": n_style / len(group),
                "sum_delta_style": delta_style,
                "sum_delta_all": delta_all,
                "style_share_of_delta": delta_style / delta_all if delta_all else float("nan"),
            }
        )

    summary = pd.DataFrame(rows).sort_values("year")
    summary.to_csv(TABLES / "annotation_summary_by_year.csv", index=False)

    print("\nSummary by year (top-40 excess words per year):")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\nStyle words per year, largest delta first:")
    for year, group in merged[merged["label"] == "style"].groupby("year"):
        words = ", ".join(group["word"].tolist())
        print(f"  {int(year)}: {words}")

    print(
        "\nNote: sum_delta_style is descriptive only. It is not the "
        "marker-set lower bound, because style words co-occur in the "
        "same abstracts."
    )

    # --- Step 4: figure ---
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(
        summary["year"].astype(str),
        summary["style_share_of_style_content"] * 100,
        color="#4C72B0",
    )
    ax.set_xlabel("Year (January-July)")
    ax.set_ylabel("Style words (% of style + content)")
    ax.set_title("Style share among top-40 excess words, blind annotation")
    ax.set_ylim(0, 100)
    for x, value in enumerate(summary["style_share_of_style_content"] * 100):
        ax.text(x, value + 1.5, f"{value:.0f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "annotation_style_share_by_year.png", dpi=200)
    plt.close(fig)

    print(f"\nSaved {TABLES / 'annotation_merged.csv'}")
    print(f"Saved {TABLES / 'annotation_summary_by_year.csv'}")
    print(f"Saved {FIGURES / 'annotation_style_share_by_year.png'}")


if __name__ == "__main__":
    main()
