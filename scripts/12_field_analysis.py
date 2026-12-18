"""
12_field_analysis.py

Compare 2021-2024 style-marker rates in computer science, mathematics, and
physics abstracts, including sensitivity checks.

Run after script 10 from the project root: python scripts/12_field_analysis.py
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SAMPLE = Path("data/field/field_sample.csv")
CATEGORIES = Path("data/field/categories.csv")
ANNOTATION = Path("results/tables/annotation_merged.csv")
TABLES = Path("results/tables")
FIGURES = Path("results/figures")
TOKEN = re.compile(r"[a-z]+")
FIELDS = ["computer science", "mathematics", "physics"]
PHYSICS_PREFIXES = ("physics.", "astro-ph", "cond-mat", "hep-",
                    "quant-ph", "gr-qc", "nucl-")
STRICT_DELTA = 0.02
COMMON_P = 0.20  # same primary-set rule as 13_marker_lower_bound.py


def field_group(category):
    category = str(category)
    if category.startswith("cs."):
        return "computer science"
    if category.startswith("math."):
        return "mathematics"
    if category.startswith(PHYSICS_PREFIXES):
        return "physics"
    return "other"


def wilson_interval(k, n, z=1.96):
    """95% Wilson interval for a share k/n (better than +-1.96*SE
    when the share is near 0 or 1)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def main():
    if not ANNOTATION.exists():
        raise SystemExit(
            f"{ANNOTATION} not found. Finish the blind annotation "
            "and run scripts/10_analyse_annotation.py first; the "
            "marker set comes from your own style labels.")

    annotation = pd.read_csv(ANNOTATION, keep_default_na=False)
    style_2024 = annotation[(annotation["year"] == 2024)
                            & (annotation["label"] == "style")]
    markers = sorted(style_2024.loc[style_2024["p"] <= COMMON_P,
                                    "word"].astype(str).str.strip())
    all_style = sorted(style_2024["word"].astype(str).str.strip())
    strict = sorted(style_2024.loc[
        (style_2024["delta"] >= STRICT_DELTA)
        & (style_2024["p"] <= COMMON_P),
        "word"].astype(str).str.strip())
    common = sorted(style_2024.loc[style_2024["p"] > COMMON_P,
                                   "word"].astype(str).str.strip())
    if not markers:
        raise SystemExit("No 2024 style words in annotation_merged.csv; "
                         "check script 10's output before continuing.")
    print(f"Main marker set (style, p <= {COMMON_P}, as in script 13): "
          f"{len(markers)} words")
    print("  " + ", ".join(markers))
    if common:
        print(f"Very common, only in all_style sensitivity "
              f"(p > {COMMON_P}): {', '.join(common)}")
    print(f"All style words: {len(all_style)}; stricter set "
          f"(main + delta >= {STRICT_DELTA}): {len(strict)} words")
    marker_set, all_set, strict_set = (set(markers), set(all_style),
                                       set(strict))

    sample = pd.read_csv(SAMPLE, usecols=["id", "created", "text"],
                         dtype={"id": str})
    categories = pd.read_csv(CATEGORIES, dtype={"id": str})
    df = sample.merge(categories, on="id", how="left")
    missing = df["primary_category"].isna() | (df["primary_category"] == "")
    print(f"\nField sample: {len(df):,} abstracts, "
          f"{int(missing.sum())} without category")
    df = df[~missing].copy()
    df["year"] = df["created"].astype(str).str[:4].astype(int)
    df["field"] = df["primary_category"].map(field_group)
    df = df[df["field"].isin(FIELDS)].copy()
    print(f"In the three compared fields: {len(df):,} abstracts")

    def count_markers(text):
        words = set(TOKEN.findall(str(text).lower()))
        return (len(words & marker_set), len(words & strict_set),
                len(words & all_set),
                len(TOKEN.findall(str(text).lower())))

    counts = df["text"].map(count_markers)
    df["n_markers"] = [c[0] for c in counts]
    df["n_markers_strict"] = [c[1] for c in counts]
    df["n_markers_all"] = [c[2] for c in counts]
    df["n_tokens"] = [c[3] for c in counts]

    rows = []
    for (field, year), group in df.groupby(["field", "year"]):
        n = len(group)
        k = int((group["n_markers"] >= 1).sum())
        k_strict = int((group["n_markers_strict"] >= 1).sum())
        k_all = int((group["n_markers_all"] >= 1).sum())
        low, high = wilson_interval(k, n)
        rows.append({
            "field": field, "year": int(year), "n_abstracts": n,
            "share_with_marker": k / n,
            "ci_low": low, "ci_high": high,
            "share_with_marker_strict": k_strict / n,
            "share_with_marker_all_style": k_all / n,
            "mean_distinct_markers": group["n_markers"].mean(),
            "mean_length_tokens": group["n_tokens"].mean(),
        })
    result = pd.DataFrame(rows).sort_values(["field", "year"])

    print("\nShare of abstracts containing at least one style marker")
    for field in FIELDS:
        sub = result[result["field"] == field].set_index("year")
        print(f"\n{field}")
        for year, row in sub.iterrows():
            print(f"  {year}: {row['share_with_marker']:.1%} "
                  f"(95% CI {row['ci_low']:.1%}-{row['ci_high']:.1%}, "
                  f"n={int(row['n_abstracts']):,}, "
                  f"strict {row['share_with_marker_strict']:.1%}, "
                  f"all-style {row['share_with_marker_all_style']:.1%}, "
                  f"mean {row['mean_distinct_markers']:.2f} distinct "
                  f"main markers, mean length "
                  f"{row['mean_length_tokens']:.0f} tokens)")
        if 2022 in sub.index and 2024 in sub.index:
            change = (sub.loc[2024, "share_with_marker"]
                      - sub.loc[2022, "share_with_marker"])
            change_strict = (sub.loc[2024, "share_with_marker_strict"]
                             - sub.loc[2022, "share_with_marker_strict"])
            change_all = (sub.loc[2024, "share_with_marker_all_style"]
                          - sub.loc[2022, "share_with_marker_all_style"])
            print(f"  change 2022 -> 2024: {change:+.1%} points "
                  f"(strict {change_strict:+.1%}, "
                  f"all-style {change_all:+.1%} points)")

    print("\nReminder: the share is not the fraction of LLM-assisted "
          "abstracts. Markers occur naturally before ChatGPT too; "
          "compare the change within each field, and check whether "
          "mean length moves with it.")

    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    result.to_csv(TABLES / "field_marker_share.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for field in FIELDS:
        sub = result[result["field"] == field]
        ax.errorbar(sub["year"], 100 * sub["share_with_marker"],
                    yerr=[np.maximum(0, 100 * (sub["share_with_marker"]
                                               - sub["ci_low"])),
                          np.maximum(0, 100 * (sub["ci_high"]
                                               - sub["share_with_marker"]))],
                    marker="o", capsize=3, label=field)
    ax.axvline(2022.5, color="grey", linestyle="--", linewidth=1)
    ax.text(2022.55, ax.get_ylim()[0], " ChatGPT\n Nov 2022",
            va="bottom", fontsize=8, color="grey")
    ax.set_xticks(sorted(result["year"].unique()))
    ax.set_xlabel("January-July")
    ax.set_ylabel("Abstracts with at least one\nstyle marker (%)")
    ax.set_title("Style-marker prevalence by field (main set, p <= 0.20)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "field_marker_share.png", dpi=200)
    print(f"\nSaved {TABLES / 'field_marker_share.csv'} and "
          f"{FIGURES / 'field_marker_share.png'}")


if __name__ == "__main__":
    main()
