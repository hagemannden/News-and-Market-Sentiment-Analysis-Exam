"""13_marker_lower_bound.py

Marker-set lower bound, following Kobak et al.: combine the style
markers into one set G and compute

    Delta_G = P_G - Q_G

P_G = share of January-July 2024 abstracts containing at least one
      marker word.
Q_G = counterfactual expected share in 2024, extrapolated from
      2021 and 2022 with exactly the same rule as for single words:
          Q_G = P_2022 + 2 * max(P_2022 - P_2021, 0)
      2023 is deliberately not used for Q, because January-July
      2023 may already be affected by ChatGPT.

Plain-words reading: if P_G is, say, 62% and Q_G is 51%, then
11 percentage points more abstracts contain a style marker than the
pre-ChatGPT trend predicts. Under the assumption that this excess
is caused by LLM-assisted writing, at least about 11% of abstracts
went through an LLM. It is a lower bound because LLM-polished
abstracts without any marker word are not counted. It is NOT an
estimate of total LLM use, and it says nothing about any single
abstract.

Why the field sample and not word_counts.csv.gz?
The word-count table cannot answer "at least one marker", because
several markers can occur in the same abstract and the table does
not record the overlap. Adding the single-word deltas would
double-count. So this script uses data/field/field_sample.csv:
the random sample of 10,000 abstracts per year, January-July
2021-2024. Delta_G is computed overall and separately for
computer science, mathematics and physics (primary category only,
as in script 12), so the field layer reports a lower bound per
field as planned. P_G is therefore
a sample estimate, and the script adds a 95% bootstrap interval
for Delta_G that resamples abstracts within 2021, 2022 and 2024.
The interval covers sampling uncertainty only, not uncertainty
about the counterfactual trend itself.

Marker sets (all from Sara's own blind annotation, script 10;
2024 rows labelled "style" among the top-40 excess words).
The primary set is fixed here, before the script is run on real
data, for a saturation reason: very common words, typically
function words occurring in a large share of all abstracts, push
P_G close to 100% in every year and compress the gap against the
ceiling. Kobak et al. likewise built their sets from rarer words
(p < 0.02) and a small hand-picked common set, not from all style
words at once.
  main       style markers with p <= 0.20 in 2024 (primary result)
  all_style  all 2024 style markers, common ones included
             (sensitivity: expect a smaller, ceiling-compressed gap)
  strict     main set further restricted to delta >= 0.02 (same
             threshold as the placebo robustness check and
             script 12)

The script also prints the single largest style-word delta from
annotation_merged.csv. On its own that delta is already a
(corpus-exact) lower bound; the combined set should give a larger
one, as in Kobak et al.

Outputs:
  results/tables/marker_lower_bound.csv
  results/figures/marker_lower_bound.png

Run from the project root, after script 10:
    python scripts/13_marker_lower_bound.py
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
STRICT_DELTA = 0.02
COMMON_P = 0.20
N_BOOTSTRAP = 2000
SEED = 42
FIELDS = ["computer science", "mathematics", "physics"]
PHYSICS_PREFIXES = ("physics.", "astro-ph", "cond-mat", "hep-",
                    "quant-ph", "gr-qc", "nucl-")


def field_group(category):
    category = str(category)
    if category.startswith("cs."):
        return "computer science"
    if category.startswith("math."):
        return "mathematics"
    if category.startswith(PHYSICS_PREFIXES):
        return "physics"
    return "other"


def expected_share(p_2021, p_2022):
    """Kobak counterfactual for 2024, capped at 100%."""
    return min(1.0, p_2022 + 2 * max(p_2022 - p_2021, 0.0))


def bootstrap_delta(indicators_by_year, rng):
    """95% interval for Delta_G from resampling abstracts.

    indicators_by_year: dict year -> boolean array (abstract
    contains at least one marker). 2021, 2022 and 2024 are
    resampled independently, because they are separate samples.
    """
    deltas = np.empty(N_BOOTSTRAP)
    for b in range(N_BOOTSTRAP):
        p = {}
        for year in (2021, 2022, 2024):
            values = indicators_by_year[year]
            idx = rng.integers(0, len(values), len(values))
            p[year] = values[idx].mean()
        deltas[b] = p[2024] - expected_share(p[2021], p[2022])
    return np.percentile(deltas, [2.5, 97.5])


def main():
    if not ANNOTATION.exists():
        raise SystemExit(
            f"{ANNOTATION} not found. Finish the blind annotation "
            "and run scripts/10_analyse_annotation.py first; the "
            "marker set comes from your own style labels.")
    if not SAMPLE.exists():
        raise SystemExit(f"{SAMPLE} not found; it was made by "
                         "scripts/05_corpus_counts.py.")

    annotation = pd.read_csv(ANNOTATION, keep_default_na=False)
    style_2024 = annotation[(annotation["year"] == 2024)
                            & (annotation["label"] == "style")].copy()
    if style_2024.empty:
        raise SystemExit("No 2024 style words in annotation_merged.csv; "
                         "check script 10's output before continuing.")
    style_2024 = style_2024.sort_values("delta", ascending=False)

    sets = {
        "main": sorted(style_2024.loc[
            style_2024["p"] <= COMMON_P, "word"]
            .astype(str).str.strip()),
        "all_style": sorted(style_2024["word"].astype(str).str.strip()),
        "strict": sorted(style_2024.loc[
            (style_2024["delta"] >= STRICT_DELTA)
            & (style_2024["p"] <= COMMON_P), "word"]
            .astype(str).str.strip()),
    }
    print("Marker sets from your 2024 style labels:")
    for name, words in sets.items():
        print(f"  {name}: {len(words)} words: {', '.join(words)}")
    common = sorted(style_2024.loc[style_2024["p"] > COMMON_P, "word"]
                    .astype(str).str.strip())
    if common:
        print(f"  (very common, only in all_style, p > {COMMON_P}: "
              f"{', '.join(common)})")

    largest = style_2024.iloc[0]
    print(f"\nLargest single style-word gap: {largest['word']} "
          f"delta = {largest['delta']:.3f} "
          f"({largest['delta']:.1%} of abstracts). That alone is "
          "already a lower bound; the combined set follows.")

    sample = pd.read_csv(SAMPLE, usecols=["id", "created", "text"],
                         dtype={"id": str})
    categories = pd.read_csv(CATEGORIES, dtype={"id": str})
    sample = sample.merge(categories, on="id", how="left")
    sample["year"] = sample["created"].astype(str).str[:4].astype(int)
    sample = sample[sample["year"].isin([2021, 2022, 2023, 2024])].copy()
    sample["field"] = sample["primary_category"].map(field_group)
    print(f"\nField sample used: {len(sample):,} abstracts")
    print(sample["year"].value_counts().sort_index().to_string())
    print(sample["field"].value_counts().to_string())

    # Tokenise once; reuse the word sets for all three marker sets.
    word_sets = sample["text"].map(
        lambda t: set(TOKEN.findall(str(t).lower())))

    rng = np.random.default_rng(SEED)
    rows = []
    shares = {}
    groups = [("overall", np.ones(len(sample), dtype=bool))]
    for field in FIELDS:
        groups.append((field, (sample["field"] == field).to_numpy()))

    for name, words in sets.items():
        if not words:
            print(f"\n{name}: empty set, skipped")
            continue
        marker_set = set(words)
        has_marker = word_sets.map(
            lambda ws: len(ws & marker_set) > 0).to_numpy()
        for group_name, group_mask in groups:
            indicators = {}
            p_by_year = {}
            n_by_year = {}
            for year in (2021, 2022, 2023, 2024):
                mask = group_mask & (sample["year"] == year).to_numpy()
                indicators[year] = has_marker[mask]
                n_by_year[year] = int(mask.sum())
                p_by_year[year] = (indicators[year].mean()
                                   if n_by_year[year] else np.nan)
            q_2024 = expected_share(p_by_year[2021], p_by_year[2022])
            delta = p_by_year[2024] - q_2024
            ci_low, ci_high = bootstrap_delta(indicators, rng)
            if name == "main":
                shares[group_name] = (p_by_year, q_2024)
            rows.append({
                "group": group_name,
                "marker_set": name,
                "n_markers": len(words),
                "markers": " ".join(words),
                "p_2021": p_by_year[2021],
                "p_2022": p_by_year[2022],
                "p_2023": p_by_year[2023],
                "p_2024": p_by_year[2024],
                "q_2024_expected": q_2024,
                "delta_lower_bound": delta,
                "delta_ci_low": ci_low,
                "delta_ci_high": ci_high,
                "n_2021": n_by_year[2021],
                "n_2022": n_by_year[2022],
                "n_2023": n_by_year[2023],
                "n_2024": n_by_year[2024],
            })
            print(f"\n{name} ({len(words)} markers), {group_name}")
            for year in (2021, 2022, 2023, 2024):
                print(f"  {year}: {p_by_year[year]:.1%} of abstracts "
                      f"contain at least one marker "
                      f"(n={n_by_year[year]:,})")
            print(f"  expected 2024 without the break (Q): {q_2024:.1%}")
            print(f"  Delta = P - Q = {delta:+.1%} points "
                  f"(95% bootstrap CI {ci_low:+.1%} to {ci_high:+.1%})")

    result = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    result.to_csv(TABLES / "marker_lower_bound.csv", index=False)

    # Figure for the main set: observed share per year by field,
    # the counterfactual 2024 point, and the gap between them.
    years = [2021, 2022, 2023, 2024]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for group_name in FIELDS:
        p_by_year, q_2024 = shares[group_name]
        line, = ax.plot(years, [100 * p_by_year[y] for y in years],
                        marker="o", label=group_name)
        ax.scatter([2024], [100 * q_2024], marker="x", s=90,
                   color=line.get_color())
        ax.annotate("", xy=(2024, 100 * p_by_year[2024]),
                    xytext=(2024, 100 * q_2024),
                    arrowprops={"arrowstyle": "<->",
                                "color": line.get_color()})
    ax.axvline(2022.5, color="grey", linestyle="--", linewidth=1)
    ax.text(2022.55, ax.get_ylim()[0], " ChatGPT\n Nov 2022",
            va="bottom", fontsize=8, color="grey")
    ax.set_xticks(years)
    ax.set_xlabel("January-July")
    ax.set_ylabel("Abstracts with at least one\nstyle marker (%)")
    ax.set_title("Marker-set lower bound by field (main set; x = expected 2024)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "marker_lower_bound.png", dpi=200)
    plt.close(fig)

    print("\nHow to read this: Delta is a lower bound only under "
          "the assumption that the excess marker use is caused by "
          "LLM-assisted writing. Field composition, longer "
          "abstracts and topic trends are alternative explanations "
          "to discuss; script 12 checks the field pattern.")
    print(f"\nSaved {TABLES / 'marker_lower_bound.csv'} and "
          f"{FIGURES / 'marker_lower_bound.png'}")


if __name__ == "__main__":
    main()
