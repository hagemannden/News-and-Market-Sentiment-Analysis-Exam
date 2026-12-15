"""14_robustness.py

Robustness: do the conclusions survive small changes to the choices
made along the way? This script changes one choice at a time and
checks whether the story moves. It does NOT replace any headline
result: scripts 07, 10, 12 and 13 stay the main analysis, and every
number here is a sensitivity check to report next to them.

Four checks, matching the three robustness points in the plan
(threshold sensitivity, alternative period, false-positive
correction), with the annotation check added under thresholds:

1. Excess-vocabulary thresholds (script 07 tables)
   How many words per year have delta above 0.01, 0.02 and 0.03?
   If 2024 stands out at every threshold while the placebo years
   2019-2022 do not, the 2024 break is not an artefact of the
   delta > 0.01 cut-off. January-July 2023 is shown too, but it is
   an early-adoption year, not a clean placebo.

2. Annotation depth (script 10 table)
   Style share among each year's top-20 excess words, next to the
   top-40 share already reported. If the style share jumps in
   2023-2024 at both depths, the result does not depend on exactly
   40 words per year being annotated.

3. Marker sets and alternative counterfactuals (scripts 12-13)
   Delta_G recomputed for rule-defined variants of the marker set:
     main        2024 style words with p <= 0.20 (headline, as 13)
     p_le_0_10   only rarer style words, p <= 0.10
     top_10      the 10 main markers with largest delta
     top_20      the 20 main markers with largest delta
     all_style   all 2024 style words, common ones included
   The sets are defined by rules, not hand-picked after seeing
   which words work. For each set, two counterfactuals Q for 2024:
     Q_trend   p_2022 + 2 * max(p_2022 - p_2021, 0)  (headline)
     Q_flat    p_2022, i.e. no trend extension at all
   Q_flat is the alternative-period check: it asks how much of
   Delta comes from extending the 2021-2022 trend. This matters
   most for mathematics, whose rising pre-trend made Q_trend high.
   The main set also gets a 2023 version (one year of trend
   extension), treating January-July 2023 as early adoption.
   95% intervals resample the binary marker indicator per year;
   resampling 0/1 values with share p gives Binomial(n, p) counts,
   so the interval is drawn that way directly. As in script 13,
   the interval covers sampling uncertainty only.

4. False-positive correction of a classifier share
   If a classifier calls a share s of abstracts "LLM-assisted",
   the corrected share (Rogan-Gladen) is
       pi = (s - FPR) / (sensitivity - FPR)
   using sensitivity (= recall) and false-positive rate from the
   validation test (scripts 09 and 11). The correction is only
   usable when sensitivity is clearly above the FPR. Here the
   denominator is near zero (Naive Bayes) or negative (zero-shot),
   so tiny changes in s swing pi wildly or outside [0, 1]. The
   script tabulates pi over hypothetical observed shares s to
   show this concretely. That is the robustness conclusion:
   neither classifier can estimate the LLM-assisted share, which
   is why the paper estimates a lower bound from markers instead.
   No classifier was run on the 2024 corpus, so s is hypothetical
   and labelled as such.

Outputs (results/tables/):
  robustness_excess_thresholds.csv
  robustness_annotation_topk.csv
  robustness_marker_sets.csv
  robustness_alternative_q.csv
  robustness_fp_correction.csv
Output figure:
  results/figures/robustness_marker_sets.png

Run from the project root, after scripts 07, 09, 10, 11 and 13:
    python scripts/14_robustness.py
Sections whose input tables are missing are skipped with a
message, so the rest still runs.
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TABLES = Path("results/tables")
FIGURES = Path("results/figures")
SAMPLE = Path("data/field/field_sample.csv")
CATEGORIES = Path("data/field/categories.csv")
ANNOTATION = TABLES / "annotation_merged.csv"
TOKEN = re.compile(r"[a-z]+")
FIELDS = ["computer science", "mathematics", "physics"]
PHYSICS_PREFIXES = ("physics.", "astro-ph", "cond-mat", "hep-",
                    "quant-ph", "gr-qc", "nucl-")
DELTA_THRESHOLDS = [0.01, 0.02, 0.03]
N_BOOTSTRAP = 2000
SEED = 42


def field_group(category):
    category = str(category)
    if category.startswith("cs."):
        return "computer science"
    if category.startswith("math."):
        return "mathematics"
    if category.startswith(PHYSICS_PREFIXES):
        return "physics"
    return "other"


def excess_thresholds():
    """Check 1: words above delta thresholds, per year."""
    rows = []
    for year in range(2019, 2025):
        path = TABLES / f"excess_{year}.csv"
        if not path.exists():
            print(f"Skipping excess thresholds for {year}: "
                  f"{path} not found (run script 07).")
            continue
        table = pd.read_csv(path, keep_default_na=False)
        row = {"year": year, "n_candidates": len(table),
               "max_delta": float(table["delta"].max())}
        for thr in DELTA_THRESHOLDS:
            row[f"n_delta_gt_{thr:.2f}"] = int(
                (table["delta"] > thr).sum())
        rows.append(row)
    if not rows:
        return None
    result = pd.DataFrame(rows)
    print("\n1) Excess words above delta thresholds, by year")
    print("   (2019-2022 clean placebo years; 2023 early adoption)")
    for _, r in result.iterrows():
        counts = ", ".join(
            f"delta>{thr:.2f}: {int(r[f'n_delta_gt_{thr:.2f}'])}"
            for thr in DELTA_THRESHOLDS)
        print(f"  {int(r['year'])}: {counts}; "
              f"largest delta {r['max_delta']:.3f}")
    result.to_csv(TABLES / "robustness_excess_thresholds.csv",
                  index=False)
    return result


def annotation_topk():
    """Check 2: style share among top-20 vs top-40 excess words."""
    if not ANNOTATION.exists():
        print(f"\nSkipping annotation check: {ANNOTATION} not "
              "found (run script 10).")
        return None
    annotation = pd.read_csv(ANNOTATION, keep_default_na=False)
    rows = []
    for year, group in annotation.groupby("year"):
        group = group.sort_values("delta", ascending=False)
        row = {"year": int(year)}
        for k in (20, 40):
            top = group.head(k)
            n_style = int((top["label"] == "style").sum())
            n_content = int((top["label"] == "content").sum())
            row[f"n_style_top{k}"] = n_style
            row[f"n_content_top{k}"] = n_content
            row[f"style_share_top{k}"] = (
                n_style / (n_style + n_content)
                if n_style + n_content else np.nan)
        rows.append(row)
    result = pd.DataFrame(rows).sort_values("year")
    print("\n2) Style share of style+content, top-20 vs top-40")
    for _, r in result.iterrows():
        print(f"  {int(r['year'])}: top-20 {r['style_share_top20']:.1%} "
              f"({int(r['n_style_top20'])}/"
              f"{int(r['n_style_top20'] + r['n_content_top20'])}), "
              f"top-40 {r['style_share_top40']:.1%} "
              f"({int(r['n_style_top40'])}/"
              f"{int(r['n_style_top40'] + r['n_content_top40'])})")
    result.to_csv(TABLES / "robustness_annotation_topk.csv",
                  index=False)
    return result


def marker_sets():
    """Rule-defined marker-set variants from the 2024 style labels."""
    annotation = pd.read_csv(ANNOTATION, keep_default_na=False)
    style = annotation[(annotation["year"] == 2024)
                       & (annotation["label"] == "style")].copy()
    style = style.sort_values("delta", ascending=False)
    main = style[style["p"] <= 0.20]
    sets = {
        "main": sorted(main["word"].astype(str).str.strip()),
        "p_le_0_10": sorted(style.loc[style["p"] <= 0.10, "word"]
                            .astype(str).str.strip()),
        "top_10": sorted(main.head(10)["word"].astype(str).str.strip()),
        "top_20": sorted(main.head(20)["word"].astype(str).str.strip()),
        "all_style": sorted(style["word"].astype(str).str.strip()),
    }
    return {name: words for name, words in sets.items() if words}


def delta_interval(p_by_year, n_by_year, q_kind, rng):
    """95% interval for Delta under one counterfactual rule.

    Resampling binary indicators with share p gives a resampled
    share of Binomial(n, p) / n, drawn directly here.
    """
    draws = {year: rng.binomial(n_by_year[year], p_by_year[year],
                                 N_BOOTSTRAP) / n_by_year[year]
             for year in (2021, 2022, 2024)}
    if q_kind == "trend":
        q = np.minimum(1.0, draws[2022]
                       + 2 * np.maximum(draws[2022] - draws[2021], 0))
    else:  # flat: Q is simply the 2022 share
        q = draws[2022]
    return np.percentile(draws[2024] - q, [2.5, 97.5])


def marker_robustness():
    """Check 3: marker-set variants and alternative counterfactuals."""
    missing = [str(p) for p in (ANNOTATION, SAMPLE, CATEGORIES)
               if not p.exists()]
    if missing:
        print("\nSkipping marker-set check, missing: "
              + ", ".join(missing))
        return None
    sets = marker_sets()
    print("\n3) Marker-set variants (rules fixed here, before running):")
    for name, words in sets.items():
        print(f"  {name}: {len(words)} words")

    sample = pd.read_csv(SAMPLE, usecols=["id", "created", "text"],
                         dtype={"id": str})
    categories = pd.read_csv(CATEGORIES, dtype={"id": str})
    sample = sample.merge(categories, on="id", how="left")
    sample["year"] = sample["created"].astype(str).str[:4].astype(int)
    sample = sample[sample["year"].isin([2021, 2022, 2023, 2024])].copy()
    sample["field"] = sample["primary_category"].map(field_group)
    word_sets = sample["text"].map(
        lambda t: set(TOKEN.findall(str(t).lower())))
    groups = [("overall", np.ones(len(sample), dtype=bool))]
    for field in FIELDS:
        groups.append((field, (sample["field"] == field).to_numpy()))

    rng = np.random.default_rng(SEED)
    rows = []
    for name, words in sets.items():
        marker_set = set(words)
        has_marker = word_sets.map(
            lambda ws: len(ws & marker_set) > 0).to_numpy()
        for group_name, group_mask in groups:
            p_by_year, n_by_year = {}, {}
            for year in (2021, 2022, 2023, 2024):
                mask = group_mask & (sample["year"] == year).to_numpy()
                n_by_year[year] = int(mask.sum())
                p_by_year[year] = float(has_marker[mask].mean())
            q_trend = min(1.0, p_by_year[2022] + 2 * max(
                p_by_year[2022] - p_by_year[2021], 0.0))
            q_flat = p_by_year[2022]
            ci_trend = delta_interval(p_by_year, n_by_year, "trend", rng)
            ci_flat = delta_interval(p_by_year, n_by_year, "flat", rng)
            rows.append({
                "group": group_name, "marker_set": name,
                "n_markers": len(words),
                "p_2021": p_by_year[2021], "p_2022": p_by_year[2022],
                "p_2023": p_by_year[2023], "p_2024": p_by_year[2024],
                "q_2024_trend": q_trend, "q_2024_flat": q_flat,
                "delta_trend": p_by_year[2024] - q_trend,
                "delta_trend_ci_low": ci_trend[0],
                "delta_trend_ci_high": ci_trend[1],
                "delta_flat": p_by_year[2024] - q_flat,
                "delta_flat_ci_low": ci_flat[0],
                "delta_flat_ci_high": ci_flat[1],
                # 2023 as early adoption: one year of trend extension
                "delta_2023_trend": p_by_year[2023] - min(
                    1.0, p_by_year[2022] + max(
                        p_by_year[2022] - p_by_year[2021], 0.0)),
            })
    result = pd.DataFrame(rows)
    result.to_csv(TABLES / "robustness_marker_sets.csv", index=False)

    print("\nDelta_G overall, by marker set "
          "(trend Q = headline rule; flat Q = 2022 share):")
    overall = result[result["group"] == "overall"]
    for _, r in overall.iterrows():
        print(f"  {r['marker_set']} ({int(r['n_markers'])} markers): "
              f"delta_trend {r['delta_trend']:+.1%} points "
              f"(95% CI {r['delta_trend_ci_low']:+.1%} to "
              f"{r['delta_trend_ci_high']:+.1%}), "
              f"delta_flat {r['delta_flat']:+.1%} points")

    # Alternative-Q table for the headline set, per group.
    main_rows = result[result["marker_set"] == "main"].copy()
    alt_q = main_rows[["group", "p_2021", "p_2022", "p_2023", "p_2024",
                       "q_2024_trend", "q_2024_flat", "delta_trend",
                       "delta_flat", "delta_2023_trend"]]
    alt_q.to_csv(TABLES / "robustness_alternative_q.csv", index=False)
    print("\nAlternative counterfactuals, main set:")
    for _, r in alt_q.iterrows():
        print(f"  {r['group']}: 2022 {r['p_2022']:.1%} -> "
              f"2024 {r['p_2024']:.1%}; delta with trend Q "
              f"{r['delta_trend']:+.1%} points, with flat Q "
              f"{r['delta_flat']:+.1%} points; 2023 delta "
              f"{r['delta_2023_trend']:+.1%} points")

    # Figure: overall Delta by marker set, both counterfactuals.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    y = np.arange(len(overall))
    for offset, col, label in ((-0.18, "delta_trend", "Q from 2021-2022 trend"),
                               (0.18, "delta_flat", "Q = 2022 share (flat)")):
        vals = 100 * overall[col].to_numpy()
        lo = 100 * overall[f"{col}_ci_low"].to_numpy()
        hi = 100 * overall[f"{col}_ci_high"].to_numpy()
        ax.errorbar(vals, y + offset, xerr=[vals - lo, hi - vals],
                    fmt="o", capsize=3, label=label)
    ax.axvline(0, color="grey", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n} ({int(k)} markers)" for n, k in
                        zip(overall["marker_set"],
                            overall["n_markers"])])
    ax.invert_yaxis()
    ax.set_xlabel("Delta_G 2024, overall (percentage points, 95% CI)")
    ax.set_title("Robustness: Delta_G by marker set and counterfactual")
    ax.legend()
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "robustness_marker_sets.png", dpi=200)
    plt.close(fig)
    return result


def fp_correction():
    """Check 4: Rogan-Gladen correction for the two classifiers."""
    specs = [("naive_bayes_metrics.csv", "bernoulli_naive_bayes"),
             ("zero_shot_metrics.csv", "zero_shot_main")]
    rows = []
    print("\n4) False-positive correction: "
          "pi = (observed - FPR) / (sensitivity - FPR)")
    for filename, model in specs:
        path = TABLES / filename
        if not path.exists():
            print(f"  Skipping {model}: {path} not found.")
            continue
        metrics = pd.read_csv(path)
        match = metrics[metrics["model"] == model]
        if match.empty:
            print(f"  Skipping {model}: no such row in {filename}.")
            continue
        row = match.iloc[0]
        sensitivity = float(row["recall"])
        fpr = float(row["false_positive_rate"])
        denom = sensitivity - fpr
        print(f"  {model}: sensitivity {sensitivity:.3f}, "
              f"FPR {fpr:.3f}, denominator {denom:+.3f}")
        if denom > 0:
            print(f"    Only observed shares between {fpr:.1%} and "
                  f"{sensitivity:.1%} correct to a pi inside [0, 1].")
        else:
            print("    Denominator is not positive: the classifier "
                  "flags originals at least as often as rewrites, "
                  "so the correction has no usable solution.")
        for observed in np.arange(0.1, 0.91, 0.1):
            corrected = ((observed - fpr) / denom
                         if denom != 0 else np.nan)
            rows.append({
                "model": model, "sensitivity": sensitivity,
                "false_positive_rate": fpr, "denominator": denom,
                "observed_share_hypothetical": round(float(observed), 2),
                "corrected_share": corrected,
                "corrected_inside_0_1": bool(0 <= corrected <= 1),
            })
    if not rows:
        return None
    result = pd.DataFrame(rows)
    result.to_csv(TABLES / "robustness_fp_correction.csv", index=False)
    for model, group in result.groupby("model"):
        examples = ", ".join(
            f"s={r['observed_share_hypothetical']:.0%} -> "
            f"pi={r['corrected_share']:.2f}"
            for _, r in group.iterrows()
            if r["observed_share_hypothetical"] in (0.3, 0.5, 0.7))
        print(f"  {model}: {examples}")
    print("  Reading: pi swings far outside [0, 1] for ordinary "
          "observed shares, so neither classifier can estimate "
          "the LLM-assisted share. Report this as the reason the "
          "paper uses the marker lower bound instead.")
    return result


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    excess_thresholds()
    annotation_topk()
    marker_robustness()
    fp_correction()
    print(f"\nSaved robustness tables in {TABLES} and figure in "
          f"{FIGURES} (sections with missing inputs were skipped).")
    print("Headline results are unchanged: this script only checks "
          "whether they survive other choices.")


if __name__ == "__main__":
    main()
