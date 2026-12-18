# News and Market Sentiment Analysis Exam

## Overview

This project studies signs of AI-assisted writing in arXiv abstracts from
2019–2024. It measures changes in excess vocabulary, manually labels candidate
style markers, and compares their prevalence with a pre-ChatGPT trend. A
separate validation set compares human-written abstracts with AI rewrites using
Naive Bayes, zero-shot embeddings, and optionally DistilBERT.

The marker analysis estimates a lower bound, not the total share of abstracts
written or edited with AI.

## Setup

Use Python 3.12 or newer and install the pinned project dependencies:

```bash
pip install -r requirements.txt
```

The scripts stream the `common-pile/arxiv_abstracts_filtered` dataset through
Hugging Face `datasets`. Internet access is required. Category collection also
queries the arXiv API.

Run commands from the repository root.

## Main analysis

1. Optionally inspect the source data:

   ```bash
   python scripts/01_check_data.py
   ```

2. Count words and create the field sample:

   ```bash
   python scripts/05_corpus_counts.py
   ```

   This processes January–July abstracts for 2016–2024 and samples 10,000
   abstracts per year for 2021–2024.

3. Fetch and check arXiv categories for the field sample:

   ```bash
   python scripts/06_fetch_categories.py
   python scripts/06b_check_categories.py
   ```

   Category fetching is rate-limited and may take some time.

4. Calculate Zipf slopes and excess vocabulary:

   ```bash
   python scripts/07_zipf_excess.py
   ```

5. Create and complete the blind annotation sheet:

   ```bash
   python scripts/08_make_annotation_sheet.py
   ```

   Label `results/tables/annotation_blind.csv` before opening
   `results/tables/annotation_key.csv`. The script refuses to run if either
   output already exists.

6. Analyse the completed labels and run the field and lower-bound analyses:

   ```bash
   python scripts/10_analyse_annotation.py
   python scripts/12_field_analysis.py
   python scripts/13_marker_lower_bound.py
   ```

7. Run robustness checks after the relevant upstream outputs are available:

   ```bash
   python scripts/14_robustness.py
   ```

   Checks with missing inputs are skipped.

## Optional validation analysis

1. Draw a validation sample:

   ```bash
   python scripts/02_sample_validation.py
   ```

2. Prepare rewrite batches using either the original or length-controlled
   version:

   ```bash
   python scripts/03_make_rewrite_batches.py
   # or
   python scripts/03b_make_rewrite_batches_v2.py
   ```

   Submit each batch to the chosen language model and save its raw reply as
   `batch_XX.txt` in the matching `data/validation/rewrites_raw*` directory.
   The v2 batch generator refuses to overwrite existing batch files.

3. Parse the replies into validation pairs. The parser defaults to
   `data/validation/rewrites_raw_muse`; use `--raw-dir` for another reply
   directory. Review its output for missing or duplicate IDs.

   ```bash
   python scripts/04_parse_rewrites.py
   # Example for a different reply directory:
   python scripts/04_parse_rewrites.py --raw-dir data/validation/rewrites_raw
   ```

   Optionally check the length of one batch:

   ```bash
   python scripts/04b_check_rewrite_lengths.py data/validation/rewrites_raw_muse/batch_01.txt
   ```

4. Run the validation models:

   ```bash
   python scripts/09_naive_bayes.py
   python scripts/11_zero_shot.py
   python scripts/11b_prompt_sensitivity_and_comparison.py
   ```

   `11b` uses the predictions and metrics from scripts 09 and 11. To run the
   optional supervised transformer comparison, use:

   ```bash
   python scripts/15_distilbert.py
   ```

   The first model run downloads its pretrained weights.

## Outputs

Analysis tables are written to `results/tables/` and figures to
`results/figures/`. Intermediate samples and validation files are stored under
`data/`. Some scripts refuse to overwrite existing files; check each script's
opening description before rerunning it.
