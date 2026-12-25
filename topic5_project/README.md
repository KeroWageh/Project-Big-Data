# Fine-Grained Amazon Review Sentiment Analysis with Apache Spark (CSCI461 — Topic 5)

This folder contains a fresh implementation for **Rubric Topic 5 (Sentiment Analysis)** using the **5-class Amazon Reviews Fine-Grained CSV** dataset and **Google Colab + PySpark**.

## Dataset
- **Source:** https://www.kaggle.com/datasets/yacharki/amazon-reviews-for-sentianalysis-finegrained-csv
- **Size:** 3,000,000 training reviews + 650,000 test reviews (5 balanced classes: 1 to 5 stars)
- **License:** Apache 2.0
- **Format:** `train.csv` and `test.csv` (`class_index`, `review_title`, `review_text`)

## Project Structure
- `paper.tex` — IEEE-format Overleaf paper covering Rubric Phases 1–3 and Section 4 formatting rules.
- `sentiment_5class_colab.ipynb` — *(Next step)* Google Colab PySpark notebook that downloads the dataset, preprocesses data, trains 3 multiclass MLlib models, and exports `results.tex`, `metrics.csv`, and 4 figures.

## Step-by-Step Progress
1. **Phase 1 & 2 (Done):** Idea, SMART objectives, dataset spec, Gantt plan, resources, risks, architecture & data lifecycle diagram in `paper.tex`.
2. **Phase 3 Code (Next):** Build and run `sentiment_5class_colab.ipynb` in Google Colab (2% trial run, then 100% full run).
3. **Final Paper & Submission:** Upload `paper.tex`, `results.tex`, and the 4 PNG figures to Overleaf, fill in Discussion & Conclusion from your results, and push final code to GitHub.
