# Fine-Grained Amazon Review Sentiment Analysis with Apache Spark (CSCI461 — Topic 5)

This folder contains a fresh implementation for **Rubric Topic 5 (Sentiment Analysis)** using the **5-class Amazon Reviews Fine-Grained CSV** dataset and **Google Colab + PySpark**.

## Dataset
- **Source:** https://www.kaggle.com/datasets/yacharki/amazon-reviews-for-sentianalysis-finegrained-csv
- **Size:** 3,000,000 training reviews + 650,000 test reviews (5 balanced classes: 1 to 5 stars)
- **License:** Apache 2.0
- **Format:** `train.csv` and `test.csv` (`class_index`, `review_title`, `review_text`)

## Project Structure
- `paper.tex` — IEEE-format Overleaf paper covering Rubric Phases 1–3 and Section 4 formatting rules.
- `sentiment_5class_colab.ipynb` — Executed Google Colab PySpark notebook that downloads the dataset, preprocesses data, trains 3 multiclass MLlib models, and exports `results.tex`, `metrics.csv`, and 4 figures.
- `results/` — Full-run outputs (`results.tex`, `metrics.csv`, `fig_classes.png`, `fig_length.png`, `fig_models.png`, `fig_confusion.png`) generated from all 3.0M training / 650k test reviews.

## Step-by-Step Progress
1. **Phase 1 & 2 (Done):** Idea, SMART objectives, dataset spec, Gantt plan, resources, risks, architecture & data lifecycle diagram in `paper.tex`.
2. **Phase 3 Code (Done):** Ran `sentiment_5class_colab.ipynb` on 100% of the data in Google Colab (89.8 min total; Logistic Regression best at 0.5260 accuracy, 0.5209 macro-F1, 0.8845 within-1-star accuracy).
3. **Final Paper & Submission (In Progress):** Team roles, Discussion, and Conclusion are complete in `paper.tex`. Remaining: compile the PDF in Overleaf (upload `paper.tex`, `results.tex`, and the 4 PNGs to the project root), push, and submit.
