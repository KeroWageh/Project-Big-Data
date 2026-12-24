# Amazon Review Sentiment Analysis with Apache Spark (CSCI461)

## Steps (on your friend's laptop)
1. Install Python 3.11 and Java 17 (Temurin). Check with `python --version` and `java -version`.
2. Download the dataset: https://www.kaggle.com/datasets/yacharki/amazon-reviews-for-sa-binary-negative-positive-csv
   Unzip it and put `train.csv` and `test.csv` in a folder named `data` next to `sentiment.py`.
3. In a terminal in this folder: `pip install -r requirements.txt`
4. Trial run: `python sentiment.py --fraction 0.02`
5. Full run: `python sentiment.py` (8 GB laptop: add `--memory 4g --features 65536`, and change 2^18 in the paper to 2^16)
6. Open Overleaf, make a new project, upload `paper.tex`, then `results/results.tex` and the four PNG files (all in the top level).

## Before submitting
- Fill in names, emails, roles and the GitHub link in `paper.tex`.
- Write the Discussion paragraph and the Conclusion sentence (bold brackets).
- Make sure the trial-run warning is gone from the Results section.
- Check that the dates in the objectives and Gantt chart fit your deadline.
- Check the dataset's licence on its Kaggle page.
- Put the code (not the data) on GitHub.
- Read the whole paper so every team member can explain it.
