"""CSCI461 project: Amazon review sentiment analysis with Apache Spark.
Put train.csv and test.csv in ./data, then run:  python sentiment.py
Quick trial on 2% of the data:                   python sentiment.py --fraction 0.02
"""
import argparse, csv, os, sys, time
os.environ["PYSPARK_PYTHON"] = os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.classification import LinearSVC, LogisticRegression, NaiveBayes
from pyspark.ml.feature import HashingTF, IDF, RegexTokenizer, StopWordsRemover
from pyspark.sql import SparkSession, functions as F

p = argparse.ArgumentParser()
p.add_argument("--data", default="data")
p.add_argument("--out", default="results")
p.add_argument("--fraction", type=float, default=1.0, help="share of the data to use")
p.add_argument("--memory", default="6g", help="Spark memory; about half of the laptop's RAM")
p.add_argument("--features", type=int, default=2**18)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

spark = (SparkSession.builder.appName("AmazonSentiment").master("local[*]")
         .config("spark.driver.memory", args.memory)
         .config("spark.sql.shuffle.partitions", "64")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

def load(name):
    df = spark.read.csv(os.path.join(args.data, name), quote='"', escape='"',
                        schema="label_raw INT, title STRING, text STRING")
    return df.sample(fraction=args.fraction, seed=42) if args.fraction < 1 else df

def clean(df):
    """Returns cleaned data and the row count after each step."""
    steps = [("Loaded", df.count())]
    df = df.filter(F.col("label_raw").isin(1, 2))
    steps.append(("Valid label", df.count()))
    df = df.fillna({"title": "", "text": ""})
    text = F.lower(F.concat_ws(" ", "title", "text"))
    text = F.regexp_replace(text, r"\\n|https?://\S+|<[^>]+>", " ")   # noise
    text = F.regexp_replace(text, r"n['’]t\b", " not")                # keep negations
    text = F.trim(F.regexp_replace(text, r"[^a-z]+", " "))
    df = df.select((F.col("label_raw") - 1).cast("double").alias("label"), text.alias("clean"))
    df = df.filter(F.length("clean") > 0)
    steps.append(("Non-empty text", df.count()))
    df = df.dropDuplicates(["clean"])
    steps.append(("Duplicates removed", df.count()))
    df = df.withColumn("words", F.size(F.split("clean", " ")))        # outliers
    df = df.filter((F.col("words") >= 3) & (F.col("words") <= 500))
    steps.append(("Length 3-500 words", df.count()))
    return df, steps

start = time.time()
train, train_steps = clean(load("train.csv"))
test, test_steps = clean(load("test.csv"))

negations = {"no", "not", "nor", "never"}
stop = [w for w in StopWordsRemover.loadDefaultStopWords("english") if w not in negations]
features = Pipeline(stages=[
    RegexTokenizer(inputCol="clean", outputCol="tokens", pattern=r"\s+", minTokenLength=2),
    StopWordsRemover(inputCol="tokens", outputCol="filtered", stopWords=stop),
    HashingTF(inputCol="filtered", outputCol="tf", numFeatures=args.features),
    IDF(inputCol="tf", outputCol="features", minDocFreq=5),
]).fit(train)   # fitted on training data only, so nothing leaks from the test set

train_x = features.transform(train).select("label", "features").persist(StorageLevel.MEMORY_AND_DISK)
test_x = features.transform(test).select("label", "features").persist(StorageLevel.MEMORY_AND_DISK)
n_train, n_test = train_x.count(), test_x.count()

def metrics(pred):
    c = {(int(r["label"]), int(r["prediction"])): r["count"]
         for r in pred.groupBy("label", "prediction").count().collect()}
    tp, tn, fp, fn = (c.get(k, 0) for k in [(1, 1), (0, 0), (0, 1), (1, 0)])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(accuracy=(tp + tn) / max(tp + tn + fp + fn, 1),
                precision=precision, recall=recall, f1=f1), [[tn, fp], [fn, tp]]

models = {
    "Naive Bayes": NaiveBayes(smoothing=1.0),
    "Logistic Regression": LogisticRegression(maxIter=20, regParam=0.01),
    "Linear SVM": LinearSVC(maxIter=20, regParam=0.01),
}
rows, matrices = [], {}
for name, model in models.items():
    t = time.time()
    fitted = model.fit(train_x)
    seconds = time.time() - t
    m, matrices[name] = metrics(fitted.transform(test_x))
    rows.append(dict(model=name, **m, train_seconds=seconds))
    print(f"{name}: accuracy={m['accuracy']:.4f} f1={m['f1']:.4f} ({seconds:.0f}s)", flush=True)

best = max(rows, key=lambda r: r["f1"])
total_minutes = (time.time() - start) / 60

def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, name), dpi=200)
    plt.close()

counts = {int(r["label"]): r["count"] for r in train.groupBy("label").count().collect()}
plt.figure(figsize=(5, 3.2))
plt.bar(["Negative", "Positive"], [counts.get(0, 0), counts.get(1, 0)])
plt.ylabel("Training reviews"); save("fig_classes.png")

hist = train.groupBy((F.floor(F.col("words") / 20) * 20).alias("b")).count().orderBy("b").collect()
plt.figure(figsize=(5, 3.2))
plt.bar([r["b"] for r in hist], [r["count"] for r in hist], width=18, align="edge")
plt.xlabel("Words per review"); plt.ylabel("Reviews"); save("fig_length.png")

plt.figure(figsize=(5.5, 3.2))
for i, key in enumerate(["accuracy", "f1"]):
    plt.bar([j + i * 0.4 for j in range(len(rows))], [r[key] for r in rows], 0.4, label=key)
plt.xticks([j + 0.2 for j in range(len(rows))], [r["model"] for r in rows], fontsize=8)
plt.ylim(0.5, 1); plt.legend(); save("fig_models.png")

cm = matrices[best["model"]]
plt.figure(figsize=(4, 3.4))
plt.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        plt.text(j, i, f"{cm[i][j]:,}", ha="center", va="center",
                 color="white" if cm[i][j] > max(map(max, cm)) / 2 else "black")
plt.xticks([0, 1], ["Negative", "Positive"]); plt.yticks([0, 1], ["Negative", "Positive"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); save("fig_confusion.png")

with open(os.path.join(args.out, "metrics.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

# results.tex is read by the paper, so the numbers never have to be typed by hand
def table(caption, header, body, spec):
    return ("\\begin{table}[htbp]\n\\centering\n\\caption{%s}\n\\begin{tabular}{%s}\n\\hline\n%s \\\\\n\\hline\n"
            % (caption, spec, header) + "".join(b + " \\\\\n" for b in body)
            + "\\hline\n\\end{tabular}\n\\end{table}\n")

met = "met" if best["f1"] >= 0.85 and best["accuracy"] >= 0.85 else "not met"
tex = ""
if args.fraction < 1:
    tex += "\\textbf{TRIAL RUN on %g\\%% of the data: rerun on all data before submitting.}\n\n" % (args.fraction * 100)
tex += table("Rows remaining after each cleaning step", "Step & Train & Test",
             [f"{s} & {a:,} & {b:,}" for (s, a), (_, b) in zip(train_steps, test_steps)], "lrr")
tex += table("Model performance on the test set", "Model & Accuracy & Precision & Recall & F1 & Time (s)",
             [f"{r['model']} & {r['accuracy']:.4f} & {r['precision']:.4f} & {r['recall']:.4f} & "
              f"{r['f1']:.4f} & {r['train_seconds']:.0f}" for r in rows], "lrrrrr")
tex += (f"The models were trained on {n_train:,} reviews and tested on {n_test:,} reviews. "
        f"{best['model']} gave the highest F1-score ({best['f1']:.4f}), with accuracy {best['accuracy']:.4f}. "
        f"The target of at least 0.85 for both accuracy and F1-score was {met}. "
        f"In its confusion matrix, {cm[0][1]:,} negative reviews were predicted as positive and "
        f"{cm[1][0]:,} positive reviews as negative. The full run took {total_minutes:.1f} minutes.\n")
with open(os.path.join(args.out, "results.tex"), "w") as f:
    f.write(tex)
print(f"Done in {total_minutes:.1f} min. Results are in '{args.out}/'.")
spark.stop()
