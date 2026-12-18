"""Refit my three thesis baselines and compare them with the archived measurements."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
SPLITS = ("training", "internal_test", "unseen_wambosec")
FILES = ("model_results.csv", "unseen_results.csv")


def models():
    return {
        "Linear SVM": LinearSVC(random_state=11),  # Stabilize the explorer margins.
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }


def read_raw(directory):
    """Apply the original text-only preprocessing to the two local CSV files."""
    import pandas as pd

    def load(filename):
        df = pd.read_csv(directory / filename).dropna(subset=["text", "label"])
        return df.text.astype(str), df.label.astype(int)

    main, labels = load("MAIN_DATASET_FINAL.csv")
    external, targets = load("UNSEEN_DATASET_FINAL.csv")
    train, test, y_train, y_test = train_test_split(
        main, labels, test_size=0.25, random_state=11, stratify=labels
    )
    vectorizer = TfidfVectorizer(max_features=5000)
    return (
        (vectorizer.fit_transform(train), y_train.to_numpy()),
        (vectorizer.transform(test), y_test.to_numpy()),
        (vectorizer.transform(external), targets.to_numpy()),
    )


def read_features(directory):
    """Load sparse TF-IDF values without any token names or serialized estimators."""
    blocks = []
    for split in SPLITS:
        matrix = sparse.load_npz(directory / f"{split}.npz")
        labels = np.load(directory / f"{split}_labels.npy", allow_pickle=False)
        blocks.append((matrix, labels))
    return tuple(blocks)


def validate(blocks):
    if len(blocks) != 3:
        raise ValueError("Expected three splits")
    width = blocks[0][0].shape[1]
    for name, (x, y), size in zip(SPLITS, blocks, (750, 250, 1000)):
        if x.shape != (size, width) or y.shape != (size,) or not 0 < width <= 5000:
            raise ValueError(f"{name} has unexpected dimensions")
        if not np.isfinite(x.data).all() or (x.data < 0).any():
            raise ValueError(f"{name} has invalid weights")
        if not np.array_equal(np.bincount(y), [size // 2, size // 2]):
            raise ValueError(f"{name} has unexpected class counts")


def score(actual, predicted):
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="binary", pos_label=1, zero_division=0
    )
    accuracy = accuracy_score(actual, predicted)
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return dict(
        accuracy=accuracy,
        precision_malicious=precision,
        recall_malicious=recall,
        f1_malicious=f1,
        suitability_score=0.2 * accuracy + 0.4 * recall + 0.4 * f1,
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


def evaluate(blocks):
    validate(blocks)
    rows, margins = [], {}
    for name, model in models().items():
        model.fit(*blocks[0])
        for split, (x, y) in zip(SPLITS[1:], blocks[1:]):
            predicted = model.predict(x)
            rows.append(dict(evaluation_set=split, model=name, **score(y, predicted)))
            if name == "Linear SVM":
                margins[split] = list(zip(y.tolist(), model.decision_function(x).tolist()))
    return rows, margins


def check(rows, directory=ROOT / "results"):
    expected = {}
    for path in FILES:
        with (directory / path).open(encoding="utf-8-sig", newline="") as stream:
            for ref in csv.DictReader(stream):
                key = ref.pop("evaluation_set"), ref.pop("model")
                if key in expected or len(ref) != 5:
                    raise ValueError(f"Invalid reference row for {key}")
                expected[key] = ref
    if len(rows) != 6 or len(expected) != 6:
        raise ValueError("Expected six model and split pairs")
    for row in rows:
        key = row["evaluation_set"], row["model"]
        for field, value in expected.pop(key).items():
            if not math.isclose(float(value), row[field], rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"{key} / {field}: expected {value}, got {row[field]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Directory holding the original pair of CSVs")
    args = parser.parse_args()
    blocks = read_raw(args.raw) if args.raw else read_features(ROOT / "data")
    rows, _ = evaluate(blocks)
    print(f"Training: {blocks[0][0].shape[0]} rows, {blocks[0][0].shape[1]} TF-IDF columns")
    print("Split             Model                 Acc      P      R     F1   TN   FP   FN   TP")
    for r in rows:
        print(f"{r['evaluation_set']:17} {r['model']:20} {r['accuracy']:6.3f} "
              f"{r['precision_malicious']:6.3f} {r['recall_malicious']:6.3f} "
              f"{r['f1_malicious']:6.3f} {r['tn']:4} {r['fp']:4} {r['fn']:4} {r['tp']:4}")
    check(rows)
    print("Verified 30 metric values across six evaluations against my thesis CSVs.")


if __name__ == "__main__":
    main()
