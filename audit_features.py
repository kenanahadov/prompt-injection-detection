"""Count rows whose TF-IDF vector is empty and check how the SVM handles them."""
import numpy as np

from experiment import ROOT, SPLITS, models, read_features, validate


def main():
    blocks = read_features(ROOT / "data")
    validate(blocks)
    svm = models()["Linear SVM"].fit(*blocks[0])
    for split, (x, y) in zip(SPLITS, blocks):
        empty = x.getnnz(axis=1) == 0
        benign, malicious = np.bincount(y[empty], minlength=2)
        print(f"{split}: {benign} benign and {malicious} malicious zero vectors")
        if empty.any():
            scores = svm.decision_function(x[empty])
            np.testing.assert_allclose(scores, svm.intercept_[0])
            print(f"  Score from intercept alone: {scores[0]:.6f}")


if __name__ == "__main__":
    main()
