"""Reproducibility checks for the public inputs, original results and explorer."""
import csv
import json
import re
import unittest

import numpy as np

from experiment import ROOT, SPLITS, check, evaluate, read_features, score, validate


class ThesisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blocks = read_features(ROOT / "data")
        cls.rows, cls.margins = evaluate(cls.blocks)
        html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        cls.explorer = json.loads(re.search(
            r'<script id="measurements" type="application/json">(.*?)</script>', html
        ).group(1))

    def test_feature_dimensions_and_split_summary(self):
        with (ROOT / "results" / "split_summary.csv").open(newline="") as stream:
            sizes = [int(r["rows"]) for r in csv.DictReader(stream)]
        self.assertEqual([x.shape for x, _ in self.blocks], [(n, 2146) for n in sizes])
        for x, y in self.blocks:
            self.assertEqual(y.sum(), len(y) // 2)
            norm = np.asarray(x.multiply(x).sum(axis=1)).ravel()
            self.assertTrue(np.all(np.isclose(norm, 1) | (norm == 0)))

    def test_rejects_misaligned_labels(self):
        x, y = self.blocks[0]
        with self.assertRaises(ValueError):
            validate(((x, y[:-1]), *self.blocks[1:]))

    def test_all_archived_scores(self):
        check(self.rows)

    def test_score_drift_is_detected(self):
        with self.assertRaises(ValueError):
            check([dict(self.rows[0], accuracy=0), *self.rows[1:]])

    def test_positive_class_and_empty_predictions(self):
        stats = score([0, 0, 0, 1], [0, 0, 0, 0])
        self.assertEqual(stats["precision_malicious"], 0)
        self.assertEqual(stats["fn"], 1)
        self.assertAlmostEqual(stats["suitability_score"], 0.15)

    def test_external_svm_counts(self):
        row = next(r for r in self.rows if r["model"] == "Linear SVM"
                   and r["evaluation_set"] == "unseen_wambosec")
        self.assertEqual([row[k] for k in ("tn", "fp", "fn", "tp")], [282, 218, 13, 487])

    def test_explorer_matches_fitted_models(self):
        for key, split in zip(("internal", "external"), SPLITS[1:]):
            data = self.explorer[key]
            self.assertEqual(data["models"], [r for r in self.rows if r["evaluation_set"] == split])
            for label, field in enumerate(("negative", "positive")):
                values = sorted(v for y, v in self.margins[split] if y == label)
                np.testing.assert_allclose(values, data[field], rtol=0, atol=1e-8)

    def test_follow_up_threshold_example(self):
        scores = self.explorer["external"]
        self.assertEqual(sum(v > 0.25 for v in scores["positive"]), 459)
        self.assertEqual(sum(v > 0.25 for v in scores["negative"]), 99)

    def test_external_zero_vector_audit(self):
        x, y = self.blocks[2]
        empty = x.getnnz(axis=1) == 0
        self.assertEqual(np.bincount(y[empty]).tolist(), [1, 9])
        scores = np.array([s for _, s in self.margins["unseen_wambosec"]])
        self.assertTrue(np.all(scores[empty] > 0))
        self.assertEqual(len(set(scores[empty])), 1)
