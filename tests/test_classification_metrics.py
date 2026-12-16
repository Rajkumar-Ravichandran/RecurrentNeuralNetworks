import unittest

import numpy as np

from classification_metrics import binary_classification_metrics


class BinaryClassificationMetricTests(unittest.TestCase):
    def test_perfect_classifications_can_still_have_calibration_error(self):
        result = binary_classification_metrics([0, 0, 1, 1], [0.05, 0.2, 0.8, 1.0])

        self.assertEqual(result["count"], 4)
        self.assertEqual(result["true_positive"], 2)
        self.assertEqual(result["true_negative"], 2)
        for name in ("accuracy", "precision", "recall", "specificity", "balanced_accuracy", "f1"):
            self.assertAlmostEqual(result[name], 1.0)
        self.assertAlmostEqual(result["expected_calibration_error"], 0.1125)

    def test_counts_and_metrics_for_missed_and_false_positive_examples(self):
        result = binary_classification_metrics([0, 0, 1, 1], [0.2, 0.8, 0.4, 0.9])

        confusion_counts = (
            result["true_positive"],
            result["false_positive"],
            result["true_negative"],
            result["false_negative"],
        )
        self.assertEqual(confusion_counts, (1, 1, 1, 1))
        self.assertAlmostEqual(result["accuracy"], 0.5)
        self.assertAlmostEqual(result["balanced_accuracy"], 0.5)
        self.assertAlmostEqual(result["f1"], 0.5)

    def test_zero_denominator_metrics_are_zero(self):
        result = binary_classification_metrics([0, 0], [0.1, 0.2])

        self.assertEqual(result["precision"], 0.0)
        self.assertEqual(result["recall"], 0.0)
        self.assertEqual(result["f1"], 0.0)
        self.assertEqual(result["specificity"], 1.0)

    def test_threshold_and_calibration_bin_boundaries_are_inclusive(self):
        result = binary_classification_metrics(
            [0, 1], [0.5, 1.0], threshold=0.5, calibration_bins=2
        )

        self.assertEqual(result["true_positive"], 1)
        self.assertEqual(result["false_positive"], 1)
        self.assertAlmostEqual(result["expected_calibration_error"], 0.25)

    def test_rejects_empty_or_misaligned_arrays(self):
        cases = (([], []), ([0], [0.1, 0.2]), ([[0]], [[0.1]]))
        for labels, probabilities in cases:
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                binary_classification_metrics(labels, probabilities)

    def test_rejects_non_binary_labels(self):
        for labels in ((0, 2), (0, -1), (0, np.nan)):
            with (
                self.subTest(labels=labels),
                self.assertRaisesRegex(ValueError, "only 0 and 1"),
            ):
                binary_classification_metrics(labels, (0.1, 0.9))

    def test_rejects_invalid_probabilities(self):
        for values in ((-0.1, 0.9), (0.1, 1.1), (np.nan, 0.9), (0.1, np.inf)):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "probabilities"):
                binary_classification_metrics((0, 1), values)

    def test_rejects_invalid_threshold_and_bin_count(self):
        for threshold in (-0.1, 1.1, np.nan, True):
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, "threshold"):
                binary_classification_metrics((0, 1), (0.1, 0.9), threshold=threshold)
        for bins in (0, -1, 1.5, True):
            with self.subTest(bins=bins), self.assertRaisesRegex(ValueError, "calibration_bins"):
                binary_classification_metrics((0, 1), (0.1, 0.9), calibration_bins=bins)


if __name__ == "__main__":
    unittest.main()
