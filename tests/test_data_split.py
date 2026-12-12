import unittest

import numpy as np

from data_split import train_validation_indices


class TrainValidationSplitTests(unittest.TestCase):
    def test_splits_are_disjoint_and_cover_every_sample(self):
        training, validation = train_validation_indices(100)

        self.assertEqual(len(training), 80)
        self.assertEqual(len(validation), 20)
        self.assertEqual(set(training) & set(validation), set())
        self.assertEqual(set(training) | set(validation), set(range(100)))

    def test_split_is_reproducible_for_a_seed(self):
        first = train_validation_indices(31, seed=7)
        second = train_validation_indices(31, seed=7)

        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])

    def test_fractional_split_size_is_not_reduced_by_float_rounding(self):
        _, validation = train_validation_indices(100, validation_fraction=0.29)

        self.assertEqual(len(validation), 29)

    def test_rejects_invalid_sample_counts(self):
        for value in (0, 1, -1, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                train_validation_indices(value)

    def test_rejects_invalid_validation_fractions(self):
        for value in (0, 1, -0.1, 1.1, float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                train_validation_indices(10, validation_fraction=value)

    def test_rejects_fractions_that_produce_an_empty_split(self):
        with self.assertRaisesRegex(ValueError, "at least one sample"):
            train_validation_indices(2, validation_fraction=0.2)

    def test_rejects_invalid_seeds(self):
        for value in (-1, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                train_validation_indices(10, seed=value)


if __name__ == "__main__":
    unittest.main()
