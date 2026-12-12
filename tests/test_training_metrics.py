import unittest

from training_metrics import epoch_numbers


class TrainingMetricEpochTests(unittest.TestCase):
    def test_epoch_numbers_start_at_one_and_cover_every_training_epoch(self):
        history = {
            name: [0.0] * 12
            for name in ("loss", "val_loss", "accuracy", "val_accuracy")
        }

        self.assertEqual(epoch_numbers(history), tuple(range(1, 13)))

    def test_rejects_missing_or_misaligned_metric_history(self):
        with self.assertRaisesRegex(ValueError, "missing metrics: val_accuracy"):
            epoch_numbers({"loss": [1.0], "val_loss": [1.0], "accuracy": [0.5]})

        with self.assertRaisesRegex(ValueError, "non-empty and have equal lengths"):
            epoch_numbers(
                {"loss": [1.0], "val_loss": [1.0, 0.9], "accuracy": [0.5], "val_accuracy": [0.5]}
            )


if __name__ == "__main__":
    unittest.main()
