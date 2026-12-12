import math
import unittest

from training_metrics import best_validation_epoch, epoch_numbers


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

    def test_best_validation_epoch_aligns_with_restored_checkpoint(self):
        history = {
            "loss": [0.8, 0.6, 0.5],
            "val_loss": [0.7, 0.4, 0.5],
            "accuracy": [0.6, 0.7, 0.8],
            "val_accuracy": [0.65, 0.75, 0.72],
        }

        self.assertEqual(best_validation_epoch(history), 2)

    def test_best_validation_epoch_skips_nan_losses(self):
        history = {
            "loss": [0.9, 0.8, 0.7],
            "val_loss": [math.nan, 0.4, 0.3],
            "accuracy": [0.6, 0.7, 0.8],
            "val_accuracy": [0.5, 0.6, 0.7],
        }

        self.assertEqual(best_validation_epoch(history), 3)


if __name__ == "__main__":
    unittest.main()
