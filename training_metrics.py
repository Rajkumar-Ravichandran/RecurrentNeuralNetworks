"""Small validation helpers for training-history visualizations."""

import math


def epoch_numbers(history):
    """Return one-based epoch numbers after checking all plotted histories align."""
    metric_names = ("loss", "val_loss", "accuracy", "val_accuracy")
    missing = [name for name in metric_names if name not in history]
    if missing:
        raise ValueError(f"training history is missing metrics: {', '.join(missing)}")

    lengths = {name: len(history[name]) for name in metric_names}
    if not lengths or min(lengths.values()) == 0 or len(set(lengths.values())) != 1:
        raise ValueError("training metric histories must be non-empty and have equal lengths")

    return tuple(range(1, next(iter(lengths.values())) + 1))


def best_validation_epoch(history):
    """Return the one-based epoch whose weights are selected by val_loss."""
    epoch_numbers(history)  # Validate that all plotted metrics align.
    validation_losses = history["val_loss"]
    finite_epochs = [
        epoch
        for epoch, loss in enumerate(validation_losses)
        if math.isfinite(loss)
    ]
    if not finite_epochs:
        raise ValueError("training history has no finite validation loss")
    return min(finite_epochs, key=validation_losses.__getitem__) + 1
