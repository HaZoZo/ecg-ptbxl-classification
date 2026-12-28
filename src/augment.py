"""Data augmentation for ECGs (applied on the fly to TRAINING batches only).

Each transformation imitates a real variation between recordings, so the
model learns to ignore it:
  - amplitude scaling per lead  (electrode contact, body shape)
  - Gaussian noise              (muscle / electrical noise)
  - baseline wander             (breathing moves the baseline slowly)
  - random time shift           (the recording starts at a random moment)
Labels are unchanged: none of these alters the diagnosis.
"""
import numpy as np
import tensorflow as tf

from .config import SAMPLING_RATE


def augment_batch(X, rng, scale=0.1, noise=0.05, wander=0.1, max_shift=50):
    """X: standardised ECGs (b, 1000, 12) -> augmented copy."""
    b, n, c = X.shape
    X = X * rng.uniform(1 - scale, 1 + scale, size=(b, 1, c)).astype(np.float32)
    X = X + rng.normal(0, noise, size=X.shape).astype(np.float32)
    t = np.arange(n) / SAMPLING_RATE
    freq = rng.uniform(0.15, 0.5, size=(b, 1, 1))               # breathing: 9-30 per minute
    phase = rng.uniform(0, 2 * np.pi, size=(b, 1, 1))
    amp = rng.uniform(0, wander, size=(b, 1, c))
    X = X + (amp * np.sin(2 * np.pi * freq * t[None, :, None] + phase)).astype(np.float32)
    shifts = rng.integers(-max_shift, max_shift + 1, size=b)
    X = np.stack([np.roll(x, s, axis=0) for x, s in zip(X, shifts)])
    return X.astype(np.float32)


class AugmentedBatches(tf.keras.utils.PyDataset):
    """Keras data source that shuffles the training set every epoch and augments each batch."""

    def __init__(self, X, Y, batch_size=128, seed=42, **kwargs):
        super().__init__(**kwargs)
        self.X, self.Y, self.batch_size = X, Y, batch_size
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(X))

    def __len__(self):
        return int(np.ceil(len(self.X) / self.batch_size))

    def __getitem__(self, i):
        idx = np.sort(self.order[i * self.batch_size:(i + 1) * self.batch_size])
        return augment_batch(self.X[idx], self.rng), self.Y[idx]

    def on_epoch_end(self):
        self.order = self.rng.permutation(len(self.X))
