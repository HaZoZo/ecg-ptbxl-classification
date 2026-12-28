"""Interpretability: which part of the ECG did the model use?

- grad_cam_1d: Grad-CAM for 1-D CNNs (Selvaraju et al., 2017), adapted to time series.
- upsample: stretch a coarse map (e.g. 62 or 250 steps) back to the 1000 samples.
- plot_ecg_heatmap: draw a lead with the importance map as a coloured background.
"""
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from .config import LEADS, SAMPLING_RATE


def upsample(maps, length=1000):
    """Linear interpolation of (n, T) maps to (n, length)."""
    maps = np.atleast_2d(maps)
    src = np.linspace(0, 1, maps.shape[1])
    dst = np.linspace(0, 1, length)
    return np.stack([np.interp(dst, src, m) for m in maps])


def grad_cam_1d(model, X, class_index, layer_name="last_conv", batch_size=64):
    """Grad-CAM heat maps (n, 1000) in [0, 1] for one output class.

    1. take the feature maps A (n, T, K) of the last convolution;
    2. weight each of the K maps by the mean gradient of the class score w.r.t. it;
    3. sum, keep the positive part (evidence FOR the class), normalise to [0, 1].
    """
    grad_model = tf.keras.Model(model.inputs, [model.get_layer(layer_name).output, model.output])
    maps = []
    for start in range(0, len(X), batch_size):
        xb = tf.convert_to_tensor(X[start:start + batch_size])
        with tf.GradientTape() as tape:
            feats, preds = grad_model(xb, training=False)
            score = preds[:, class_index]
        grads = tape.gradient(score, feats)                       # (b, T, K)
        weights = tf.reduce_mean(grads, axis=1, keepdims=True)     # (b, 1, K)
        cam = tf.nn.relu(tf.reduce_sum(weights * feats, axis=-1)).numpy()   # (b, T)
        maps.append(cam)
    cam = np.concatenate(maps)
    cam = upsample(cam, X.shape[1])
    cam /= cam.max(axis=1, keepdims=True) + 1e-8
    return cam


def plot_ecg_heatmap(signal_mv, heat, ax=None, title="", lead="II", color="#2a78d6", seconds=None):
    """One ECG lead (in mV) with an importance map shaded behind it."""
    ax = ax or plt.subplots(figsize=(12, 2.4))[1]
    n = len(signal_mv) if seconds is None else int(seconds * SAMPLING_RATE)
    t = np.arange(n) / SAMPLING_RATE
    y = signal_mv[:n]
    lo, hi = y.min() - 0.2, y.max() + 0.2
    ax.imshow(heat[None, :n], aspect="auto", cmap="Oranges", alpha=0.55, vmin=0, vmax=1,
              extent=[0, n / SAMPLING_RATE, lo, hi], origin="lower")
    ax.plot(t, y, color=color, lw=1.1)
    ax.set_ylim(lo, hi)
    ax.set_xlim(0, n / SAMPLING_RATE)
    ax.set_ylabel(f"lead {lead}\n(mV)")
    ax.grid(False)
    if title:
        ax.set_title(title, loc="left", fontsize=10)
    return ax


LEAD_INDEX = {l: i for i, l in enumerate(LEADS)}
