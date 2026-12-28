"""Hand-crafted ECG features for the classical (non-deep-learning) baseline.

This is the "feature engineering" approach that deep learning is compared
against: a human decides what to measure, then a classical model learns
from those numbers. Input: ECGs in millivolts, shape (n, 1000, 12).
"""
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew

from .config import LEADS, SAMPLING_RATE

BANDS = [(0.5, 5), (5, 15), (15, 40)]     # Hz


def _per_lead_features(X):
    """15 statistics per lead -> (n, 12 * 15)."""
    d = np.diff(X, axis=1)
    freqs = np.fft.rfftfreq(X.shape[1], d=1 / SAMPLING_RATE)
    power = np.abs(np.fft.rfft(X - X.mean(axis=1, keepdims=True), axis=1)) ** 2
    total = power.sum(axis=1) + 1e-12
    feats = {
        "mean": X.mean(1), "std": X.std(1), "min": X.min(1), "max": X.max(1),
        "p05": np.percentile(X, 5, axis=1), "p25": np.percentile(X, 25, axis=1),
        "median": np.median(X, axis=1), "p75": np.percentile(X, 75, axis=1),
        "p95": np.percentile(X, 95, axis=1),
        "skew": skew(X, axis=1), "kurtosis": kurtosis(X, axis=1),
        "mean_abs_diff": np.abs(d).mean(1), "std_diff": d.std(1),
    }
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        feats[f"power_{lo}_{hi}Hz"] = power[:, m, :].sum(axis=1) / total
    names, cols = [], []
    for fname, values in feats.items():       # values: (n, 12)
        for j, lead in enumerate(LEADS):
            names.append(f"{lead}_{fname}")
            cols.append(values[:, j])
    return np.stack(cols, axis=1), names


def _rhythm_features(X, lead_index=1):
    """Heart rate and RR-interval variability from R-peaks on lead II."""
    out = np.zeros((len(X), 4), dtype=np.float32)
    for i, sig in enumerate(X[:, :, lead_index]):
        sig = sig - np.median(sig)
        if np.abs(sig.min()) > np.abs(sig.max()):   # inverted QRS
            sig = -sig
        peaks, _ = find_peaks(sig, distance=int(0.3 * SAMPLING_RATE),
                              height=0.5 * np.percentile(sig, 99))
        if len(peaks) >= 3:
            rr = np.diff(peaks) / SAMPLING_RATE
            out[i] = [60 / rr.mean(), rr.std(), rr.std() / rr.mean(), len(peaks)]
        else:
            out[i] = [np.nan, np.nan, np.nan, len(peaks)]
    names = ["heart_rate_bpm", "rr_std_s", "rr_cv", "n_beats"]
    return out, names


def extract_features(X_mv, chunk=2000):
    """All hand-crafted features: (n, 196) array + feature names (16 per lead x 12 + 4 rhythm).

    Computed in chunks of 2,000 ECGs to keep memory low (the FFT of the whole
    training set at once would need several GB).
    Missing values (no beats detected) are replaced by the column median.
    """
    parts = []
    for start in range(0, len(X_mv), chunk):
        Xc = np.asarray(X_mv[start:start + chunk], dtype=np.float32)
        a, names_a = _per_lead_features(Xc)
        b, names_b = _rhythm_features(Xc)
        parts.append(np.concatenate([a, b], axis=1).astype(np.float32))
    F = np.concatenate(parts)
    col_median = np.nanmedian(F, axis=0)
    idx = np.where(np.isnan(F))
    F[idx] = np.take(col_median, idx[1])
    return F, names_a + names_b
