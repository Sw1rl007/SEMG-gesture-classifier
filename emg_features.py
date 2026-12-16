"""Loading, windowing and feature extraction for the Myo EMG gesture dataset."""

import numpy as np
import pandas as pd

CHANNELS = [f"channel{i}" for i in range(1, 9)]

GESTURE_NAMES = {
    1: "rest",
    2: "fist",
    3: "wrist flexion",
    4: "wrist extension",
    5: "radial deviation",
    6: "ulnar deviation",
}

# Rows are timestamped ~1 ms apart, but the Myo values only update ~100 times/s
# (each value repeats for ~10 rows). A 200-row window spans 200 ms and holds
# about 20 distinct samples.
WINDOW_SIZE = 200
STEP_SIZE = 100

FEATURE_NAMES = ["MAV", "RMS", "WL", "ZC", "SSC", "VAR"]


def load_recording(path):
    df = pd.read_csv(path, sep="\t")
    df = df.dropna()  # subject 34 has a missing label on the last row
    signals = df[CHANNELS].to_numpy(dtype=float)
    labels = df["class"].to_numpy().astype(int)
    return signals, labels


def find_segments(labels):
    """Return (start, end, label) for each run of identical labels."""
    change_points = np.flatnonzero(np.diff(labels)) + 1
    starts = np.concatenate([[0], change_points])
    ends = np.concatenate([change_points, [len(labels)]])
    return [(int(s), int(e), int(labels[s])) for s, e in zip(starts, ends)]


def distinct_samples(window):
    """Drop rows that repeat the previous row, leaving one row per real sample."""
    changed = np.any(window[1:] != window[:-1], axis=1)
    return window[np.concatenate([[True], changed])]


def extract_features(window):
    """Hudgins time-domain features for a (samples, channels) window."""
    # Repeated rows give zero differences, which would hide most slope sign changes.
    window = distinct_samples(window)
    diff = np.diff(window, axis=0)
    mav = np.mean(np.abs(window), axis=0)
    rms = np.sqrt(np.mean(window ** 2, axis=0))
    wl = np.sum(np.abs(diff), axis=0)
    zc = np.sum(window[:-1] * window[1:] < 0, axis=0)
    ssc = np.sum(diff[:-1] * diff[1:] < 0, axis=0)
    var = np.var(window, axis=0)
    return np.concatenate([mav, rms, wl, zc, ssc, var])


def feature_column_names():
    return [f"{feat}_ch{ch}" for feat in FEATURE_NAMES for ch in range(1, 9)]


def make_windows(signals, labels, keep_classes=None,
                 window_size=WINDOW_SIZE, step_size=STEP_SIZE):
    """Slide a window inside each gesture segment so no window mixes two labels."""
    X, y = [], []
    for start, end, label in find_segments(labels):
        if keep_classes is not None and label not in keep_classes:
            continue
        for w_start in range(start, end - window_size + 1, step_size):
            X.append(extract_features(signals[w_start:w_start + window_size]))
            y.append(label)
    return np.array(X), np.array(y)
