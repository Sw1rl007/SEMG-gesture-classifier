"""Predict gestures in a raw EMG recording with the trained model.

Usage: .venv\\Scripts\\python.exe predict_gesture.py <recording.txt>
"""

import os
import sys

import joblib
import numpy as np

from emg_features import load_recording, make_windows

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "outputs", "emg_gesture_model.joblib")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    names = bundle["gesture_names"]

    signals, labels = load_recording(sys.argv[1])
    X, y_true = make_windows(signals, labels, set(bundle["classes"]),
                             bundle["window_size"], bundle["step_size"])
    if len(X) == 0:
        sys.exit("No labelled gesture windows in this file.")

    y_pred = model.predict(X)
    confidence = model.predict_proba(X).max(axis=1)

    print(f"{'window':>6}  {'true':<17} {'predicted':<17} confidence")
    for i in range(min(20, len(y_pred))):
        print(f"{i:>6}  {names[y_true[i]]:<17} {names[y_pred[i]]:<17} {confidence[i]:.0%}")
    print(f"\n{len(y_pred)} windows, accuracy {np.mean(y_pred == y_true):.1%}")


if __name__ == "__main__":
    main()
