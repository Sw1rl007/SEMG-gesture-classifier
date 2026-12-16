"""Train a Random Forest gesture classifier on the Myo EMG dataset.

Usage: .venv\\Scripts\\python.exe train_emg_model.py
"""

import glob
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from emg_features import (GESTURE_NAMES, STEP_SIZE, WINDOW_SIZE,
                          feature_column_names, load_recording, make_windows)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "EMG_data_for_gestures-master")
OUTPUT_DIR = os.path.join(HERE, "outputs")

# 0 = unlabelled pause, 7 = extended palm (only 2 subjects) -> both dropped
KEEP_CLASSES = {1, 2, 3, 4, 5, 6}
TEST_FRACTION = 0.2
RANDOM_SEED = 42
N_TREES = 300


def build_dataset(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "*", "*.txt")))
    if not files:
        raise FileNotFoundError(f"No data files found in {data_dir}")

    all_X, all_y, all_groups = [], [], []
    for path in files:
        subject = int(os.path.basename(os.path.dirname(path)))
        signals, labels = load_recording(path)
        X, y = make_windows(signals, labels, KEEP_CLASSES)
        all_X.append(X)
        all_y.append(y)
        all_groups.append(np.full(len(y), subject))

    X = np.vstack(all_X)
    y = np.concatenate(all_y)
    groups = np.concatenate(all_groups)
    print(f"{len(files)} files, {len(np.unique(groups))} subjects, "
          f"{X.shape[0]} windows x {X.shape[1]} features")
    return X, y, groups


def new_forest():
    return RandomForestClassifier(n_estimators=N_TREES, n_jobs=-1, random_state=RANDOM_SEED)


def save_confusion_matrix(y_true, y_pred, path):
    labels = sorted(KEEP_CLASSES)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=labels,
        display_labels=[GESTURE_NAMES[c] for c in labels],
        normalize="true", values_format=".2f", cmap="Blues", ax=ax, colorbar=False)
    ax.set_title("Random Forest, held-out subjects")
    plt.xticks(rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_feature_importance(model, path, top_n=20):
    importances = model.feature_importances_
    names = np.array(feature_column_names())
    order = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(names[order][::-1], importances[order][::-1], color="#4C72B0")
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} features")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    X, y, groups = build_dataset(DATA_DIR)

    # Split by subject so no person appears in both train and test.
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_FRACTION, random_state=RANDOM_SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    print(f"Test subjects: {sorted(np.unique(groups[test_idx]).tolist())}")

    models = {
        "LDA": make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()),
        "Random Forest": new_forest(),
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"{name}: {accuracy_score(y_test, model.predict(X_test)):.1%}")

    forest = models["Random Forest"]
    y_pred = forest.predict(X_test)
    print(classification_report(y_test, y_pred, digits=3,
                                target_names=[GESTURE_NAMES[c] for c in sorted(KEEP_CLASSES)]))
    save_confusion_matrix(y_test, y_pred, os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    save_feature_importance(forest, os.path.join(OUTPUT_DIR, "feature_importance.png"))

    scores = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups), 1):
        model = new_forest().fit(X[tr], y[tr])
        scores.append(accuracy_score(y[te], model.predict(X[te])))
        print(f"Fold {fold}: {scores[-1]:.1%}")
    print(f"Cross-subject accuracy: {np.mean(scores):.1%} +/- {np.std(scores):.1%}")

    final_model = new_forest().fit(X, y)
    model_path = os.path.join(OUTPUT_DIR, "emg_gesture_model.joblib")
    joblib.dump({
        "model": final_model,
        "window_size": WINDOW_SIZE,
        "step_size": STEP_SIZE,
        "classes": sorted(KEEP_CLASSES),
        "gesture_names": GESTURE_NAMES,
    }, model_path)
    print(f"Saved {model_path}")


if __name__ == "__main__":
    main()
