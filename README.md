# EMG gesture classification

Classifies six hand gestures from 8-channel forearm EMG recorded with a Myo armband.

## Dataset

[EMG Data for Gestures](https://archive.ics.uci.edu/dataset/481/emg+data+for+gestures) (UCI Machine Learning Repository): 36 subjects, two recordings each.
Krilova N., Kastalskiy I., Kazantsev V., Makarov V. A., Lobov S. (2018), [doi:10.24432/C5ZP5C](https://doi.org/10.24432/C5ZP5C), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Paper: Lobov et al., *Latent Factors Limiting the Performance of sEMG-Interfaces*, Sensors 18(4), 2018.

The data is not included in this repository. Download it from the UCI page and unzip it so the subject folders sit in `EMG_data_for_gestures-master/01` … `/36` next to the scripts.

Rows are timestamped about 1 ms apart (median step 1 ms), but the EMG values only change about 100 times per second; each value repeats for roughly 10 rows. Window lengths below are therefore given in time: a 200-row window covers 200 ms and contains about 20 distinct samples. Features are computed on those distinct samples, because the repeated rows produce zero differences that hide most slope sign changes (SSC averaged 4.2 per window on raw rows and 12.7 on distinct samples).

## Method

1. Drop class 0 (unlabelled pauses) and class 7 (extended palm, recorded for only 2 subjects).
2. Split each recording into segments of constant label and slide a 200 ms window (100 ms step) inside each segment.
3. Remove repeated rows from each window, then compute six time-domain features per channel (MAV, RMS, WL, ZC, SSC, VAR), giving 48 features per window.
4. Train a Random Forest (300 trees). LDA is trained as a baseline, and a small forest (20 trees, depth 8) is evaluated as a microcontroller-sized option.
5. Evaluate on subjects not seen during training (GroupShuffleSplit and 5-fold GroupKFold by subject), then fit the final model on all subjects.

Splitting by subject matters. Adjacent windows overlap by 50% and each subject's signals look alike, so a random split leaks test data into training and inflates the score.

## Results

All numbers in this section are produced by `train_emg_model.py`.

| Model | Evaluation | Accuracy | Macro-F1 | Accuracy without rest |
|---|---|---|---|---|
| LDA | 8 held-out subjects | 78.0% | 0.778 | 73.8% |
| Random Forest | 8 held-out subjects | 83.2% | 0.833 | 80.1% |
| LDA | 5-fold by subject | 80.3% ± 4.7% | 0.803 | 77.1% |
| Random Forest | 5-fold by subject | 83.4% ± 4.7% | 0.834 | 81.0% |
| Small forest (20 trees, depth 8) | 5-fold by subject | 82.3% ± 5.6% | 0.823 | 79.8% |
| Random Forest | Within subject (recording 1 → 2) | 93.1% ± 6.1% | | |

Rest is recognised almost perfectly (recall 0.994), which lifts overall accuracy, so the "without rest" column is the fairer measure of the five active gestures. The gap between cross-subject and within-subject accuracy shows how much EMG patterns differ between people.

Most errors in the held-out confusion matrix (`outputs/confusion_matrix.png`) fall into pairs of movements that are driven by the same muscles:

- Radial deviation → fist (19.2%): a power grip activates the radial wrist extensors, which hold the wrist steady while the fingers flex.
- Wrist flexion and ulnar deviation (17.6% and 15.0% confused each way) both rely on flexor carpi ulnaris.
- Wrist extension → radial deviation (12.5%): both use the radial wrist extensors, extensor carpi radialis longus and brevis.

## Usage

Tested with Python 3.10 (oldest versions in `requirements.txt`) and Python 3.14 (current versions).

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train_emg_model.py
.venv\Scripts\python.exe predict_gesture.py "EMG_data_for_gestures-master\05\1_raw_data_10-28_30.03.16.txt"
```

Training takes about 30 seconds and writes `outputs/emg_gesture_model.joblib`, `confusion_matrix.png` and `feature_importance.png`. Per-fold numbers can differ slightly between scikit-learn versions because GroupKFold assigns subjects to folds differently; the averages stay the same.

## Testing

The saved model is trained on all 36 subjects, so running `predict_gesture.py` on any file from this dataset gives close to 100%. That number says nothing about new users.

- To check accuracy on unseen people, run `train_emg_model.py`. It holds out 8 subjects and runs 5-fold cross-validation by subject, and should reproduce the results above.
- To test the saved model fairly, use a recording of a new person in the same format (tab-separated, `time`, `channel1`–`channel8`, `class`, Myo armband).

## Next steps

Apply the same pipeline to recordings from my own six-channel ESP32-S3 EMG system. The model has to be retrained on that data, since the sensors, channel count and sample rate differ. The small forest in the results table has 5,528 nodes, about 70 KB as C arrays (13 bytes per node, also printed by the script), which is small enough to run on the microcontroller.

## Files

- `emg_features.py`: loading, segmentation, windowing and features
- `train_emg_model.py`: training, evaluation and model export
- `predict_gesture.py`: runs the saved model on a recording

## Licence

Code: MIT (see `LICENSE`). Dataset: CC BY 4.0, by its authors.
