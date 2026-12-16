# EMG gesture classification

Classifies six hand gestures from 8-channel forearm EMG recorded with a Myo armband.

## Dataset

[EMG Data for Gestures](https://archive.ics.uci.edu/dataset/481/emg+data+for+gestures) (UCI Machine Learning Repository): 36 subjects, two recordings each.
Krilova N., Kastalskiy I., Kazantsev V., Makarov V. A., Lobov S. (2018), [doi:10.24432/C5ZP5C](https://doi.org/10.24432/C5ZP5C), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Paper: Lobov et al., *Latent Factors Limiting the Performance of sEMG-Interfaces*, Sensors 18(4), 2018.

The data is not included in this repository. Download it from the UCI page and unzip it so the subject folders sit in `EMG_data_for_gestures-master/01` … `/36` next to the scripts.

## Method

1. Drop class 0 (unlabelled pauses) and class 7 (extended palm, recorded for only 2 subjects).
2. Split each recording into segments of constant label and slide a 200 ms window (100 ms step) inside each segment.
3. Compute six time-domain features per channel (MAV, RMS, WL, ZC, SSC, VAR), giving 48 features per window.
4. Train a Random Forest (300 trees). LDA is trained as a baseline.
5. Evaluate on subjects not seen during training (GroupShuffleSplit and 5-fold GroupKFold by subject), then fit the final model on all subjects.

Splitting by subject matters. Adjacent windows overlap by 50% and each subject's signals look alike, so a random split leaks test data into training and inflates the score.

## Results

| Model | Held-out subjects | 5-fold by subject |
|---|---|---|
| LDA | 77.7% | ~80% |
| Random Forest | 83.5% | 83.1% ± 5.0% |

Rest is classified almost perfectly. Most errors are wrist flexion vs. ulnar deviation and radial deviation vs. fist. Training and testing on the same subject reaches about 92–94%.

## Usage

Needs Python 3.14. The saved model only loads reliably with the scikit-learn version in `requirements.txt`, so install those exact versions.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train_emg_model.py
.venv\Scripts\python.exe predict_gesture.py "EMG_data_for_gestures-master\05\1_raw_data_10-28_30.03.16.txt"
```

Training takes about 20 seconds and writes `outputs/emg_gesture_model.joblib`, `confusion_matrix.png` and `feature_importance.png`.
The trained model (86 MB) is not stored in the repository. Train it as above, or download `emg_gesture_model.joblib` from the Releases page into `outputs/`.

## Testing

The saved model was trained on all 36 subjects, so running `predict_gesture.py` on any file from this dataset gives close to 100%. That number says nothing about new users.

- To check accuracy on unseen people, run `train_emg_model.py`. It holds out 8 subjects and runs 5-fold cross-validation by subject, and should reproduce the results above.
- To test the saved model fairly, use a recording of a new person in the same format (tab-separated, `time`, `channel1`–`channel8`, `class`, Myo armband).

## Files

- `emg_features.py`: loading, segmentation, windowing and features
- `train_emg_model.py`: training, evaluation and model export
- `predict_gesture.py`: runs the saved model on a recording
